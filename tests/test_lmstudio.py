"""The LM Studio baseline, with a mocked server: no network, no model."""
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import _path  # noqa: F401
from aljamiagen.baselines import lmstudio
from aljamiagen.baselines.lmstudio import Reply
from aljamiagen.baselines.rulebase import arabic_to_latin
from aljamiagen.dev import read_dev, reference_latin

ARABIC = "ذَا شَارْ اُنَ"


def fake(content="de ser una", finish="stop", tokens=12):
    return mock.patch.object(lmstudio, "chat", return_value=Reply(content, finish, tokens))


class PromptTest(unittest.TestCase):
    def test_letter_table_is_in_both_prompts(self):
        for mode in ("zero", "correct"):
            self.assertIn("ذ=ḏ", lmstudio.system_prompt(mode))

    def test_only_correct_mode_mentions_a_draft(self):
        self.assertNotIn("DRAFT", lmstudio.system_prompt("zero"))
        self.assertIn("DRAFT", lmstudio.system_prompt("correct"))

    def test_fix_prompt_has_no_arabic_at_all(self):
        self.assertFalse(any("\u0600" <= c <= "\u06ff" for c in lmstudio.system_prompt("fix")))

    def test_fix_user_message_is_the_draft_only(self):
        self.assertEqual(lmstudio.user_prompt(ARABIC, "fix", "ḏeseruna"), "ḏeseruna")

    def test_no_dev_line_in_a_prompt(self):
        prompts = [lmstudio.system_prompt(mode) for mode in lmstudio.MODES]
        for source, target in read_dev():
            for prompt in prompts:
                self.assertNotIn(source, prompt)
                self.assertNotIn(target, prompt)

    def test_user_prompt(self):
        self.assertEqual(lmstudio.user_prompt(ARABIC, "zero"), ARABIC)
        self.assertEqual(lmstudio.user_prompt(ARABIC, "correct", "ḏe ser una"), f"Arabic: {ARABIC}\nDRAFT: ḏe ser una")


class CleanReplyTest(unittest.TestCase):
    def test_think_block_fence_label_and_case(self):
        self.assertEqual(lmstudio.clean_reply("<think>hmm\nmore</think>\n```\nLatin: Ḏe Ser *Una*\n```"), "ḏe ser una")

    def test_first_line_only(self):
        self.assertEqual(lmstudio.clean_reply("ḏe ser\nI explain: ..."), "ḏe ser")

    def test_nfkc(self):
        self.assertEqual(lmstudio.clean_reply("d\u0331e"), "\u1e0fe")          # composed, as the rule table is
        self.assertEqual(lmstudio.clean_reply("ﬁn"), "fin")

    def test_empty(self):
        self.assertEqual(lmstudio.clean_reply(""), "")
        self.assertEqual(lmstudio.clean_reply("<think>cut by max_tokens"), "")


class ConvertTest(unittest.TestCase):
    def test_zero_returns_the_reply(self):
        with fake("ḏe ser una", tokens=7) as chat:
            result = lmstudio.convert(ARABIC, "zero")
        self.assertEqual((result.text, result.tokens, result.empty, result.fallback), ("ḏe ser una", 7, False, False))
        sent = chat.call_args.args[0]
        self.assertEqual([m["role"] for m in sent], ["system", "user"])
        self.assertEqual(sent[1]["content"], ARABIC)

    def test_zero_empty_stays_empty(self):
        with fake("", "length"):
            result = lmstudio.convert(ARABIC, "zero")
        self.assertEqual((result.text, result.empty, result.fallback), ("", True, False))

    def test_correct_sends_the_rulebase_draft(self):
        with fake("ḏe ser una") as chat:
            lmstudio.convert(ARABIC, "correct")
        self.assertIn(f"DRAFT: {arabic_to_latin(ARABIC)}", chat.call_args.args[0][1]["content"])

    def test_correct_falls_back_to_the_draft_when_empty_or_truncated(self):
        for content, finish in (("", "stop"), ("a partial answer", "length"), ("", "error")):
            with fake(content, finish):
                result = lmstudio.convert(ARABIC, "correct")
            self.assertEqual(result.text, arabic_to_latin(ARABIC))
            self.assertTrue(result.empty and result.fallback)

    def test_fix_never_sends_the_arabic(self):
        with fake("de ser una") as chat:
            result = lmstudio.convert(ARABIC, "fix")
        sent = " ".join(m["content"] for m in chat.call_args.args[0])
        self.assertFalse(any("\u0600" <= c <= "\u06ff" for c in sent))
        self.assertEqual(chat.call_args.args[0][1]["content"], arabic_to_latin(ARABIC))
        self.assertEqual(result.text, "de ser una")

    def test_fix_falls_back_to_the_draft_when_empty(self):
        with fake("", "stop"):
            result = lmstudio.convert(ARABIC, "fix")
        self.assertEqual((result.text, result.fallback), (arabic_to_latin(ARABIC), True))

    def test_guard_keeps_the_draft_when_the_reply_is_a_rewrite(self):
        for mode in ("correct", "fix"):
            with fake("completamente otra frase"):
                rewritten = lmstudio.convert(ARABIC, mode, max_edit=0.2)
            self.assertEqual((rewritten.text, rewritten.rejected), (arabic_to_latin(ARABIC), True))
            with fake(arabic_to_latin(ARABIC) + "x"):
                kept = lmstudio.convert(ARABIC, mode, max_edit=0.5)
            self.assertFalse(kept.rejected)

    def test_guard_is_off_by_default_and_never_applies_to_zero(self):
        with fake("completamente otra frase"):
            self.assertFalse(lmstudio.convert(ARABIC, "correct").rejected)
            self.assertFalse(lmstudio.convert(ARABIC, "zero", max_edit=0.01).rejected)

    def test_the_client_options_reach_chat(self):
        with fake() as chat:
            lmstudio.convert(ARABIC, "zero", model="m", base_url="http://x/v1", max_tokens=5, timeout=1)
        self.assertEqual(chat.call_args.kwargs, {"model": "m", "base_url": "http://x/v1", "max_tokens": 5, "timeout": 1})


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return io.StringIO(json.dumps(self.data))

    def __exit__(self, *exc):
        return False


class ChatTest(unittest.TestCase):
    MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]

    def test_native_request_and_reply(self):
        data = {"output": [{"type": "reasoning", "content": "hidden"}, {"type": "message", "content": "ḏe ser"}],
                "stats": {"total_output_tokens": 9}}
        with mock.patch.object(lmstudio.urllib.request, "urlopen", return_value=FakeResponse(data)) as urlopen:
            reply = lmstudio.chat(self.MESSAGES, model="m", base_url="http://x:1/", max_tokens=100)
        self.assertEqual((reply.content, reply.finish, reply.tokens), ("ḏe ser", "stop", 9))
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://x:1/api/v1/chat")
        self.assertEqual(json.loads(request.data), {"model": "m", "system_prompt": "S", "input": "U", "temperature": 0,
                                                    "max_output_tokens": 100, "reasoning": "off"})

    def test_http_error_is_reported_once_and_gives_an_empty_reply(self):
        error = lmstudio.urllib.error.HTTPError("http://x", 400, "Bad", {}, io.BytesIO(b'{"error": "unsupported"}'))
        lmstudio._WARNED.clear()
        with mock.patch.object(lmstudio.urllib.request, "urlopen", side_effect=error), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            first = lmstudio.chat(self.MESSAGES)
            lmstudio.chat(self.MESSAGES)
        self.assertEqual((first.content, first.finish), ("", "error"))
        self.assertEqual(err.getvalue().count("unsupported"), 1)

    def test_token_budget_reached_is_truncation(self):
        data = {"output": [{"type": "message", "content": "x"}], "stats": {"total_output_tokens": 100}}
        with mock.patch.object(lmstudio.urllib.request, "urlopen", return_value=FakeResponse(data)):
            self.assertEqual(lmstudio.chat(self.MESSAGES, max_tokens=100).finish, "length")

    def test_network_error_is_an_empty_reply(self):
        with mock.patch.object(lmstudio.urllib.request, "urlopen", side_effect=OSError("refused")):
            reply = lmstudio.chat([{"role": "user", "content": "x"}])
        self.assertEqual((reply.content, reply.finish), ("", "error"))


class RunTest(unittest.TestCase):
    def test_sample_is_even_and_deterministic(self):
        self.assertEqual(lmstudio._sample(list(range(10)), 5), [0, 2, 4, 6, 8])
        self.assertEqual(lmstudio._sample(list(range(10)), None), list(range(10)))
        self.assertEqual(lmstudio._sample(list(range(3)), 10), [0, 1, 2])

    def test_cer_run_with_a_perfect_model(self):
        pairs = lmstudio._sample(read_dev(), 2)
        answers = iter(Reply(target.lower().replace("*", ""), "stop", 3) for _, target in pairs)
        with mock.patch.object(lmstudio, "chat", side_effect=lambda *a, **k: next(answers)), \
                mock.patch("builtins.print") as out:
            lmstudio.run_cer(lmstudio.DEV_FILE, "zero", limit=2)
        printed = "\n".join(str(call.args[0]) for call in out.call_args_list)
        self.assertIn("lmstudio zero", printed)
        self.assertIn("CER with diacritics 0.000", printed.split("rulebase")[0])


class CachedRunTest(unittest.TestCase):
    def write(self, rows):
        handle = tempfile.NamedTemporaryFile("w", suffix=".tsv", encoding="utf-8", delete=False)
        self.addCleanup(os.unlink, handle.name)
        with handle:
            handle.write("line\tlatin\n" + "".join(f"{n}\t{latin}\n" for n, latin in rows))
        return handle.name

    def test_hypotheses_are_read_in_line_order_and_cleaned(self):
        path = self.write([(2, "Segunda *linea*"), (1, "primera")])
        self.assertEqual(lmstudio.read_hypotheses(path), ["primera", "segunda linea"])

    def test_a_perfect_cache_scores_zero(self):
        pairs = read_dev()
        path = self.write([(i, reference_latin(target)) for i, (_, target) in enumerate(pairs, 1)])
        with mock.patch("builtins.print") as out:
            lmstudio.run_file(path)
        self.assertIn("cached           CER with diacritics 0.000", str(out.call_args_list[1].args[0]))

    def test_wrong_line_count_is_refused(self):
        with self.assertRaises(SystemExit):
            lmstudio.run_file(self.write([(1, "x")]))


if __name__ == "__main__":
    unittest.main()
