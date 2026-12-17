"""The prompted baselines are replicable offline: every batch of the paper is in the shipped cache and parses back to the
shipped hypotheses, so ``python -m aljamiagen.baselines.claude_cli ...`` (and mistral, lmstudio_batch) never calls a model."""
import hashlib
import json
import unittest

import _path  # noqa: F401
from aljamiagen.baselines.claude_cli import REPLY, build_system, parse
from aljamiagen.baselines.lora import read_pairs
from aljamiagen.dev import read_dev
from transaljam import paths
from transaljam.score import read_hypotheses

BATCH = 20
SYSTEMS = {            # id: (cache directory, what the key adds to the prompt, where the text is in a cached reply)
    "claude_opus_5_5": ("llm_cache_claude", "claude-opus-5-5" + "high", lambda r: r["result"]),
    "mistral_large_3": ("llm_cache_mistral", "mistral-large-2512", lambda r: r["choices"][0]["message"]["content"]),
    "qwen4_35b_a3b": ("llm_cache_qwen", "lmstudio-community/qwen4-35b-a3b" + "off", lambda r: r["content"]),
}


class CacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = build_system(read_dev())
        cls.sources = [s for s, _ in read_pairs(str(paths.GROUND_TRUTH), True)]

    def cached(self, name):
        folder, suffix, text = SYSTEMS[name]
        out = []
        for k in range(0, len(self.sources), BATCH):
            lines = self.sources[k:k + BATCH]
            user = REPLY.format(n=len(lines), lines="\n".join(f"{i + 1}\t{s}" for i, s in enumerate(lines)))
            key = hashlib.sha1((self.system + "\0" + user + "\0" + suffix).encode()).hexdigest()[:12]
            path = paths.RESULTS / folder / f"batch{k // BATCH:03d}_{key}.json"
            self.assertTrue(path.exists(), f"{name}: batch {k // BATCH} is not in the cache ({path.name})")
            out += parse(text(json.loads(path.read_text(encoding="utf-8"))), len(lines))
        return out

    def check(self, name, filename):
        shipped = read_hypotheses(paths.HYPOTHESES / filename, len(self.sources))
        self.assertEqual([" ".join(h.split()) for h in self.cached(name)], [" ".join(h.split()) for h in shipped])

    def test_claude(self):
        self.check("claude_opus_5_5", "claude_opus_5_5.tsv")

    def test_mistral(self):
        self.check("mistral_large_3", "mistral_large_3.tsv")

    def test_qwen(self):
        self.check("qwen4_35b_a3b", "qwen4_35b_a3b.tsv")

    def test_the_prompt_is_the_same_for_the_three_models(self):
        # one system prompt and one user message format serve all three baselines
        import aljamiagen.baselines.mistral as mistral
        self.assertIs(mistral.build_system, build_system)
        self.assertIs(mistral.REPLY, REPLY)

    def test_the_examples_are_the_39_manuscript_dev_lines(self):
        self.assertEqual(len(read_dev()), 39)
        self.assertIn(read_dev()[0][0], self.system)


if __name__ == "__main__":
    unittest.main()
