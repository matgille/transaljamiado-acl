"""The byte RNN: shapes, a training step, beam search.  Skipped when torch is not installed."""
import random
import unittest

import _path  # noqa: F401

try:
    import torch
except ImportError:                                            # pragma: no cover
    torch = None


@unittest.skipUnless(torch, "torch is not installed (pip install -e '.[ml]')")
class RnnTest(unittest.TestCase):
    pairs = [("ذِيشُ", "dixo"), ("دَ", "de"), ("بَاشْ", "bas")]
    SMALL = dict(dim=16, enc_hidden=12, enc_layers=2, dec_hidden=24, dec_layers=2, att=16, heads=2)

    def make(self, dual=False, **kw):
        from transaljam.rnn.model import Seq2Seq
        torch.manual_seed(0)
        return Seq2Seq(**{**self.SMALL, **kw}, dual=dual)

    def rows(self, dual):
        from transaljam.rnn.train import add_rulebase, collate
        data = add_rulebase(self.pairs) if dual else self.pairs
        return collate(data, torch.device("cpu"))

    def test_loss_backward_and_decode_shapes(self):
        model = self.make()
        src, sl, tgt, tl = self.rows(False)
        loss, parts = model.loss(src, sl, tgt, tl, smoothing=0.1, ctc=0.3, guided=0.1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        model.eval()
        out = model.decode(src, sl, beam=3, max_len=20)
        self.assertEqual(len(out), len(self.pairs))

    def test_dual_source_adds_exactly_two_tag_vectors(self):
        single, dual = self.make(False), self.make(True)
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(dual) - count(single), 2 * 2 * self.SMALL["enc_hidden"])    # kind[2, 2 * enc_hidden]
        src, sl, tgt, tl, rb, rl = self.rows(True)
        loss, _ = dual.loss(src, sl, tgt, tl, rb, rl)
        self.assertTrue(torch.isfinite(loss))

    def test_full_size_model_has_the_parameters_of_the_paper(self):
        from transaljam.rnn.model import Seq2Seq
        single, dual = Seq2Seq(), Seq2Seq(dual=True)
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertTrue(25.0e6 < count(single) < 26.5e6, count(single))
        self.assertEqual(count(dual) - count(single), 1536)

    def test_encode_decode_text_roundtrip(self):
        from transaljam.rnn.model import decode_ids, encode_text
        self.assertEqual(decode_ids(encode_text("ḏixo ī")), "ḏixo ī")


if __name__ == "__main__":
    unittest.main()
