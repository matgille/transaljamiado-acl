"""Byte-level seq2seq with recurrent networks: bytes -> conv stem -> BiLSTM encoder -> LSTM decoder with attention.

Encoder   Embedding(260, 256) -> Conv1d stem (residual) -> 4 x BiLSTM(384/dir), residual + LayerNorm, locked dropout
          -> keys / values (512) and a CTC head (auxiliary loss on the encoder).
Decoder   2 x LSTMCell(768) with input feeding, multi-head additive attention with a location term (convolution over the
          cumulative attention = coverage), output layer tied to the byte embedding.
Training  teacher forcing, scheduled sampling, label smoothing, decoder input dropout, zoneout, guided-attention loss,
          CTC loss (``loss`` below); decoding by beam search (``decode``), greedy when ``beam=1``.

Ids: 0 PAD (also the CTC blank), 1 BOS, 2 EOS, 3 MASK, byte b -> b + 4.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, BOS, EOS, MASK, OFFSET, VOCAB = 0, 1, 2, 3, 4, 260


def encode_text(text):
    return [b + OFFSET for b in text.encode("utf-8")]


def decode_ids(ids):
    out = bytearray()
    for i in ids:
        if i == EOS:
            break
        if i >= OFFSET:
            out.append(i - OFFSET)
    return out.decode("utf-8", errors="replace")


def locked_dropout(x, p, training):
    """Same mask at every time step: x is (B, T, D)."""
    if not training or p == 0:
        return x
    mask = x.new_empty(x.size(0), 1, x.size(2)).bernoulli_(1 - p) / (1 - p)
    return x * mask


class Encoder(nn.Module):
    def __init__(self, emb, dim=256, hidden=384, layers=4, dropout=0.25):
        super().__init__()
        self.emb, self.dropout = emb, dropout
        self.conv = nn.Conv1d(dim, dim, 5, padding=2)
        self.lstms = nn.ModuleList([nn.LSTM(dim if i == 0 else 2 * hidden, hidden, batch_first=True, bidirectional=True)
                                    for i in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(2 * hidden) for _ in range(layers - 1)])
        self.hidden = hidden

    def forward(self, src, lens):
        mask = (src != PAD).unsqueeze(-1)
        x = F.dropout(self.emb(src), self.dropout, self.training)
        x = x + F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        x = x * mask
        for i, lstm in enumerate(self.lstms):
            packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
            out, (h, _) = lstm(packed)
            y, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
            y = locked_dropout(y, self.dropout, self.training)
            x = self.norms[i - 1](y + x) if i > 0 else y
        final = torch.cat([h[-2], h[-1]], dim=-1)                       # last layer, forward and backward final states
        return x, final


class Attention(nn.Module):
    """Multi-head additive attention with a location term computed from the cumulative attention (coverage)."""

    def __init__(self, enc_dim, dec_dim, att=512, heads=4):
        super().__init__()
        self.heads, self.d = heads, att // heads
        self.key, self.val = nn.Linear(enc_dim, att, bias=False), nn.Linear(enc_dim, att, bias=False)
        self.query = nn.Linear(dec_dim, att)
        self.loc = nn.Conv1d(1, att, 15, padding=7, bias=False)         # coverage -> energy term
        self.v = nn.Parameter(torch.randn(heads, self.d) * self.d ** -0.5)

    def prepare(self, enc):
        B, T, _ = enc.shape
        return self.key(enc).view(B, T, self.heads, self.d), self.val(enc).view(B, T, self.heads, self.d)

    def forward(self, q, keys, vals, mask, coverage):
        B, T = mask.shape
        loc = self.loc(coverage.unsqueeze(1)).transpose(1, 2).reshape(B, T, self.heads, self.d)
        e = torch.tanh(keys + self.query(q).view(B, 1, self.heads, self.d) + loc)
        energy = (e * self.v).sum(-1).masked_fill(~mask.unsqueeze(-1), -1e4)          # (B, T, heads)
        att = F.softmax(energy.float(), dim=1).to(vals.dtype)
        ctx = (att.unsqueeze(-1) * vals).sum(1).reshape(B, -1)
        return ctx, att.mean(-1)


class Seq2Seq(nn.Module):
    def __init__(self, dim=256, enc_hidden=384, enc_layers=4, dec_hidden=768, dec_layers=2, att=512, heads=4,
                 dropout=0.25, zoneout=0.1, dual=False):
        super().__init__()
        self.dual = dual
        self.emb = nn.Embedding(VOCAB, dim, padding_idx=PAD)
        self.encoder = Encoder(self.emb, dim, enc_hidden, enc_layers, dropout)
        enc_dim = 2 * enc_hidden
        self.attention = Attention(enc_dim, dec_hidden, att, heads)
        self.cells = nn.ModuleList([nn.LSTMCell(2 * dim if i == 0 else dec_hidden, dec_hidden) for i in range(dec_layers)])
        self.init = nn.Linear(enc_dim, 2 * dec_layers * dec_hidden)
        self.mix = nn.Linear(dec_hidden + att + dim, dim)
        self.bias = nn.Parameter(torch.zeros(VOCAB))
        self.ctc_head = nn.Linear(enc_dim, VOCAB)
        if dual:                                                       # which of the two sources a memory slot comes from
            self.kind = nn.Parameter(torch.zeros(2, enc_dim))
        self.dim, self.dec_hidden, self.dropout, self.zoneout = dim, dec_hidden, dropout, zoneout

    def encode(self, src, src_lens, rb=None, rb_lens=None):
        """Memory the decoder attends to.  Single source: the encoder states of ``src``.

        Dual source (``dual=True``): the SAME encoder (same weights, same embedding) reads the Arabic ``src`` and the
        rule-based transliteration ``rb``; the two memories are concatenated along time (lengths differ, so they cannot be
        added position by position), each tagged by a learned source-type vector, and the decoder starts from the SUM of the
        two final states.  Returns memory, initial state, mask and the two (offset, lengths) segments.
        """
        enc, final = self.encoder(src, src_lens)
        mask = src != PAD
        if not self.dual:
            return enc, final, mask, [(0, src_lens)]
        enc_r, final_r = self.encoder(rb, rb_lens)
        enc = torch.cat([enc + self.kind[0], enc_r + self.kind[1]], dim=1)
        return enc, final + final_r, torch.cat([mask, rb != PAD], dim=1), [(0, src_lens), (src.size(1), rb_lens)]

    # -- decoder pieces -----------------------------------------------------------------------------------------
    def start(self, enc, final, mask):
        B, T = mask.shape
        h, c = torch.tanh(self.init(final)).chunk(2, dim=-1)
        h, c = h.reshape(B, len(self.cells), -1).unbind(1), c.reshape(B, len(self.cells), -1).unbind(1)
        keys, vals = self.attention.prepare(enc)
        return {"h": list(h), "c": list(c), "feed": enc.new_zeros(B, self.dim), "cov": enc.new_zeros(B, T),
                "keys": keys, "vals": vals, "mask": mask}

    def step(self, tok, st, masks):
        x = torch.cat([self.emb(tok), st["feed"]], dim=-1)
        for i, cell in enumerate(self.cells):
            h, c = cell(x, (st["h"][i], st["c"][i]))
            if self.training and self.zoneout:
                keep = torch.empty_like(h).bernoulli_(self.zoneout)
                h, c = keep * st["h"][i] + (1 - keep) * h, keep * st["c"][i] + (1 - keep) * c
            st["h"][i], st["c"][i] = h, c
            h = h * masks[i] if masks is not None else h
            x = h + x if i > 0 else h
        ctx, att = self.attention(x, st["keys"], st["vals"], st["mask"], st["cov"])
        st["cov"] = st["cov"] + att
        out = torch.tanh(self.mix(torch.cat([x, ctx, self.emb(tok)], dim=-1)))
        st["feed"] = out
        return F.linear(out, self.emb.weight, self.bias), att

    def masks(self, B, device):
        if not self.training or not self.dropout:
            return None
        return [torch.empty(B, self.dec_hidden, device=device).bernoulli_(1 - self.dropout) / (1 - self.dropout)
                for _ in self.cells]

    # -- training loss ------------------------------------------------------------------------------------------
    def loss(self, src, src_lens, tgt, tgt_lens, rb=None, rb_lens=None, *, smoothing=0.1, sampling=0.0, input_dropout=0.0,
             ctc=0.0, guided=0.0, guided_width=0.2):
        """tgt: (B, L) = bytes + EOS, PAD padded.  Returns (total, dict of parts)."""
        enc, final, mask, segs = self.encode(src, src_lens, rb, rb_lens)
        st = self.start(enc, final, mask)
        B, L = tgt.shape
        masks = self.masks(B, src.device)
        tok = torch.full((B,), BOS, device=src.device)
        logits, atts = [], []
        for t in range(L):
            lg, att = self.step(tok, st, masks)
            logits.append(lg)
            atts.append(att)
            gold = tgt[:, t]
            nxt = gold
            if sampling > 0:                                              # scheduled sampling: feed the model's own prediction
                own = lg.detach().argmax(-1)
                use = torch.rand(B, device=src.device) < sampling
                nxt = torch.where(use & (own != PAD), own, gold)
            if input_dropout > 0:
                nxt = torch.where(torch.rand(B, device=src.device) < input_dropout, torch.full_like(nxt, MASK), nxt)
            tok = nxt
        logits = torch.stack(logits, 1).float()                         # (B, L, V)
        valid = tgt != PAD
        ce = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1), ignore_index=PAD, label_smoothing=smoothing,
                             reduction="sum") / valid.sum()
        parts, total = {"ce": ce.item()}, ce
        if ctc > 0:
            body = tgt.masked_fill(tgt == EOS, PAD)
            c = 0.0
            for off, lens in segs:                                      # one CTC loss per source (both read the same encoder)
                lp = F.log_softmax(self.ctc_head(enc[:, off:off + int(lens.max())]).float(), -1).transpose(0, 1)
                c = c + F.ctc_loss(lp, body, lens, tgt_lens - 1, blank=PAD, reduction="sum", zero_infinity=True) / valid.sum()
            total = total + ctc * c
            parts["ctc"] = c.item()
        if guided > 0:
            att = torch.stack(atts, 1).float()                          # (B, L, T)
            T = att.size(2)
            pos = torch.arange(T, device=src.device)[None, None, :]
            j = pos / src_lens[:, None, None].clamp(min=1)
            if self.dual:                                               # each source is normalised by its own length
                j = torch.where(pos < src.size(1), j, (pos - src.size(1)) / rb_lens[:, None, None].clamp(min=1))
            i = torch.arange(L, device=src.device)[None, :, None] / tgt_lens[:, None, None].clamp(min=1)
            w = 1 - torch.exp(-((j - i) ** 2) / (2 * guided_width ** 2))
            g = (att * w * valid.unsqueeze(-1) * mask.unsqueeze(1)).sum() / valid.sum()
            total = total + guided * g
            parts["guided"] = g.item()
        return total, parts

    # -- decoding -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def decode(self, src, src_lens, rb=None, rb_lens=None, beam=5, max_len=300, alpha=0.6, eos_gate=False):
        """Beam search (greedy for beam=1).  Returns the best id sequence of every line."""
        B, K = src.size(0), beam
        enc, final, mask, _ = self.encode(src, src_lens, rb, rb_lens)
        st = self.start(enc, final, mask)
        rep = lambda x: x.repeat_interleave(K, 0)
        st = {k: ([rep(v) for v in x] if isinstance(x, list) else rep(x)) for k, x in st.items()}
        lens = rep(src_lens)
        scores = torch.full((B, K), -1e9, device=src.device)
        scores[:, 0] = 0
        seqs = torch.zeros(B, K, 0, dtype=torch.long, device=src.device)
        done = torch.zeros(B, K, dtype=torch.bool, device=src.device)
        tok = torch.full((B * K,), BOS, device=src.device)
        for t in range(max_len):
            lg, att = self.step(tok, st, None)
            logp = F.log_softmax(lg.float(), -1)
            logp[:, PAD] = -1e9
            logp[:, BOS] = logp[:, MASK] = -1e9
            if eos_gate:                                                # EOS only once the attention has reached the source end
                reached = att.argmax(-1) >= (0.85 * (lens - 1)).long()
                logp[:, EOS] = torch.where(reached, logp[:, EOS], torch.full_like(logp[:, EOS], -1e9))
            logp = logp.view(B, K, VOCAB)
            logp = torch.where(done.unsqueeze(-1), torch.full_like(logp, -1e9), logp)
            logp[..., PAD] = torch.where(done, torch.zeros_like(scores), torch.full_like(scores, -1e9))
            top, idx = (scores.unsqueeze(-1) + logp).view(B, -1).topk(K, dim=-1)
            beam_i, tok_i = idx // VOCAB, idx % VOCAB
            scores = top
            seqs = torch.cat([seqs.gather(1, beam_i.unsqueeze(-1).expand(-1, -1, seqs.size(2))), tok_i.unsqueeze(-1)], -1)
            done = done.gather(1, beam_i) | (tok_i == EOS)
            flat = (beam_i + torch.arange(B, device=src.device).unsqueeze(1) * K).view(-1)
            st = {k: ([v[flat] for v in x] if isinstance(x, list) else x[flat]) for k, x in st.items()}
            tok = tok_i.view(-1)
            if done.all():
                break
        length = ((seqs != PAD) & (seqs != EOS)).sum(-1).float() + 1
        best = (scores / (((5 + length) / 6) ** alpha)).argmax(-1)
        return [seqs[b, best[b]].tolist() for b in range(B)]
