"""Windowed GRU-CE baseline inspired by Hidasi et al. (2016), not a GRU4Rec replication."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..sequential.sasrec import PAD


class GRUCE(nn.Module):
    def __init__(self, n_items, max_len=50, d=64, layers=1, dropout=0.2):
        super().__init__()
        if n_items < 1 or max_len < 1 or d < 1 or layers < 1 or not 0 <= dropout < 1:
            raise ValueError("invalid GRU-CE architecture")
        self.n_items, self.max_len, self.d = n_items, max_len, d
        self.embedding = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.input_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.)
        self.output = nn.Linear(d, n_items)

    def state(self, seq):
        """Ignore padding, preserving event order; hidden state is reset per window."""
        if seq.ndim != 2 or seq.shape[1] < 1 or seq.shape[1] > self.max_len:
            raise ValueError("expected nonempty windows no longer than max_len")
        valid = seq != PAD
        lengths = valid.sum(dim=1)
        # pack_padded_sequence expects real events first, while the project pads left.
        order = (~valid).to(torch.int64).argsort(dim=1, stable=True)
        compact = seq.gather(1, order)
        x = self.input_dropout(self.embedding(compact + 1))
        packed = pack_padded_sequence(x, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return hidden[-1] * (lengths > 0).unsqueeze(-1)

    def item_scores(self, state):
        return self.output(state)

    def candidate_scores(self, state, candidates):
        return torch.einsum("bd,bcd->bc", state, self.output.weight[candidates]) + self.output.bias[candidates]

    def forward(self, seq, exclude=None):
        scores = self.item_scores(self.state(seq))
        return scores.masked_fill(exclude, float("-inf")) if exclude is not None else scores

    @torch.no_grad()
    def recommend(self, seq, k=10, exclude=None):
        if not 1 <= k <= self.n_items:
            raise ValueError("k must be between 1 and catalog size")
        was = self.training
        self.eval()
        try:
            return self(seq, exclude).topk(k, dim=1).indices
        finally:
            self.train(was)
