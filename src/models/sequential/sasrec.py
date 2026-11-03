"""SASRec (Kang & McAuley, 2018): codificador secuencial con auto-atención causal.

El modelo recibe el estado `s_t` de data_layer.md §6: los últimos W **eventos** del usuario antes del
punto de decisión (re-escuchas incluidas), como `item_idx` en orden cronológico. Los devuelve como una
representación `h_t` de dimensión `d` y la puntúa contra TODO el catálogo con los embeddings de ítem
compartidos (pesos atados entre entrada y salida):

    score(i | s_t) = h_t · e_i                    i = 0..n_items-1

Convenciones:
- Los `item_idx` del proyecto (0..n_items-1) se desplazan +1 dentro del modelo: el índice 0 es el
  padding. Quien llama usa siempre `item_idx` originales y `-1` como relleno (ver `pad_windows`).
- El relleno va a la IZQUIERDA, así el último evento de la ventana queda siempre en la posición L-1 y
  `h_t` es la salida de esa posición.
- El catálogo NO se filtra: el vector de scores tiene `n_items` columnas (56.512 en Music4All-Onion).
  Ocultar lo ya escuchado (ADR-002) se hace con `exclude`, no recortando el catálogo.

Este módulo solo define la arquitectura y el cálculo de scores; el entrenamiento (muestreo de puntos de
decisión, pérdida, ventana W) vive aparte.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = -1   # relleno en las ventanas de entrada (item_idx válidos son >= 0)


def pad_windows(seqs, max_len):
    """Lista de secuencias de `item_idx` -> tensor (B, max_len) con relleno `PAD` a la izquierda.

    Si una secuencia es más larga que `max_len` se conservan los últimos `max_len` eventos.
    """
    out = np.full((len(seqs), max_len), PAD, dtype=np.int64)
    for r, s in enumerate(seqs):
        s = np.asarray(s, dtype=np.int64)[-max_len:]
        if len(s):
            out[r, -len(s):] = s
    return torch.from_numpy(out)


class _Block(nn.Module):
    """Bloque pre-LN: auto-atención causal multi-cabeza + feed-forward punto a punto."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        assert d % heads == 0, "d debe ser múltiplo de heads"
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x, attn_mask):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class SASRec(nn.Module):
    name = "SASRec"

    def __init__(self, n_items, max_len=50, d=64, heads=2, layers=2, dropout=0.2):
        super().__init__()
        self.n_items, self.max_len, self.d = n_items, max_len, d
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)   # 0 = padding
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(_Block(d, heads, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.apply(self._init)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    @property
    def label(self):
        return f"SASRec(W={self.max_len}, d={self.d}, L={len(self.blocks)})"

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    # --- codificación ----------------------------------------------------
    def encode(self, seq):
        """`seq`: (B, L) de `item_idx` con `PAD` a la izquierda, L <= max_len.

        Devuelve (B, L, d): la representación de cada prefijo (sirve para entrenar con todas las
        posiciones a la vez). Las posiciones de relleno salen en cero.
        """
        B, L = seq.shape
        if L > self.max_len:
            raise ValueError(f"la secuencia tiene {L} eventos y max_len={self.max_len}")
        valid = seq >= 0                                             # (B, L)
        ids = torch.where(valid, seq + 1, torch.zeros_like(seq))     # desplaza +1; relleno -> 0
        # posiciones contadas desde la derecha: el último evento siempre usa la misma posición
        pos = torch.arange(self.max_len - L, self.max_len, device=seq.device)
        x = self.item_emb(ids) * math.sqrt(self.d) + self.pos_emb(pos)
        x = self.drop(x) * valid.unsqueeze(-1)
        # (B,1,L,L): j atiende a i si i <= j y i no es relleno; la diagonal siempre, para que las
        # filas de relleno no queden sin claves (softmax sobre vacío -> NaN)
        causal = torch.ones(L, L, dtype=torch.bool, device=seq.device).tril()
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)
        mask = (causal[None] & valid[:, None, :]) | eye[None]
        mask = mask.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, mask) * valid.unsqueeze(-1)
        return self.ln(x) * valid.unsqueeze(-1)

    def state(self, seq):
        """Representación `h_t` de la secuencia: salida del último evento. (B, d)."""
        return self.encode(seq)[:, -1]

    # --- puntajes --------------------------------------------------------
    def item_scores(self, h):
        """Puntajes de representaciones `h` (..., d) contra el catálogo completo: (..., n_items)."""
        return h @ self.item_emb.weight[1:].T

    def candidate_scores(self, h, cand):
        """Puntajes de `h` (B, d) solo contra los ítems `cand` (B, C) en `item_idx`: (B, C).

        Para la variante con softmax muestreado (costo medido en `src/report/sequential_cost.py`).
        """
        return torch.einsum("bd,bcd->bc", h, self.item_emb(cand + 1))

    def forward(self, seq, exclude=None):
        """Scores de `s_t` contra cada ítem del catálogo. (B, n_items).

        `exclude`: máscara booleana (B, n_items) de ítems ocultos (lo escuchado antes de `t`);
        reciben `-inf`, por lo que el softmax les da probabilidad 0.
        """
        scores = self.item_scores(self.state(seq))
        if exclude is not None:
            scores = scores.masked_fill(exclude, float("-inf"))
        return scores

    @torch.no_grad()
    def recommend(self, seq, k=10, exclude=None):
        """Top-k `item_idx` por fila, de mayor a menor score. (B, k)."""
        was = self.training
        self.eval()
        try:
            return self(seq, exclude).topk(k, dim=1).indices
        finally:
            self.train(was)
