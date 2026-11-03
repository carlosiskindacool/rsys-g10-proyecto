"""F5.2 — Capa de datos de SASRec: de las secuencias temporales a tensores (data_layer.md §6).

`SequenceStore` guarda en memoria, por usuario elegible, los eventos (`item_idx`, `is_first_listen`)
**hasta `val_end`**: lo que viene después es test y el modelo no lo necesita nunca (ni para entrenar ni
para el corte `test`, cuya entrada llega justo hasta `val_end`). Así el store no contiene ningún evento de
test por construcción.

Todo se expresa en posiciones dentro de la trayectoria del usuario (ADR-003, una sola trayectoria
continua) y se usan las fronteras guardadas por F1.5 (`train_end`, `val_end`): aquí no se recalcula ningún
corte.

- Entrenamiento (`TrainLoader`): un ejemplo por descubrimiento con `1 <= pos < train_end`.
    seq     (B, W)  últimos W eventos antes de `pos` (re-escuchas incluidas), `PAD` a la izquierda
    target  (B,)    el ítem descubierto
    exclude (B, N)  todo lo que el usuario escuchó antes de `pos` (historial completo, no solo la ventana)
- Evaluación (`SequenceStore.eval_windows`): una ventana por usuario que termina en `train_end` (corte
  `val`) o en `val_end` (corte `test`).

El almacenamiento es compacto (int32 + bool); las ventanas y máscaras se arman por batch.
"""
import numpy as np
import pandas as pd
import torch

from ...data.build import processed_dir
from ...data.config import load_config
from ...data.temporal import load_sequences
from ...data.temporal_split import load_temporal_split
from .sasrec import PAD

CUTS = ("val", "test")


def pick_users(cfg, n, seed):
    """`n` usuarios elegibles al azar (`seed`), ordenados. `n=None` o `n >= elegibles` devuelve todos."""
    *_, bnd = load_temporal_split(cfg)
    users = np.sort(bnd.user_idx.to_numpy())
    if n is None or n >= len(users):
        return users
    return np.sort(np.random.default_rng(seed).choice(users, n, replace=False))


def sample_users(cfg=None):
    """Usuarios de entrenamiento: `sequential.n_users` elegibles al azar. `null` usa todos.

    Es independiente de `sample.n_users`, que submuestrea el dataset completo y reconstruye las tablas.
    """
    cfg = cfg or load_config()
    return pick_users(cfg, cfg["sequential"]["n_users"], cfg["sequential"]["seed"])


def sample_val_users(cfg=None, n=None):
    """Muestra FIJA de usuarios para validar (`sequential.val_users`): la misma para todo modelo (ADR-007)."""
    cfg = cfg or load_config()
    return pick_users(cfg, cfg["sequential"]["val_users"] if n is None else n, cfg["sequential"]["seed"] + 1)


class SequenceStore:
    def __init__(self, users, items, first, offset, train_end, val_end, n_items):
        self.users, self.items, self.first, self.offset = users, items, first, offset
        self.train_end, self.val_end, self.n_items = train_end, val_end, n_items
        self._row = np.full(int(users.max()) + 1, -1, dtype=np.int64)
        self._row[users] = np.arange(len(users))
        self._points = None

    @property
    def n_users(self):
        return len(self.users)

    # --- carga -----------------------------------------------------------
    @classmethod
    def load(cls, cfg=None, users=None, chunk=10_000, verbose=False):
        """Carga las trayectorias de `users` (por defecto, todos los elegibles del split temporal)."""
        cfg = cfg or load_config()
        *_, bnd = load_temporal_split(cfg)
        bnd = bnd.sort_values("user_idx")
        if users is not None:
            bnd = bnd[bnd.user_idx.isin(np.asarray(users))]
        users = bnd.user_idx.to_numpy()
        val_end_of = np.full(int(users.max()) + 1, -1, dtype=np.int64)
        val_end_of[users] = bnd.val_end.to_numpy()
        items, first, lens = [], [], []
        for s in range(0, len(users), chunk):
            ev = load_sequences(cfg, users=users[s:s + chunk],
                                columns=["user_idx", "item_idx", "is_first_listen"])
            u = ev.user_idx.to_numpy()
            starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
            n = np.diff(np.r_[starts, len(u)])
            pos = np.arange(len(u)) - np.repeat(starts, n)
            keep = pos < val_end_of[u]                       # nada de test
            items.append(ev.item_idx.to_numpy()[keep].astype(np.int32))
            first.append(ev.is_first_listen.to_numpy()[keep].astype(bool))
            lens.append(np.minimum(n, val_end_of[u[starts]]))
            if verbose:
                print(f"  SequenceStore: {min(s + chunk, len(users)):,}/{len(users):,} usuarios", flush=True)
        lens = np.concatenate(lens)
        if not np.array_equal(lens, bnd.val_end.to_numpy()):
            raise ValueError("las secuencias no coinciden con las fronteras del split temporal")
        n_items = len(pd.read_parquet(processed_dir(cfg) / "items.parquet", columns=["item_idx"]))
        return cls(users, np.concatenate(items), np.concatenate(first),
                   np.r_[0, np.cumsum(lens)].astype(np.int64),
                   bnd.train_end.to_numpy(), bnd.val_end.to_numpy(), n_items)

    # --- acceso ----------------------------------------------------------
    def rows(self, users):
        """Fila del store de cada `user_idx`. Falla si algún usuario no está cargado."""
        users = np.asarray(users, dtype=np.int64)
        ok = users < len(self._row)
        r = np.full(len(users), -1, dtype=np.int64)
        r[ok] = self._row[users[ok]]
        if (r < 0).any():
            raise KeyError(f"{int((r < 0).sum())} usuarios no están en el store (¿no son elegibles o no se cargaron?)")
        return r

    def cut_ends(self, rows, cut):
        """Posición (exclusiva) donde termina la entrada de cada fila en el corte: ADR-007."""
        if cut not in CUTS:
            raise ValueError("cut debe ser 'val' o 'test'")
        return (self.train_end if cut == "val" else self.val_end)[rows]

    def windows(self, rows, ends, window):
        """Últimos `window` eventos anteriores a `ends`, `PAD` a la izquierda. (B, window) int64."""
        rel = np.asarray(ends)[:, None] - window + np.arange(window)
        valid = rel >= 0
        idx = self.offset[rows][:, None] + np.where(valid, rel, 0)
        return np.where(valid, self.items[idx], PAD).astype(np.int64)

    def eval_windows(self, users, cut, window):
        """Una ventana por usuario con todo lo escuchado antes del corte."""
        rows = self.rows(users)
        return self.windows(rows, self.cut_ends(rows, cut), window)

    def history_mask(self, rows, ends):
        """(B, n_items) bool: ítems escuchados antes de `ends` (historial completo, no la ventana)."""
        ends = np.asarray(ends, dtype=np.int64)
        total = int(ends.sum())
        r = np.repeat(np.arange(len(rows)), ends)
        inner = np.arange(total) - np.repeat(np.cumsum(ends) - ends, ends)
        cols = self.items[np.repeat(self.offset[rows], ends) + inner]
        mask = np.zeros((len(rows), self.n_items), dtype=bool)
        mask[r, cols] = True
        return mask

    def decision_points(self, chunk=10_000):
        """(rows, pos) de los descubrimientos de train con al menos un evento previo (ADR-002)."""
        if self._points is None:
            rs, ps = [], []
            for s in range(0, self.n_users, chunk):
                lo, hi = s, min(s + chunk, self.n_users)
                a, b = self.offset[lo], self.offset[hi]
                n = np.diff(self.offset[lo:hi + 1])
                pos = np.arange(b - a) - np.repeat(self.offset[lo:hi] - a, n)
                ok = self.first[a:b] & (pos >= 1) & (pos < np.repeat(self.train_end[lo:hi], n))
                rs.append((np.repeat(np.arange(lo, hi), n)[ok]).astype(np.int32))
                ps.append(pos[ok].astype(np.int32))
            self._points = (np.concatenate(rs), np.concatenate(ps))
        return self._points

    def next_positions(self):
        """Posición del siguiente descubrimiento de train de cada punto de decisión; -1 si es el último.

        Los puntos de decisión salen ordenados por usuario y posición, y son todos los descubrimientos de
        train salvo el de la posición 0 (sin contexto), que siempre queda antes de cualquier otro. El
        siguiente de un punto es, entonces, el que lo sigue en su usuario.
        """
        rows, pos = self.decision_points()
        nxt = np.full(len(rows), -1, dtype=np.int32)
        same = rows[1:] == rows[:-1]
        nxt[:-1][same] = pos[1:][same]
        return nxt

    def relistens(self, chunk=5_000):
        """Re-escuchas posteriores de cada ítem descubierto, contadas SOLO dentro de train (pos < train_end).

        Es el número de veces que el usuario volvió a escuchar la canción después de descubrirla, hasta el
        final de su tramo de train. Nunca mira val ni test (data_layer.md §6): el store ni los contiene
        más allá de `val_end`, y aquí además se corta en `train_end`.
        """
        if getattr(self, "_relistens", None) is None:
            rows, pos = self.decision_points()
            out = np.empty(len(rows), dtype=np.int32)
            for s in range(0, self.n_users, chunk):
                lo, hi = s, min(s + chunk, self.n_users)
                a, b = self.offset[lo], self.offset[hi]
                n = np.diff(self.offset[lo:hi + 1])
                epos = np.arange(b - a) - np.repeat(self.offset[lo:hi] - a, n)
                local = np.repeat(np.arange(hi - lo, dtype=np.int64), n)
                ok = epos < np.repeat(self.train_end[lo:hi], n)
                keys, counts = np.unique(local[ok] * self.n_items + self.items[a:b][ok], return_counts=True)
                i0, i1 = np.searchsorted(rows, [lo, hi])
                r = rows[i0:i1].astype(np.int64)
                item = self.items[self.offset[r] + pos[i0:i1]].astype(np.int64)
                out[i0:i1] = counts[np.searchsorted(keys, (r - lo) * self.n_items + item)] - 1
            self._relistens = out
        return self._relistens


class TrainLoader:
    """Batches de entrenamiento: `{"seq", "target", "exclude"}` como tensores de torch.

    Una época recorre todos los puntos de decisión de train en orden aleatorio (determinista dada
    `seed` y la época; `set_epoch` cambia el orden). `limit` recorta la época a ese número de ejemplos.
    """

    def __init__(self, store, window, batch_size=256, seed=0, shuffle=True, limit=None, device="cpu"):
        self.store, self.window, self.batch_size = store, window, batch_size
        self.seed, self.shuffle, self.limit, self.device = seed, shuffle, limit, device
        self.epoch = 0
        self.rows, self.pos = store.decision_points()

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        n = len(self.rows) if self.limit is None else min(self.limit, len(self.rows))
        return -(-n // self.batch_size)

    def __iter__(self):
        order = np.arange(len(self.rows))
        if self.shuffle:
            order = np.random.default_rng(self.seed + self.epoch).permutation(order)
        if self.limit is not None:
            order = order[:self.limit]
        for s in range(0, len(order), self.batch_size):
            yield self._batch(order[s:s + self.batch_size])

    def _tensor(self, a):
        return torch.from_numpy(a).to(self.device)

    def _batch(self, sel):
        st = self.store
        rows, pos = self.rows[sel].astype(np.int64), self.pos[sel].astype(np.int64)
        return {
            "seq": self._tensor(st.windows(rows, pos, self.window)),
            "target": self._tensor(st.items[st.offset[rows] + pos].astype(np.int64)),
            "exclude": self._tensor(st.history_mask(rows, pos)),
        }


class TransitionLoader(TrainLoader):
    """F6.1 — Transiciones offline (s_t, a_t, s_{t+1}) para SQN: el `TrainLoader` más el siguiente estado.

    Una transición por descubrimiento de train (ADR-002), con las mismas claves que `TrainLoader`
    (`seq`, `target`, `exclude`: s_t, a_t y lo oculto en t) y, además:

        next_seq      (B, W)  s_{t+1}: los últimos W eventos antes del SIGUIENTE descubrimiento. Incluye
                              a_t y las re-escuchas de entremedio; `PAD` a la izquierda
        next_exclude  (B, N)  todo lo escuchado antes del siguiente descubrimiento (historial completo):
                              el `max` del objetivo TD se toma solo sobre los ítems fuera de esta máscara
        done          (B,)    True si es el último descubrimiento de train del usuario (terminal): no hay
                              siguiente estado, `next_seq` es solo relleno y `next_exclude` es todo False
        relistens     (B,)    veces que el usuario volvió a escuchar a_t, contadas solo dentro de train;
                              insumo de la recompensa de relevancia (los valores se fijan en F6.3)

    El estado siguiente no cruza `train_end`: el siguiente descubrimiento es siempre de train.
    """

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.next_pos = self.store.next_positions()
        self.rel = self.store.relistens()

    def _batch(self, sel):
        b = super()._batch(sel)
        st = self.store
        rows, nxt = self.rows[sel].astype(np.int64), self.next_pos[sel].astype(np.int64)
        done = nxt < 0
        ends = np.where(done, 0, nxt)                  # terminal: ventana y máscara vacías
        b.update(next_seq=self._tensor(st.windows(rows, ends, self.window)),
                 next_exclude=self._tensor(st.history_mask(rows, ends)),
                 done=self._tensor(done),
                 relistens=self._tensor(self.rel[sel].astype(np.int64)))
        return b
