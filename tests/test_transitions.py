"""F6.1 — transiciones offline (s_t, a_t, s_{t+1}): alineación sobre una secuencia conocida y contra los datos."""
import numpy as np
import pytest

from src.data.temporal import load_sequences
from src.data.temporal_split import load_temporal_split
from src.models.sequential import PAD, SequenceStore, TrainLoader, TransitionLoader

W = 4


def toy_store(last_item=8, last_first=True):
    """Un usuario: pos 0..8 = 5 7 5 9 7 5 3 3 X. Descubrimientos: pos 0, 1, 3, 6 (y la 8 si `last_first`).
    train_end = 8: el evento 8 es de val. Puntos de decisión de train: pos 1, 3 y 6."""
    items = np.array([5, 7, 5, 9, 7, 5, 3, 3, last_item], dtype=np.int32)
    first = np.array([1, 1, 0, 1, 0, 0, 1, 0, last_first], dtype=bool)
    return SequenceStore(np.array([0]), items, first, np.array([0, 9]), np.array([8]), np.array([9]), n_items=10)


def batch_of(store):
    return next(iter(TransitionLoader(store, W, batch_size=10, shuffle=False)))


def seen(mask_row):
    return set(np.flatnonzero(mask_row.numpy()).tolist())


def test_alineacion_sobre_una_secuencia_conocida():
    b = batch_of(toy_store())
    assert b["target"].tolist() == [7, 9, 3]                          # a_t: los descubrimientos pos 1, 3, 6
    # s_t: lo anterior al descubrimiento
    assert b["seq"].tolist() == [[PAD, PAD, PAD, 5], [PAD, 5, 7, 5], [5, 9, 7, 5]]
    # s_{t+1}: lo anterior al SIGUIENTE descubrimiento; incluye a_t y las re-escuchas de entremedio
    assert b["next_seq"][0].tolist() == [PAD, 5, 7, 5]                # pos 0..2: a_t=7 y la re-escucha de 5
    assert b["next_seq"][1].tolist() == [5, 9, 7, 5]                  # pos 2..5: a_t=9 y las re-escuchas de 7 y 5
    assert b["done"].tolist() == [False, False, True]                 # el último de train es terminal
    assert b["next_seq"][2].tolist() == [PAD] * W                     # terminal: solo relleno
    # ítems ocultos: todo lo escuchado antes; en s_{t+1} ya entra a_t
    assert [seen(r) for r in b["exclude"]] == [{5}, {5, 7}, {5, 7, 9}]
    assert [seen(r) for r in b["next_exclude"]] == [{5, 7}, {5, 7, 9}, set()]
    assert not any(b["exclude"][i, b["target"][i]] for i in range(3))   # el objetivo nunca está oculto


def test_el_siguiente_estado_contiene_al_objetivo_y_no_cruza_train_end():
    b = batch_of(toy_store())
    for i in range(2):
        assert b["target"][i].item() in b["next_seq"][i].tolist()
        assert b["next_exclude"][i, b["target"][i]]
    assert 3 not in seen(b["next_exclude"][1])        # el descubrimiento 3 (pos 6) es el siguiente: no se ve en s_{t+1}


def test_relistens_se_cuentan_solo_dentro_de_train():
    assert batch_of(toy_store())["relistens"].tolist() == [1, 0, 1]   # 7 en pos 1 y 4; 9 una vez; 3 en pos 6 y 7
    # un evento posterior a train_end (val) que repite el ítem 3 no cambia la cuenta
    assert batch_of(toy_store(last_item=3, last_first=False))["relistens"].tolist() == [1, 0, 1]
    # ni un descubrimiento en val cuenta como siguiente estado
    b = batch_of(toy_store())
    assert b["done"].sum() == 1 and (b["next_exclude"][2] == 0).all()


def test_loader_de_transiciones_es_un_trainloader():
    s = toy_store()
    t, base = TransitionLoader(s, W, 2, shuffle=False), TrainLoader(s, W, 2, shuffle=False)
    assert len(t) == len(base)
    for x, y in zip(t, base):
        assert all((x[k] == y[k]).all() for k in y)
        assert {"next_seq", "next_exclude", "done", "relistens"} <= set(x)


# --- contra los datos reales (muestra pequeña) ----------------------------------------------------
@pytest.fixture(scope="module")
def real():
    *_, bnd = load_temporal_split()
    users = bnd.user_idx.to_numpy()[:150]
    ev = {u: g for u, g in load_sequences(users=users).groupby("user_idx")}
    return SequenceStore.load(users=users), bnd.set_index("user_idx"), ev


def test_real_siguiente_descubrimiento_y_terminales(real):
    store, bnd, ev = real
    loader = TransitionLoader(store, 50, batch_size=64, shuffle=False)
    rows, pos, nxt = loader.rows, loader.pos, loader.next_pos
    assert len(rows) == len(nxt) == len(TrainLoader(store, 50).rows)
    for r in np.unique(rows)[:60]:
        p = pos[rows == r]
        assert (nxt[rows == r][:-1] == p[1:]).all() and nxt[rows == r][-1] == -1   # solo el último es terminal
    ok = nxt >= 0
    te = bnd.train_end.to_numpy()[np.searchsorted(bnd.index.to_numpy(), store.users[rows])]
    assert (nxt[ok] < te[ok]).all() and (nxt[ok] > pos[ok]).all()                   # no cruza train_end


def test_real_alineacion_contra_la_trayectoria(real):
    store, bnd, ev = real
    loader = TransitionLoader(store, 50, batch_size=128, shuffle=False)
    batches = list(loader)
    for b, start in ((batches[0], 0), (batches[-1], (len(batches) - 1) * 128)):
        for i in range(0, len(b["target"]), 7):
            j = start + i
            u, p, q = int(store.users[loader.rows[j]]), int(loader.pos[j]), int(loader.next_pos[j])
            items = ev[u].item_idx.to_numpy()
            te = int(bnd.loc[u, "train_end"])
            assert items[p] == b["target"][i].item() and ev[u].is_first_listen.to_numpy()[p]
            assert b["relistens"][i].item() == int((items[:te] == items[p]).sum()) - 1
            if q < 0:
                assert b["done"][i] and (b["next_seq"][i] == PAD).all() and not b["next_exclude"][i].any()
            else:
                assert not b["done"][i] and ev[u].is_first_listen.to_numpy()[q] and q < te
                assert b["next_seq"][i][b["next_seq"][i] != PAD].tolist() == items[max(0, q - 50):q].tolist()
                assert seen(b["next_exclude"][i]) == set(items[:q].tolist())
