import pytest
import torch

from src.models.sequential import SASRec, pad_windows

N = 300


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SASRec(N, max_len=8, d=16, heads=2, layers=2, dropout=0.0).eval()


def test_pad_windows_rellena_a_la_izquierda_y_trunca():
    w = pad_windows([[5, 6], [1, 2, 3, 4, 5]], 4)
    assert w.tolist() == [[-1, -1, 5, 6], [2, 3, 4, 5]]


def test_scores_cubren_todo_el_catalogo(model):
    s = model(pad_windows([[1, 2, 3], [7]], 8))
    assert s.shape == (2, N) and torch.isfinite(s).all()


def test_el_relleno_no_cambia_el_estado(model):
    a = model.state(pad_windows([[4, 5, 6]], 8))
    b = model.state(pad_windows([[4, 5, 6]], 5))
    assert torch.allclose(a, b, atol=1e-5)


def test_causalidad_el_futuro_no_afecta_el_pasado(model):
    x = pad_windows([[1, 2, 3, 4]], 8)
    y = x.clone(); y[0, -1] = 99
    assert torch.allclose(model.encode(x)[:, :-1], model.encode(y)[:, :-1], atol=1e-5)
    assert not torch.allclose(model.state(x), model.state(y))


def test_exclude_y_recommend(model):
    seq = pad_windows([[1, 2, 3]], 8)
    top = model.recommend(seq, k=5)
    ex = torch.zeros(1, N, dtype=torch.bool); ex[0, top[0]] = True
    assert not set(model.recommend(seq, k=5, exclude=ex)[0].tolist()) & set(top[0].tolist())


def test_secuencia_vacia_no_da_nan(model):
    assert torch.isfinite(model(pad_windows([[]], 8))).all()


def test_entrena_un_paso(model):
    model.train()
    seq = pad_windows([[1, 2, 3, 4]], 8)
    loss = torch.nn.functional.cross_entropy(model(seq), torch.tensor([5]))
    loss.backward()
    assert model.item_emb.weight.grad is not None


# --- F5.2: dataloader y adaptador (datos reales, muestra pequeña) ---------------------------------
import numpy as np

from src.data.loader import load_temporal_dataset
from src.data.temporal import load_sequences
from src.data.temporal_split import load_temporal_split
from src.eval.runner import evaluate
from src.models.sequential import PAD, SASRecRecommender, SequenceStore, TrainLoader

W = 8


@pytest.fixture(scope="module")
def sample():
    *_, bnd = load_temporal_split()
    return bnd.user_idx.to_numpy()[:150]


@pytest.fixture(scope="module")
def store(sample):
    return SequenceStore.load(users=sample)


@pytest.fixture(scope="module")
def bnd_s(sample):
    *_, bnd = load_temporal_split()
    return bnd.set_index("user_idx").loc[sample]


@pytest.fixture(scope="module")
def ev(sample):
    return {u: g for u, g in load_sequences(users=sample).groupby("user_idx")}


def test_store_no_tiene_eventos_de_test(store, bnd_s, sample):
    assert (np.diff(store.offset) == bnd_s.val_end.to_numpy()).all()


def test_ventanas_de_evaluacion_por_corte(store, bnd_s, ev, sample):
    for cut, col in (("val", "train_end"), ("test", "val_end")):
        w = store.eval_windows(sample, cut, W)
        for row, u in zip(w, sample):
            e = int(bnd_s.loc[u, col])
            want = ev[u].item_idx.to_numpy()[max(0, e - W):e]
            got = row[row != PAD]
            assert got.tolist() == want.tolist()
            assert (row[:W - len(want)] == PAD).all()


def test_puntos_de_decision_y_batches(store, bnd_s, ev):
    loader = TrainLoader(store, W, batch_size=64, seed=1)
    n = 0
    for b in loader:
        assert b["seq"].shape[1] == W and b["exclude"].shape[1] == store.n_items
        assert not b["exclude"].gather(1, b["target"][:, None]).any()   # el objetivo nunca está oculto
        n += len(b["target"])
    # recuento independiente con pandas
    want = 0
    for u, g in ev.items():
        te = int(bnd_s.loc[u, "train_end"])
        want += int(g.is_first_listen.to_numpy()[1:te].sum())
    assert n == want == len(loader.rows)


def test_batch_coincide_con_la_trayectoria(store, bnd_s, ev):
    loader = TrainLoader(store, W, batch_size=32, shuffle=False)
    b = next(iter(loader))
    r, p = int(loader.rows[0]), int(loader.pos[0])
    u = int(store.users[r])
    items = ev[u].item_idx.to_numpy()
    assert p < bnd_s.loc[u, "train_end"] and ev[u].is_first_listen.to_numpy()[p]
    assert b["target"][0].item() == items[p]
    assert b["seq"][0][b["seq"][0] != PAD].tolist() == items[max(0, p - W):p].tolist()
    assert set(np.flatnonzero(b["exclude"][0].numpy())) == set(items[:p].tolist())


def test_loader_reproducible_por_epoca(store):
    a, b = TrainLoader(store, W, 16, seed=3), TrainLoader(store, W, 16, seed=3)
    assert (next(iter(a))["target"] == next(iter(b))["target"]).all()
    b.set_epoch(1)
    assert not (next(iter(a))["target"] == next(iter(b))["target"]).all()


@pytest.mark.parametrize("cut", ["val", "test"])
def test_adaptador_con_evaluate(cut, sample):
    d = load_temporal_dataset(cut)
    d.eval_user_idx = sample
    with pytest.warns(UserWarning, match="sin entrenar"):
        m = SASRecRecommender(window=W, d=16, layers=1).fit(d)
    m.set_history(d.history_csr)
    recs = m.recommend_batch(sample, k=10)
    assert recs.shape == (len(sample), 10) and recs.dtype == np.int64
    for row, u in zip(recs, sample):
        assert len(set(row.tolist())) == 10
        assert not set(row.tolist()) & set(m._seen(u).tolist())
    per_user, recs2 = evaluate(m, d, k=10)
    assert (recs2 == recs).all() and len(per_user) == len(sample)


def test_candidate_scores_coincide_con_el_catalogo_completo(model):
    seq = pad_windows([[1, 2, 3], [7, 8]], 8)
    h = model.state(seq)
    cand = torch.tensor([[5, 0, 299], [10, 11, 12]])
    assert torch.allclose(model.candidate_scores(h, cand), model.item_scores(h).gather(1, cand), atol=1e-5)


def test_sample_users_es_reproducible_y_respeta_la_config():
    from src.data.config import load_config
    from src.models.sequential.data import sample_users
    cfg = load_config()
    cfg["sequential"] = {**cfg["sequential"], "n_users": 500}
    a, b = sample_users(cfg), sample_users(cfg)
    *_, bnd = load_temporal_split()
    assert len(a) == 500 and (a == b).all() and set(a) <= set(bnd.user_idx)
    cfg["sequential"]["n_users"] = None
    assert len(sample_users(cfg)) == len(bnd)


# --- F5.3: pérdida, bucle de entrenamiento y checkpoint ----------------------------------------------
import json

from src.data.config import load_config
from src.eval.persist import load_run
from src.models.sequential import next_item_loss, train_config


def test_next_item_loss_es_el_softmax_con_ocultos():
    logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
    exclude = torch.tensor([[False, True, False, False]])
    got = next_item_loss(logits.masked_fill(exclude, float("-inf")), torch.tensor([2]))
    want = -torch.log(torch.softmax(torch.tensor([2.0, 0.5, -1.0]), 0)[1])
    assert torch.allclose(got, want, atol=1e-6)


def test_train_config_rechaza_parametros_desconocidos():
    with pytest.raises(KeyError):
        train_config(load_config(), learning_rate=1)


def test_heads_deben_dividir_d():
    with pytest.raises(ValueError):
        SASRecRecommender(d=10, heads=4)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    d = load_temporal_dataset("val")
    t = train_config(load_config(), n_train_users=30, n_val_users=40, max_epochs=3, patience=5,
                     batch_size=32, log_every=2, limit=256, lr=3e-3)
    run = tmp_path_factory.mktemp("runs") / "SASRec_tiny"
    m = SASRecRecommender(window=W, d=16, layers=1, train=t, run_dir=run).fit(d)
    return d, t, run, m


def test_entrena_y_guarda_el_mejor_checkpoint(tiny_run):
    d, t, run, m = tiny_run
    h = m.history
    assert h["status"] in ("ok", "early_stop") and len(h["epochs"]) == 3 and h["log"]
    assert all(np.isfinite(e["loss"]) for e in h["log"])
    for f in ("model.pt", "config.json", "history.json", "topk.parquet", "per_user.parquet"):
        assert (run / f).exists()
    conf, per_user = load_run(run)
    assert conf["cut"] == "val" and conf["split_fingerprint"] == d.split_fingerprint
    assert conf["arch"]["window"] == W and conf["train"]["lr"] == 3e-3 and conf["checkpoint"] == "model.pt"
    assert conf["best"]["ndcg"] == max(e["ndcg"] for e in h["epochs"])
    assert len(per_user) == t["n_val_users"]


def test_checkpoint_recargable_reproduce_las_metricas(tiny_run):
    from src.models.sequential.train import samples, validate
    d, t, run, m = tiny_run
    val_u = samples(d.cfg, t)[1]
    m2 = SASRecRecommender.from_run(run).fit(d)
    m2.set_history(d.history_csr)
    *_, a = validate(m, d, val_u)
    *_, b = validate(m2, d, val_u)
    assert a["nDCG@10"] == pytest.approx(b["nDCG@10"]) == pytest.approx(json.loads((run / "config.json").read_text())["best"]["ndcg"])


def test_entrenar_en_test_esta_prohibido():
    d = load_temporal_dataset("test")
    with pytest.raises(ValueError, match="val"):
        SASRecRecommender(window=W, d=16, layers=1, train=train_config(load_config())).fit(d)


def test_perdida_no_finita_detiene_la_corrida(tmp_path):
    d = load_temporal_dataset("val")
    t = train_config(load_config(), n_train_users=20, n_val_users=20, max_epochs=2, batch_size=16, limit=64)
    m = SASRecRecommender(window=W, d=16, layers=1, train=t, run_dir=tmp_path / "r",
                          step_loss=lambda model, b: model(b["seq"]).sum() * float("nan")).fit(d)
    assert m.history["status"] == "diverged" and not m.history["epochs"]
    assert json.loads((tmp_path / "r" / "config.json").read_text())["status"] == "diverged"


# --- F5.4: evaluación completa y curvas ------------------------------------------------------------
def test_eval_dir_no_pisa_la_carpeta_del_checkpoint():
    from src.report.sasrec_eval import eval_dir
    from src.report.sasrec_curves import checkpoint_dir
    cfg = load_config()
    assert eval_dir(cfg, "val") != checkpoint_dir(cfg)
    assert eval_dir(cfg, "test").parts[-3:] == ("temporal", "test", "SASRec")


def test_el_checkpoint_versionado_se_recarga_y_coincide_con_su_config():
    from src.report.sasrec_curves import checkpoint_dir
    d = load_temporal_dataset("val")
    ck = checkpoint_dir(load_config())
    conf = json.loads((ck / "config.json").read_text())
    m = SASRecRecommender.from_run(ck, store=SequenceStore.load(users=np.arange(5))).fit(d)
    assert m.window == conf["arch"]["window"] and conf["split_fingerprint"] == d.split_fingerprint
