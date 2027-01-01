"""Unit tests for the HG-STGN reference implementation (run: python -m pytest code/v2/tests -q)."""
import itertools
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from v2.models.data import DayBatcher, DayCubes  # noqa: E402
from v2.models.graph import edge_softmax, grid_graph, in_degree, neighbor_mean  # noqa: E402
from v2.models.hgstgn import HGSTGN, HGSTGNConfig, count_parameters  # noqa: E402
from v2.models.losses import focal_bce_with_logits, load_balance, total_loss  # noqa: E402

P, Q, R, C, L = 5, 6, 4, 4, 7


def _inputs(b=2, rows=4, cols=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = rows * cols
    ei = grid_graph(rows, cols)
    return dict(
        x_hist=torch.randn(b, n, L, P, generator=g),
        x_fcst=torch.randn(b, n, Q, generator=g),
        x_static=torch.randn(n, R, generator=g),
        x_cal=torch.randn(b, C, generator=g),
        edge_index=ei,
        base_logit=torch.randn(b, n, generator=g),
    )


def _model(**kw):
    torch.manual_seed(0)
    cfg = HGSTGNConfig(n_hist_feat=P, n_fcst_feat=Q, n_static_feat=R, n_cal_feat=C, hist_len=L, d_model=16, n_experts=3, **kw)
    return HGSTGN(cfg).eval()


ABLATIONS = [dict(), dict(use_graph=False), dict(use_gate=False), dict(use_temporal=False), dict(use_fcst=False),
             dict(gnn_type="gat"), dict(use_baseline_logit=True), dict(use_aux_magnitude=False), dict(n_gnn_layers=0)]


@pytest.mark.parametrize("kw", ABLATIONS)
def test_shapes_and_gates(kw):
    x = _inputs()
    m = _model(**kw)
    out = m(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"], base_logit=x["base_logit"])
    b, n = x["x_hist"].shape[:2]
    assert out["logit"].shape == (b, n) and out["magnitude"].shape == (b, n)
    g = out["gates"]
    assert torch.all(g >= 0) and torch.allclose(g.sum(-1), torch.ones(b, n), atol=1e-5)
    assert g.shape[-1] == (1 if kw.get("use_gate") is False else 3)
    assert count_parameters(m) > 0


@pytest.mark.parametrize("gnn_type", ["sage", "gat"])
def test_forward_backward_under_autocast(gnn_type):
    # The trainer uses mixed precision on GPU; CPU bfloat16 autocast exercises the same dtype mixing
    # (smoke job 22805813 failed in GATLayer index_add_ with half vs float).
    x = _inputs()
    m = _model(gnn_type=gnn_type).train()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = m(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"])
    out["logit"].float().sum().backward()
    assert torch.isfinite(out["logit"].float()).all()


def test_neighbor_mean_matches_dense():
    ei = grid_graph(3, 4)
    n = 12
    z = torch.randn(2, n, 5)
    a = torch.zeros(n, n)
    a[ei[1], ei[0]] = 1.0  # row = destination
    dense = (a @ z) / a.sum(1, keepdim=True).clamp(min=1)
    assert torch.allclose(neighbor_mean(z, ei, in_degree(ei, n)), dense, atol=1e-6)


def test_edge_softmax_sums_to_one():
    ei = grid_graph(3, 3)
    s = torch.randn(2, ei.shape[1])
    w = edge_softmax(s, ei[1], 9)
    tot = torch.zeros(2, 9).index_add_(1, ei[1], w)
    assert torch.allclose(tot, torch.ones(2, 9), atol=1e-6)


def test_permutation_equivariance():
    x = _inputs(rows=3, cols=4)
    m = _model()
    out = m(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"])["logit"]
    n = 12
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n)
    ei2 = inv[x["edge_index"]]
    out2 = m(x["x_hist"][:, perm], x["x_fcst"][:, perm], x["x_static"][perm], x["x_cal"], ei2)["logit"]
    assert torch.allclose(out[:, perm], out2, atol=1e-5)


def _changed(m, x, node, target):
    base = m(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"])["logit"][:, target]
    xs = {k: v.clone() for k, v in x.items()}
    xs["x_fcst"][:, node] += 5.0
    xs["x_hist"][:, node] += 5.0
    new = m(xs["x_hist"], xs["x_fcst"], xs["x_static"], xs["x_cal"], xs["edge_index"])["logit"][:, target]
    return not torch.allclose(base, new, atol=1e-6)


def test_receptive_field():
    # 1 x 7 path graph: node 0 - 1 - 2 - 3 - 4 - 5 - 6
    x = _inputs(rows=1, cols=7)
    m_none = _model(use_graph=False)
    assert not _changed(m_none, x, node=1, target=0), "no graph: neighbours must not matter"
    m_k2 = _model(n_gnn_layers=2, gate_uses_neighbors=True)
    assert _changed(m_k2, x, node=1, target=0), "1-hop neighbour must matter"
    assert _changed(m_k2, x, node=2, target=0), "2-hop neighbour must matter with 2 layers"
    assert not _changed(m_k2, x, node=3, target=0), "3-hop node must not matter with 2 layers"


def test_gradients_reach_all_parameters():
    x = _inputs()
    m = _model(use_baseline_logit=True).train()
    out = m(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"], base_logit=x["base_logit"])
    y = (torch.rand_like(out["logit"]) < 0.2).float()
    loss, _ = total_loss(out, y, torch.rand_like(y), torch.ones_like(y, dtype=torch.bool),
                         {"kind": "focal", "lambda_mag": 0.5, "lambda_bal": 0.01})
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, missing


def test_baseline_variant_needs_logit():
    x = _inputs()
    m = _model(use_baseline_logit=True)
    with pytest.raises(ValueError):
        m(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"])


def test_losses():
    logit = torch.randn(3, 10)
    y = (torch.rand(3, 10) < 0.3).float()
    mask = torch.ones(3, 10, dtype=torch.bool)
    plain = F.binary_cross_entropy_with_logits(logit, y)
    assert torch.allclose(focal_bce_with_logits(logit, y, mask, gamma=0.0, alpha=None), plain, atol=1e-6)
    mask2 = mask.clone()
    mask2[:, 5:] = False
    part = F.binary_cross_entropy_with_logits(logit[:, :5], y[:, :5])
    assert torch.allclose(focal_bce_with_logits(logit, y, mask2, gamma=0.0, alpha=None), part, atol=1e-6)
    uniform = torch.full((2, 6, 3), 1 / 3)
    uniform[..., 0] += 1e-4  # tie-break so argmax is defined
    uniform = uniform / uniform.sum(-1, keepdim=True)
    collapsed = F.one_hot(torch.zeros(2, 6, dtype=torch.long), 3).float()
    ones = torch.ones(2, 6, dtype=torch.bool)
    assert load_balance(collapsed, ones) > load_balance(uniform, ones)


def test_deterministic():
    x = _inputs()
    a = _model()(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"])["logit"]
    b = _model()(x["x_hist"], x["x_fcst"], x["x_static"], x["x_cal"], x["edge_index"])["logit"]
    assert torch.equal(a, b)


def test_day_batcher_windows():
    n, t = 6, 30
    rng = np.random.default_rng(0)
    cubes = DayCubes(hist=rng.normal(size=(n, t, P)).astype("float32"), fcst=rng.normal(size=(n, t, Q)).astype("float32"),
                     static=rng.normal(size=(n, R)).astype("float32"), cal=rng.normal(size=(t, C)).astype("float32"),
                     y=(rng.random((n, t)) < 0.1).astype("float32"), ymag=rng.random((n, t)).astype("float32"),
                     mask=np.ones((n, t), bool))
    bt = DayBatcher(cubes, days=range(t), hist_len=L)
    assert bt.days.min() == L - 1, "days without a full history window are dropped"
    b = bt.batch(np.array([10, 20]))
    assert b["x_hist"].shape == (2, n, L, P)
    np.testing.assert_array_equal(b["x_hist"][1, 3].numpy(), cubes.hist[3, 20 - L + 1:21])
    np.testing.assert_array_equal(b["x_fcst"][0, 2].numpy(), cubes.fcst[2, 10])
    np.testing.assert_array_equal(b["y"][1].numpy(), cubes.y[:, 20])
