import numpy as np
import pytest

from src.report.reward_candidates_explore import penalty, immediate_reward, matched_alpha


@pytest.mark.parametrize('kind', ['relative_clipped', 'symmetric_ratio'])
def test_scale_invariance_and_undefined_reference(kind):
    p = np.array([0., 50., 150., 500.])
    c, valid = penalty(p, 100., kind)
    scaled, _ = penalty(p * 123, 100. * 123, kind)
    np.testing.assert_allclose(c, scaled)
    assert valid.all() and ((0 <= c) & (c <= 1)).all()
    cost, mask = penalty([50., 50., 0.], [0., np.nan, 100.], kind)
    np.testing.assert_array_equal(mask, [False, False, True])
    np.testing.assert_array_equal(cost, [0., 0., 1.])
    with pytest.raises(ValueError):
        penalty([-1.], 100., kind)


def test_candidates_change_relative_priorities():
    a, _ = penalty([50., 150., 200.], 100., 'relative_clipped')
    b, _ = penalty([50., 150., 200.], 100., 'symmetric_ratio')
    assert a[0] == a[1] and b[0] > b[1]
    assert b[0] == b[2] and a[0] < a[2]


def test_zero_alpha_recovers_B_and_reward_is_not_silently_clipped():
    base = np.array([1., 2., 1.])
    cost = np.array([1., .25, 0.])
    np.testing.assert_array_equal(immediate_reward(base, cost, 0), base)
    assert immediate_reward(base, cost, 2)[0] == -1
    with pytest.raises(ValueError):
        immediate_reward(base, cost, -1)


def test_matched_attenuation_calibrates_both_shapes():
    base = np.array([1., 2., 1., 2.])
    alphas = []
    for name in ['relative_clipped', 'symmetric_ratio']:
        c, _ = penalty([50., 150., 200., 400.], 100., name)
        alpha = matched_alpha(base, c, .1)
        r = immediate_reward(base, c, alpha)
        assert np.mean((base - r) / base) == pytest.approx(.1)
        alphas.append(alpha)
    assert alphas[0] != pytest.approx(alphas[1])
    assert matched_alpha(base, np.zeros(4), 0) == 0
    with pytest.raises(ValueError):
        matched_alpha(base, np.zeros(4), .1)


def test_item_penalty_does_not_equal_list_median_objective():
    balanced = np.array([10.] * 4 + [100.] * 2 + [1000.] * 4)
    centered = np.full(10, 100.)
    assert np.median(balanced) == np.median(centered) == 100
    for name in ['relative_clipped', 'symmetric_ratio']:
        assert penalty(balanced, 100., name)[0].mean() > 0
        assert penalty(centered, 100., name)[0].mean() == 0
