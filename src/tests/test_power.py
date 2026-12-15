import numpy as np
import pandas as pd
import pytest

from figextract.power import FLOOR, components, recommend, var_mean


def _nested(s2_fig, s2_group, s2_epoch, N=400, G=10, E=3, seed=0):
    """Synthetic |% screen error| whose log follows the nested figure > group > epoch model."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, np.sqrt(s2_fig), N)[:, None, None]
    g = rng.normal(0, np.sqrt(s2_group), (N, G))[:, :, None]
    e = rng.normal(0, np.sqrt(s2_epoch), (N, G, E))
    y = 0.5 + f + g + e
    i, j, k = np.indices(y.shape)
    return pd.DataFrame({"Image ID": i.ravel(), "Group X": [chr(65 + x) for x in j.ravel()], "Group Hue": "",
                         "Iteration ID": k.ravel(), "Percent Screen Error": np.exp(y.ravel()) - FLOOR})


def test_components_recover_known_variances():
    c = components(_nested(0.5, 0.3, 0.2))
    assert (c["G"], c["E_obs"], c["N_obs"]) == (10, 3, 400)
    assert c["s2_fig"] == pytest.approx(0.5, rel=0.15)
    assert c["s2_group"] == pytest.approx(0.3, rel=0.1)
    assert c["s2_epoch"] == pytest.approx(0.2, rel=0.05)
    assert c["mean_y"] == pytest.approx(0.5, abs=0.1)


def test_single_epoch_folds_epoch_variance_into_group():
    c = components(_nested(0.5, 0.3, 0.2, E=1))
    assert np.isnan(c["s2_epoch"]) and c["s2_group"] == pytest.approx(0.5, rel=0.1)


def test_var_mean_formula_and_recommend():
    c = {"s2_fig": 1.0, "s2_group": 2.0, "s2_epoch": 4.0, "G": 2.0}
    assert var_mean(c, N=10, E=2) == pytest.approx(1 / 10 + 2 / 20 + 4 / 40)
    assert var_mean({**c, "s2_epoch": np.nan}, N=10, E=2) == pytest.approx(0.2)
    grid = pd.DataFrame({"N": [10, 10, 20], "E": [1, 1, 1], "calls": [10, 10, 20], "ci_halfwidth": [0.3, 0.5, 0.2]})
    r = recommend(grid, target=0.25, quantile=0.5)
    assert r.set_index("N")["meets_target"].to_dict() == {10: False, 20: True}
