"""Check the distributed portfolio without downloading development data."""

import pytest
from sklearn.datasets import make_classification, make_regression

from benchmarks import portfolio_build as build
from flaml_portfolio import PortfolioAutoML, load_portfolio


def test_rebuild_shipped_portfolio(tmp_path):
    destination = tmp_path / "replay.json"
    build.main(["--replay", "--artifact", str(destination)])
    assert destination.read_bytes() == build.ARTIFACT.read_bytes()


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_full_shipped_prefix(kind):
    artifact = load_portfolio(build.ARTIFACT)
    points = artifact.by_kind[kind]
    assert len(set(points)) == len(points) == 15
    assert all(point.config["n_estimators"] <= 12 for point in points[:3])
    options = {"n_samples": 240, "n_features": 10, "random_state": 8}
    if kind == "regression":
        X, y = make_regression(**options)
    else:
        X, y = make_classification(**options, n_classes=2 if kind == "binary" else 3, n_informative=6)
    model = PortfolioAutoML(portfolio=artifact, prefix_size=15)
    model.fit(X, y, task=kind, max_iter=15)
    assert model.n_starts_ == model.n_trials_ == 15
    assert [row["requested"] for row in model.trial_log_] == [point.config for point in points]
    assert not model.skipped_starts_
    assert model.predict(X[:5]).shape == (5,)
