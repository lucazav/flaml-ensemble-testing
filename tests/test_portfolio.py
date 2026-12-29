import hashlib
import json
import pickle

import numpy as np
import pytest

from flaml_portfolio import load_portfolio
from flaml_portfolio.portfolio import Point, Portfolio


def _points(kind):
    criterion = {} if kind == "regression" else {"criterion": "gini"}
    points = []
    for trees in (6, 12, 16, 24, 32):
        forest = {"n_estimators": trees, "max_features": 0.6, "max_leaves": 8, **criterion}
        lgbm = {
            "n_estimators": trees,
            "num_leaves": 8,
            "min_child_samples": 8,
            "learning_rate": 0.1,
            "log_max_bin": 8,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0009765625,
            "reg_lambda": 1.0,
        }
        points.extend(
            (
                Point.from_dict("rf", forest),
                Point.from_dict("extra_tree", forest),
                Point.from_dict("lgbm", lgbm),
            )
        )
    return points


def _portfolio(size=15):
    return Portfolio.build(
        by_kind={kind: _points(kind)[:size] for kind in ("binary", "multiclass", "regression")},
        source_manifest_sha256="a" * 64,
        grid_sha256="b" * 64,
        builder_revision="a1b2c3d",
        seed=np.int64(701),
    )


def _digest(document):
    payload = {key: value for key, value in document.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_starts_round_trip(tmp_path):
    path = tmp_path / "portfolio.json"
    rebuilt = tmp_path / "rebuilt.json"
    _portfolio().save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    loaded = load_portfolio(path)

    starts = loaded.starts("binary", 6)
    assert tuple(starts) == ("rf", "extra_tree", "lgbm")
    assert [[point["n_estimators"] for point in queue] for queue in starts.values()] == [[6, 12]] * 3
    assert starts["rf"][0] == {"n_estimators": 6, "max_features": 0.6, "max_leaves": 8, "criterion": "gini"}
    assert "criterion" not in loaded.starts("regression", 6)["rf"][0]
    starts["rf"][0]["n_estimators"] = 42
    starts["lgbm"].reverse()
    assert loaded.starts("binary", 6)["rf"][0]["n_estimators"] == 6
    assert load_portfolio(path).starts("binary", 6)["lgbm"][0]["n_estimators"] == 6
    assert raw["sha256"] == loaded.sha256 == _digest(raw)
    assert loaded.seed == 701 and isinstance(loaded.seed, int)

    pickle.loads(pickle.dumps(loaded)).save(rebuilt)
    assert path.read_bytes() == rebuilt.read_bytes()


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("tampered", "digest"),
        ("duplicate key", "duplicate"),
        ("non-finite", "finite"),
        ("unknown family", "learner"),
        ("missing parameter", "max_leaves"),
        ("unbalanced", "cycle"),
        ("out of domain", "n_estimators"),
        ("short", "15 points"),
        ("schema version", "schema_version"),
        ("FLAML version", "flaml_version"),
    ],
)
def test_rejects_bad_artifact(tmp_path, case, match):
    path = tmp_path / "portfolio.json"
    _portfolio().save(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    points = document["by_kind"]["binary"]
    if case == "tampered":
        points[0]["params"]["n_estimators"] = 7
    elif case == "unknown family":
        points[0]["learner"] = "xgboost"
    elif case == "missing parameter":
        del points[0]["params"]["max_leaves"]
    elif case == "unbalanced":
        points[0], points[1] = points[1], points[0]
    elif case == "out of domain":
        points[0]["params"]["n_estimators"] = 129
    elif case == "short":
        del points[-3:]
    elif case == "schema version":
        document["schema_version"] = 2
    elif case == "FLAML version":
        document["flaml_version"] = "3.2.0"

    if case != "tampered":
        document["sha256"] = _digest(document)
    raw = json.dumps(document)
    if case == "duplicate key":
        raw = raw.replace('"n_estimators": 6', '"n_estimators": 6, "n_estimators": 6', 1)
    elif case == "non-finite":
        raw = raw.replace('"learning_rate": 0.1', '"learning_rate": NaN', 1)
    path.write_text(raw, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_portfolio(path)


def test_point_identity_preserves_exact_values_and_includes_learner():
    point = Point.from_dict("rf", {"n_estimators": np.int64(6), "max_features": np.float64(0.6)})
    assert point.config == {"max_features": 0.6, "n_estimators": 6}
    assert point.id == Point("rf", '{"max_features": 0.6, "n_estimators": 6}').id
    assert point.id != Point.from_dict("extra_tree", point.config).id
    assert point.id != Point.from_dict("rf", {**point.config, "max_features": 0.5999999999999999}).id


def test_smaller_portfolio_accepts_only_balanced_prefixes(tmp_path):
    portfolio = _portfolio(3)
    assert portfolio.starts("binary", 0) == {}
    assert len(portfolio.starts("binary", np.int64(3))["rf"]) == 1
    for prefix in (-3, 1, 6, True, 3.0):
        with pytest.raises(ValueError, match="prefix"):
            portfolio.starts("binary", prefix)
    with pytest.raises(ValueError, match="kind"):
        portfolio.starts("unknown", 0)
    with pytest.raises(ValueError, match="15 points"):
        portfolio.save(tmp_path / "small.json")
