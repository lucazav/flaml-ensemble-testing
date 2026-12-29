"""Versioned tree portfolios and balanced FLAML starting queues."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import ClassVar

import numpy as np

LEARNERS = ("rf", "extra_tree", "lgbm")
KINDS = ("binary", "multiclass", "regression")
PORTFOLIO_SIZE = 15

_DIGEST = re.compile(r"[0-9a-f]{64}")
_DOCUMENT_FIELDS = {
    "schema_version",
    "flaml_version",
    "source_manifest_sha256",
    "grid_sha256",
    "builder_revision",
    "seed",
    "by_kind",
    "sha256",
}
_NUMBER = (int, float)
_FOREST_DOMAINS = {
    "n_estimators": ((int,), 4, 128),
    "max_features": (_NUMBER, math.ulp(0.0), 1.0),
    "max_leaves": ((int,), 4, 32767),
}
_LGBM_DOMAINS = {
    "n_estimators": ((int,), 4, 128),
    "num_leaves": ((int,), 4, 32767),
    "min_child_samples": ((int,), 2, 128),
    "learning_rate": (_NUMBER, 1 / 1024, 1),
    "log_max_bin": ((int,), 3, 10),
    "colsample_bytree": (_NUMBER, 0.01, 1),
    "reg_alpha": (_NUMBER, 1 / 1024, 1024),
    "reg_lambda": (_NUMBER, 1 / 1024, 1024),
}


def _native_scalar(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"cannot serialize {type(value).__name__} as JSON")


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_native_scalar)


def _sha256(value) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(literal: str) -> None:
    raise ValueError(f"non-finite JSON number {literal}")


def _decode(text: str):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


@dataclass(frozen=True, slots=True)
class Point:
    """An exact tree configuration, suitable for identifying effective trials."""

    learner: str
    params_json: str

    def __post_init__(self) -> None:
        if self.learner not in LEARNERS:
            raise ValueError(f"unknown learner {self.learner!r}")
        if not isinstance(self.params_json, str):
            raise TypeError("params_json must be a JSON string")
        params = _decode(self.params_json)
        if not isinstance(params, dict):
            raise TypeError("params_json must encode a JSON object")
        object.__setattr__(self, "params_json", _canonical_json(params))

    @classmethod
    def from_dict(cls, learner: str, params: Mapping[str, object]) -> Point:
        if not isinstance(params, Mapping) or any(not isinstance(key, str) for key in params):
            raise ValueError("point parameters must be an object with string keys")
        return cls(learner, _canonical_json(dict(params)))

    @property
    def config(self) -> dict:
        return json.loads(self.params_json)

    @property
    def id(self) -> str:
        return _sha256(self._document())

    def _document(self) -> dict:
        return {"learner": self.learner, "params": self.config}


def _check_domain(kind: str, point: Point) -> None:
    """Check fixed bounds before the adapter checks data-dependent FLAML domains."""
    classification_forest = point.learner != "lgbm" and kind != "regression"
    domains = _LGBM_DOMAINS if point.learner == "lgbm" else _FOREST_DOMAINS
    expected = set(domains)
    if classification_forest:
        expected.add("criterion")

    params = point.config
    if params.keys() != expected:
        missing = sorted(expected - params.keys())
        extra = sorted(params.keys() - expected)
        raise ValueError(
            f"{kind} {point.learner} parameters have missing keys {missing} and extra keys {extra}"
        )
    if classification_forest and params["criterion"] not in ("gini", "entropy"):
        raise ValueError(f"invalid criterion for {kind} {point.learner}")
    for key, (types, lower, upper) in domains.items():
        value = params[key]
        if type(value) not in types or not lower <= value <= upper:
            raise ValueError(f"invalid {key} for {kind} {point.learner}: {value!r}")


@dataclass(frozen=True, slots=True)
class Portfolio:
    """One immutable, round-robin starting sequence for each problem type."""

    schema_version: ClassVar[int] = 1
    flaml_version: ClassVar[str] = "3.1.0"

    source_manifest_sha256: str
    grid_sha256: str
    builder_revision: str
    seed: int
    _sequences: tuple[tuple[Point, ...], ...]
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        for field_name in ("source_manifest_sha256", "grid_sha256"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
                raise ValueError(f"invalid {field_name} digest")
        if not isinstance(self.builder_revision, str) or not self.builder_revision.strip():
            raise ValueError("builder_revision must be a nonempty string")
        if not isinstance(self.seed, (int, np.integer)) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

        sequences = tuple(tuple(points) for points in self._sequences)
        for kind, points in zip(KINDS, sequences, strict=True):
            if not 0 < len(points) <= PORTFOLIO_SIZE or len(points) % len(LEARNERS):
                raise ValueError(f"{kind} must have complete learner cycles up to {PORTFOLIO_SIZE} points")
            for index, point in enumerate(points):
                if not isinstance(point, Point) or point.learner != LEARNERS[index % len(LEARNERS)]:
                    raise ValueError(f"unbalanced learner cycle for {kind} at position {index + 1}")
                _check_domain(kind, point)

        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "_sequences", sequences)
        object.__setattr__(self, "sha256", _sha256(self._payload()))

    @classmethod
    def build(
        cls,
        *,
        by_kind: Mapping[str, Iterable[Point]],
        source_manifest_sha256: str,
        grid_sha256: str,
        builder_revision: str,
        seed: int,
    ) -> Portfolio:
        if by_kind.keys() != set(KINDS):
            raise ValueError(f"by_kind must contain exactly {', '.join(KINDS)}")
        return cls(
            source_manifest_sha256=source_manifest_sha256,
            grid_sha256=grid_sha256,
            builder_revision=builder_revision,
            seed=seed,
            _sequences=tuple(tuple(by_kind[kind]) for kind in KINDS),
        )

    @property
    def by_kind(self) -> Mapping[str, tuple[Point, ...]]:
        return MappingProxyType(dict(zip(KINDS, self._sequences, strict=True)))

    def starts(self, kind: str, prefix_size: int) -> dict[str, list[dict]]:
        """Return fresh config queues for a prefix consisting of complete cycles."""
        if kind not in KINDS:
            raise ValueError(f"unknown portfolio kind {kind!r}")
        points = self._sequences[KINDS.index(kind)]
        if (
            not isinstance(prefix_size, (int, np.integer))
            or isinstance(prefix_size, bool)
            or not 0 <= prefix_size <= len(points)
            or prefix_size % len(LEARNERS)
        ):
            raise ValueError(f"prefix_size must be a multiple of {len(LEARNERS)} from 0 to {len(points)}")
        if prefix_size == 0:
            return {}
        starts = {learner: [] for learner in LEARNERS}
        for point in points[:prefix_size]:
            starts[point.learner].append(point.config)
        return starts

    def _payload(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "flaml_version": self.flaml_version,
            "source_manifest_sha256": self.source_manifest_sha256,
            "grid_sha256": self.grid_sha256,
            "builder_revision": self.builder_revision,
            "seed": self.seed,
            "by_kind": {
                kind: [point._document() for point in points] for kind, points in self.by_kind.items()
            },
        }

    def save(self, path: str | Path) -> None:
        """Write a complete artifact with deterministic JSON formatting."""
        if any(len(points) != PORTFOLIO_SIZE for points in self._sequences):
            raise ValueError(f"a published portfolio requires {PORTFOLIO_SIZE} points per problem type")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {**self._payload(), "sha256": self.sha256}
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(document, handle, sort_keys=True, indent=2, allow_nan=False)
                handle.write("\n")
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def load_portfolio(path: str | Path) -> Portfolio:
    """Verify a local v1 artifact and load its immutable point sequences."""
    raw = _decode(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.keys() != _DOCUMENT_FIELDS:
        raise ValueError("invalid portfolio document fields")
    if type(raw["schema_version"]) is not int or raw["schema_version"] != Portfolio.schema_version:
        raise ValueError(f"unsupported schema_version {raw['schema_version']!r}")
    if raw["flaml_version"] != Portfolio.flaml_version:
        raise ValueError(f"unsupported flaml_version {raw['flaml_version']!r}")
    digest = raw.pop("sha256")
    if digest != _sha256(raw):
        raise ValueError("portfolio digest does not match its contents")

    by_kind = raw["by_kind"]
    if not isinstance(by_kind, dict) or by_kind.keys() != set(KINDS):
        raise ValueError(f"by_kind must contain exactly {', '.join(KINDS)}")
    sequences = {}
    for kind, points in by_kind.items():
        if not isinstance(points, list) or len(points) != PORTFOLIO_SIZE:
            raise ValueError(f"{kind} requires exactly {PORTFOLIO_SIZE} points")
        sequence = []
        for point in points:
            if not isinstance(point, dict) or point.keys() != {"learner", "params"}:
                raise ValueError(f"invalid {kind} point fields")
            sequence.append(Point.from_dict(point["learner"], point["params"]))
        sequences[kind] = sequence
    return Portfolio.build(
        by_kind=sequences,
        source_manifest_sha256=raw["source_manifest_sha256"],
        grid_sha256=raw["grid_sha256"],
        builder_revision=raw["builder_revision"],
        seed=raw["seed"],
    )
