"""Use outer labels only after checking the complete prediction and schedule seal."""

from ..portfolio_run import _score_predictions
from ..study69.stats import _write_csv
from ..study105.archive import require
from ..study105.score import metadata, target
from . import OUT
from .archive import SEAL, arrays, choices, tables, validate
from .panel import load, read


def entries(table):
    for i, record, regime, arm, probe in choices(table):
        row = metadata(table, "prospective", record, regime, arm, table["budgets"][i], probe)
        checked = (
            len(probe["shortlist"]) if arm == "adaptive" else probe["trials"] if arm == "repeated" else 0
        )
        yield row | {
            "predictions": probe["prediction"],
            "rechecked": checked,
            "screening": probe.get("screening", 0.0),
        }


def main():
    seal = read(SEAL)
    require(seal == validate(), "Allocation or predictions changed")
    panel, predictions = load(), arrays()
    rows = []
    for table in tables():
        scores = {}
        for entry in entries(table):
            fold, token = entry["fold"], entry["predictions"]
            if (fold, token) not in scores:
                y, classes = target(panel[table["key"]], fold)
                scores[fold, token] = _score_predictions(predictions[token], y, table["metric"], classes)
            rows.append(entry | {"score": scores[fold, token]})
    require(len(rows) == seal["counts"]["selected"], "Missing scores")
    _write_csv(OUT / "runs.csv", rows, tuple(rows[0]))
    print(len(rows), "paired scores from", len(predictions), "distinct predictions")


if __name__ == "__main__":
    main()
