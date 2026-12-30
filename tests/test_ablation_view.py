"""Check the self-contained effect chart without a browser dependency."""

from benchmarks.ablation_view import render


def test_two_budgets_and_metric_specific_bar_scales():
    def contrast(label, metric, value, practical):
        return {
            "practical": {
                "wins": int(practical == 1),
                "ties": int(practical == 0),
                "losses": int(practical == -1),
            },
            "task_results": [
                {
                    "panel": "original",
                    "name": label,
                    "task_id": 7,
                    "metric": metric,
                    "practical": practical,
                    "change": value,
                    "units": "auc" if metric == "roc_auc" else "relative_loss",
                }
            ],
        }

    def cell(effect):
        return {
            "all": {
                "contrasts": dict.fromkeys(
                    ("portfolio_main", "selector_main", "interaction", "joint"), effect
                )
            }
        }

    html = render(
        {
            "margins": {"roc_auc": [0.001, 0.005], "log_loss": [0.01, 0.05]},
            "trials": {
                "15": cell(contrast("<one>", "roc_auc", 0.002, 1)),
                "30": cell(contrast("two", "log_loss", -0.8, -1)),
            },
        }
    )
    assert "&lt;one&gt;" in html and "<one>" not in html
    assert "+0.0020" in html and "−80.00%" in html
    assert "--width:20.00%" in html and "--width:50.00%" in html
    assert 'id="t15"' in html and 'id="t30"' in html
    assert "<script" not in html and "https://" not in html
