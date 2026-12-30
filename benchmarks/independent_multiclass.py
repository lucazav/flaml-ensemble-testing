"""Load the pinned independent multiclass panel without fitting any estimators."""

import io
import json
from functools import partial
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import arff
import pandas as pd

from .data import _read_source, _read_splits, _verify_checksum

_MANIFEST = Path(__file__).with_suffix(".json")
_XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _read_xlsx(raw):
    # The first Date Fruit sheet is a rectangular table of numbers and shared strings.
    with ZipFile(io.BytesIO(raw)) as workbook:
        strings = [
            "".join(node.itertext()) for node in ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        ]
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    records = []
    for row in sheet.findall("s:sheetData/s:row", _XLSX_NS):
        record = []
        for cell in row:
            value = cell.findtext("s:v", namespaces=_XLSX_NS)
            if value is None or cell.find("s:f", _XLSX_NS) is not None:
                raise ValueError("Expected a populated Date Fruit worksheet cell without a formula")
            record.append(strings[int(value)] if cell.get("t") == "s" else float(value))
        records.append(record)
    if any(len(row) != len(records[0]) for row in records[1:]):
        raise ValueError("Expected a rectangular Date Fruit worksheet")
    return pd.DataFrame(records[1:], columns=records[0])


def _read_frame(raw, source):
    if source["format"] == "arff":
        dataset = arff.loads(raw.decode("utf-8-sig"))
        attributes = dataset["attributes"]
        frame = pd.DataFrame(dataset["data"], columns=[name for name, _ in attributes])
        for name, kind in attributes:
            if isinstance(kind, list):
                missing = source.get("missing_categories", {}).get(name, [])
                categories = [
                    category for category in kind if category is not None and category not in missing
                ]
                frame[name] = pd.Categorical(frame[name], categories=categories)
        return frame
    if source["format"] == "xlsx":
        return _read_xlsx(raw)
    return pd.read_csv(
        io.BytesIO(raw),
        keep_default_na=False,
        na_values=["", "?", "NA"],
        **source.get("read_csv", {}),
    ).rename(columns=str.strip)


def _travel_mode(frame):
    """Use one observation per traveler with prior attributes of all four alternatives."""
    travelers = frame.groupby("individual", sort=True)
    demographics = ["income", "size"]
    selected = frame.loc[frame["choice"] == "yes", ["individual", "mode"]]
    if (
        not travelers["mode"].size().eq(4).all()
        or not travelers["mode"].nunique().eq(4).all()
        or not travelers[demographics].nunique().eq(1).all().all()
        or selected["individual"].duplicated().any()
        or len(selected) != len(travelers)
    ):
        raise ValueError("Expected four alternatives and one selected mode per traveler")
    offers = frame.pivot(index="individual", columns="mode", values=["wait", "vcost", "travel", "gcost"])
    offers.columns = [f"{mode}_{attribute}" for attribute, mode in offers.columns]
    return offers.join(travelers[demographics].first()).join(selected.set_index("individual"))


def build(cache: Path):
    """Yield provenance, predictors, targets and pinned official folds when available."""
    sources = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    for source in sources:
        directory = cache / source["origin"].split("/")[-1]
        raw = _read_source(
            directory / f"data.{source['format']}",
            source["data_url"],
            partial(_verify_checksum, sha256=source["data_sha256"]),
        )
        frame = _read_frame(raw, source)
        if len(frame) != source.get("source_rows", source["rows"]):
            raise ValueError(f"Unexpected raw row count for {source['name']}")
        frame = frame.drop(columns=source.get("exclude", []))
        if source.get("reshape") == "travel_mode":
            frame = _travel_mode(frame)
        target = frame.pop(source["target"])
        if "target_bins" in source:
            target = pd.cut(target, **source["target_bins"])
        counts = target.value_counts()
        if (
            len(frame) != source["rows"]
            or target.isna().any()
            or len(counts) < 3
            or counts.min() < source.get("minimum_class_count", 15)
        ):
            raise ValueError(f"Unexpected size or target values for {source['name']}")
        for name in source.get("categorical", []):
            frame[name] = frame[name].astype("category")
        if not frame.select_dtypes(exclude=["number", "category"]).empty:
            raise ValueError(f"Unexpected predictor types for {source['name']}")

        splits = None
        if "splits_url" in source:
            raw_splits = _read_source(
                directory / "splits.arff",
                source["splits_url"],
                partial(_verify_checksum, sha256=source["splits_sha256"]),
            )
            splits = _read_splits(raw_splits, len(frame))
        fields = {"format", "read_csv", "reshape", "source_rows", "rows", "categorical"}
        meta = {key: value for key, value in source.items() if key not in fields}
        yield meta, frame.reset_index(drop=True), target.to_numpy(), splits
