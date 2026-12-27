"""Transformed-to-original clinical feature mapping with grouped attribution conservation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from data_processing.feature_engineering import ENGINEERED_FEATURE_DOCS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENG_BY_NAME = {doc.feature_name: doc for doc in ENGINEERED_FEATURE_DOCS}


def load_feature_units_and_descriptions(dict_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load documented units and clinical descriptions from datasets/metadata/feature_dictionary.csv."""
    path = dict_path or (PROJECT_ROOT / "datasets" / "metadata" / "feature_dictionary.csv")
    mapping: dict[str, dict[str, str]] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                fname = (row.get("feature_name") or "").strip()
                if fname and fname not in mapping:
                    mapping[fname] = {
                        "unit": (row.get("unit") or "").strip() or "documented_in_dataset",
                        "description": (row.get("clinical_meaning") or "").strip(),
                    }
    for doc in ENGINEERED_FEATURE_DOCS:
        mapping[doc.feature_name] = {
            "unit": doc.unit,
            "description": doc.clinical_rationale,
        }
    return mapping


def parse_transformed_feature_name(
    transformed_name: str,
    raw_input_columns: list[str],
    categorical_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Map a ColumnTransformer output name back to its original input or engineered variable."""
    cats = sorted(categorical_columns or raw_input_columns, key=len, reverse=True)

    if transformed_name.startswith("num__missingindicator_"):
        orig = transformed_name[len("num__missingindicator_") :]
        return {
            "transformed_feature": transformed_name,
            "original_feature": orig,
            "component_type": "missing_indicator",
            "category_value": None,
            "is_engineered": orig in _ENG_BY_NAME,
        }

    if transformed_name.startswith("num__"):
        orig = transformed_name[len("num__") :]
        return {
            "transformed_feature": transformed_name,
            "original_feature": orig,
            "component_type": "engineered_numeric" if orig in _ENG_BY_NAME else "scaled_numeric",
            "category_value": None,
            "is_engineered": orig in _ENG_BY_NAME,
        }

    if transformed_name.startswith("cat__"):
        rest = transformed_name[len("cat__") :]
        for col in cats:
            prefix = f"{col}_"
            if rest.startswith(prefix):
                return {
                    "transformed_feature": transformed_name,
                    "original_feature": col,
                    "component_type": "one_hot_category",
                    "category_value": rest[len(prefix) :],
                    "is_engineered": False,
                }
        # Fallback if exact categorical prefix isn't in metadata
        parts = rest.rsplit("_", 1)
        return {
            "transformed_feature": transformed_name,
            "original_feature": parts[0],
            "component_type": "one_hot_category",
            "category_value": parts[1] if len(parts) > 1 else None,
            "is_engineered": False,
        }

    return {
        "transformed_feature": transformed_name,
        "original_feature": transformed_name,
        "component_type": "unmapped",
        "category_value": None,
        "is_engineered": False,
    }


def build_feature_mapping_table(
    transformed_names: list[str],
    raw_input_columns: list[str],
    categorical_columns: list[str] | None = None,
    dict_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Build complete ordered mapping metadata table linking transformed indices to original features."""
    units_db = load_feature_units_and_descriptions(dict_path)
    rows: list[dict[str, Any]] = []
    for idx, tname in enumerate(transformed_names):
        parsed = parse_transformed_feature_name(tname, raw_input_columns, categorical_columns)
        orig = parsed["original_feature"]
        meta = units_db.get(orig, {})
        rows.append(
            {
                "index": idx,
                **parsed,
                "unit": meta.get("unit", "unspecified"),
                "description": meta.get("description", ""),
            }
        )
    return rows


def group_attributions_to_original(
    attributions: list[float] | Any,
    mapping_table: list[dict[str, Any]],
    raw_record: dict[str, Any] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Sum signed transformed attributions by original feature, verifying exact additive conservation."""
    vals = [float(v) for v in attributions]
    grouped: dict[str, dict[str, Any]] = {}

    for entry, contrib in zip(mapping_table, vals):
        orig = entry["original_feature"]
        if orig not in grouped:
            raw_val = None
            if raw_record is not None and orig in raw_record:
                v = raw_record[orig]
                raw_val = None if v != v else v  # handles NaN safely
            grouped[orig] = {
                "feature": orig,
                "contribution": 0.0,
                "abs_contribution": 0.0,
                "direction": "neutral",
                "raw_value": raw_val,
                "unit": entry.get("unit", "unspecified"),
                "description": entry.get("description", ""),
                "is_engineered": bool(entry.get("is_engineered", False)),
                "transformed_components": [],
            }
        grouped[orig]["contribution"] += contrib
        grouped[orig]["transformed_components"].append(
            {
                "name": entry["transformed_feature"],
                "component_type": entry["component_type"],
                "contribution": round(contrib, 6),
            }
        )

    items = []
    for g in grouped.values():
        c = float(g["contribution"])
        g["contribution"] = round(c, 6)
        g["abs_contribution"] = round(abs(c), 6)
        g["direction"] = "toward_positive_class" if c > 1e-9 else ("away_from_positive_class" if c < -1e-9 else "neutral")
        items.append(g)

    items.sort(key=lambda r: r["abs_contribution"], reverse=True)
    total_transformed = sum(vals)
    total_grouped = sum(float(g["contribution"]) for g in grouped.values())
    additivity_diff = abs(total_transformed - total_grouped)

    return {
        "ranked_features": items[:top_k] if top_k is not None else items,
        "total_grouped_features": len(items),
        "total_transformed_sum": round(total_transformed, 6),
        "total_grouped_sum": round(total_grouped, 6),
        "grouping_conservation_diff": round(additivity_diff, 9),
    }
