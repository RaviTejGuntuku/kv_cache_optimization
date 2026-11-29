from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


COMPUTE_FEATURES = (
    "logical_prompt_blocks",
    "recomputed_blocks",
    "B_req",
    "total_batch_tokens",
    "active_decode_requests",
    "recomputed_blocks*B_req",
    "total_batch_tokens*B_req",
)


@dataclass(frozen=True)
class FitResult:
    intercept: float
    coefficients: dict[str, float]
    predictions: np.ndarray


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"profile input is empty: {path}")
    return rows


def feature_value(row: dict[str, str], name: str) -> float:
    if "*" in name:
        return math.prod(feature_value(row, part) for part in name.split("*"))
    value = row.get(name)
    if value in (None, ""):
        raise ValueError(f"missing required column {name!r}")
    return float(value)


def design_matrix(
    rows: Iterable[dict[str, str]], features: tuple[str, ...]
) -> np.ndarray:
    return np.asarray(
        [[feature_value(row, feature) for feature in features] for row in rows],
        dtype=np.float64,
    )


def robust_ridge_fit(
    rows: list[dict[str, str]],
    features: tuple[str, ...],
    *,
    target: str = "duration_ms",
    ridge: float = 1e-6,
    huber_delta: float = 1.5,
    iterations: int = 20,
) -> FitResult:
    if len(rows) <= len(features):
        raise ValueError(
            f"need more rows than features: rows={len(rows)} features={len(features)}"
        )
    x_raw = design_matrix(rows, features)
    y = np.asarray([float(row[target]) for row in rows], dtype=np.float64)
    means = x_raw.mean(axis=0)
    scales = x_raw.std(axis=0)
    scales[scales == 0] = 1.0
    x_scaled = (x_raw - means) / scales
    x = np.column_stack([np.ones(len(rows)), x_scaled])
    penalty = np.eye(x.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    weights = np.ones(len(rows), dtype=np.float64)
    beta = np.zeros(x.shape[1], dtype=np.float64)

    for _ in range(iterations):
        weighted_x = x * np.sqrt(weights)[:, None]
        weighted_y = y * np.sqrt(weights)
        beta = np.linalg.solve(
            weighted_x.T @ weighted_x + penalty,
            weighted_x.T @ weighted_y,
        )
        residual = y - x @ beta
        scale = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        if scale <= 1e-12:
            break
        normalized = np.abs(residual) / (huber_delta * scale)
        weights = np.ones(len(rows), dtype=np.float64)
        outliers = normalized > 1.0
        weights[outliers] = 1.0 / normalized[outliers]

    raw_coefficients = beta[1:] / scales
    intercept = beta[0] - float(np.dot(raw_coefficients, means))
    predictions = intercept + x_raw @ raw_coefficients
    return FitResult(
        intercept=float(intercept),
        coefficients={
            name: float(value) for name, value in zip(features, raw_coefficients)
        },
        predictions=predictions,
    )


def split_by_run(
    rows: list[dict[str, str]], validation_fraction: float
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    run_ids = sorted({row.get("run_id", "") for row in rows})
    if len(run_ids) < 2:
        return rows, rows
    validation_count = max(1, round(len(run_ids) * validation_fraction))
    validation_ids = set(run_ids[-validation_count:])
    train = [row for row in rows if row.get("run_id", "") not in validation_ids]
    validation = [row for row in rows if row.get("run_id", "") in validation_ids]
    return train, validation


def predict(result: FitResult, rows: list[dict[str, str]]) -> np.ndarray:
    features = tuple(result.coefficients)
    return result.intercept + design_matrix(rows, features) @ np.asarray(
        list(result.coefficients.values())
    )


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residual = actual - predicted
    return {
        "mae_ms": float(np.mean(np.abs(residual))),
        "p95_abs_error_ms": float(np.quantile(np.abs(residual), 0.95)),
        "p95_underprediction_ms": float(np.quantile(np.maximum(residual, 0), 0.95)),
    }


def fit_profile(rows: list[dict[str, str]], validation_fraction: float = 0.2) -> dict:
    compute_rows = [row for row in rows if row.get("kind") == "compute"]
    transfer_rows = [row for row in rows if row.get("kind") == "transfer"]
    if not compute_rows or not transfer_rows:
        raise ValueError("input must contain both compute and transfer rows")

    compute_train, compute_validation = split_by_run(compute_rows, validation_fraction)
    transfer_train, transfer_validation = split_by_run(
        transfer_rows, validation_fraction
    )

    compute_eval = robust_ridge_fit(compute_train, COMPUTE_FEATURES)
    transfer_eval = robust_ridge_fit(transfer_train, ("bytes",))
    compute_metrics = error_metrics(
        np.asarray([float(row["duration_ms"]) for row in compute_validation]),
        predict(compute_eval, compute_validation),
    )
    transfer_metrics = error_metrics(
        np.asarray([float(row["duration_ms"]) for row in transfer_validation]),
        predict(transfer_eval, transfer_validation),
    )

    compute_final = robust_ridge_fit(compute_rows, COMPUTE_FEATURES)
    transfer_final = robust_ridge_fit(transfer_rows, ("bytes",))
    byte_slope = transfer_final.coefficients["bytes"]
    if byte_slope <= 0:
        raise ValueError(
            f"fitted transfer byte slope must be positive, got {byte_slope}"
        )

    margin_ms = (
        compute_metrics["p95_underprediction_ms"]
        + transfer_metrics["p95_underprediction_ms"]
    )
    return {
        "schema_version": "jit_prefetch_profile.v1",
        "compute": {
            "intercept_ms": compute_final.intercept,
            "coefficients": compute_final.coefficients,
        },
        "transfer": {
            "submission_ms": 0.0,
            "fixed_ms": max(0.0, transfer_final.intercept),
            "bandwidth_bytes_per_ms": 1.0 / byte_slope,
        },
        "cold_start_margin_ms": margin_ms,
        "validation": {
            "split": "whole_run_id",
            "fraction": validation_fraction,
            "compute": compute_metrics,
            "transfer": transfer_metrics,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit an offline duration profile for the JIT KV prefetcher."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be in (0, 1)")
    profile = fit_profile(read_rows(args.input), args.validation_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
