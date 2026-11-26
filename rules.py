from __future__ import annotations

from datetime import datetime
from math import asin, cos, radians, sin, sqrt
from typing import Any


RULE_NAMES = (
    "high_amount",
    "unusual_hour",
    "distant_location",
    "rapid_repeat",
)


def _number(value: Any, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field}: {value!r}") from exc


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371 * 2 * asin(sqrt(min(1.0, a)))


def evaluate_transaction(
    row: dict[str, Any],
    recent_by_card: dict[str, list[int]],
) -> tuple[list[str], int]:
    """Return heuristic rule hits and the transaction's ground-truth label."""
    amount = _number(row.get("amt"), "amt")
    latitude = _number(row.get("lat"), "lat")
    longitude = _number(row.get("long"), "long")
    merchant_latitude = _number(row.get("merch_lat"), "merch_lat")
    merchant_longitude = _number(row.get("merch_long"), "merch_long")

    try:
        occurred_at = datetime.fromisoformat(str(row["trans_date_trans_time"]))
        timestamp = int(occurred_at.timestamp())
        ground_truth = int(row["is_fraud"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Transaction has an invalid timestamp or is_fraud label") from exc
    if ground_truth not in (0, 1):
        raise ValueError(f"is_fraud must be 0 or 1, got {ground_truth}")

    hits: list[str] = []
    if amount >= 1000:
        hits.append("high_amount")
    if occurred_at.hour < 5 or occurred_at.hour >= 23:
        hits.append("unusual_hour")
    if (
        _distance_km(latitude, longitude, merchant_latitude, merchant_longitude)
        >= 150
    ):
        hits.append("distant_location")

    card = str(row.get("cc_num", ""))
    recent = recent_by_card.setdefault(card, [])
    recent[:] = [previous for previous in recent if timestamp - previous <= 600]
    if recent:
        hits.append("rapid_repeat")
    recent.append(timestamp)
    return hits, ground_truth
