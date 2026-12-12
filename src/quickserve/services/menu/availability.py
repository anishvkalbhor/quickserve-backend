"""Pure menu rules: availability windows, promotion schedules, canonical ids.

No I/O here, so every rule is unit-testable with plain dicts.
"""

import re
from datetime import datetime, time as dt_time
from typing import Any, Dict, List


def canonicalize_item_key(raw: str) -> str:
    """Normalise item text to a stable lookup key ('Zinger & Fries' -> 'zinger_fries')."""
    normalized = (raw or "").strip().lower().replace("&", " ")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def assign_canonical_ids(items: List[Dict[str, Any]]) -> None:
    """Ensure every named item has a ``canonical_id`` (mutates in place).

    The LLM prompt exposes ``canonical_id`` as the item ``id``, so this is
    behaviour-critical, not cosmetic.
    """
    for item in items:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        canonical_id = str(item.get("canonical_id") or "").strip()
        if not canonical_id:
            canonical_id = canonicalize_item_key(name)
            if canonical_id:
                item["canonical_id"] = canonical_id


def check_schedule_availability(
    schedule: Dict[str, Any], current_day: str, current_time: dt_time
) -> bool:
    """True if a time-slot schedule makes the item available right now."""
    for slot in schedule.get("time_slots", []):
        if current_day not in [d.lower() for d in slot.get("day_of_week", [])]:
            continue

        start_time = dt_time.fromisoformat(slot.get("start_time", "00:00"))
        end_time = dt_time.fromisoformat(slot.get("end_time", "23:59"))

        if start_time <= current_time <= end_time:
            return slot.get("available", True)

    return False


def is_item_available(item: Dict[str, Any], now: datetime) -> bool:
    """Apply the three availability rules: flag, temporary window, schedule."""
    if not item.get("available", True):
        return False

    if item.get("is_temporary", False):
        valid_from = item.get("valid_from")
        valid_until = item.get("valid_until")
        if valid_from and now < valid_from:
            return False
        if valid_until and now > valid_until:
            return False

    schedule = item.get("availability_schedule") or {}
    if schedule.get("enabled", False):
        if not check_schedule_availability(
            schedule, now.strftime("%A").lower(), now.time()
        ):
            return False

    return True


def is_promotion_active(promo: Dict[str, Any], now: datetime) -> bool:
    """Day-of-week and hour-of-day rules for a promotion that matched the
    coarse database query."""
    schedule = promo.get("schedule") or {}
    if not schedule.get("enabled", False):
        return True

    active_days = schedule.get("active_days", [])
    if active_days and now.strftime("%A").lower() not in [d.lower() for d in active_days]:
        return False

    hours = schedule.get("active_hours", {})
    if hours:
        start = dt_time.fromisoformat(hours.get("start", "00:00"))
        end = dt_time.fromisoformat(hours.get("end", "23:59"))
        if not (start <= now.time() <= end):
            return False

    return True
