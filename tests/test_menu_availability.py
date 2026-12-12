from datetime import datetime

from quickserve.services.menu.availability import (
    assign_canonical_ids,
    canonicalize_item_key,
    is_item_available,
    is_promotion_active,
)

MONDAY_1PM = datetime(2026, 12, 14, 13, 0)  # 2026-12-14 is a Monday


def test_canonicalize_item_key():
    assert canonicalize_item_key("Zinger & Fries!") == "zinger_fries"
    assert canonicalize_item_key("  Hot   &  Crispy Chicken ") == "hot_crispy_chicken"
    assert canonicalize_item_key("") == ""
    assert canonicalize_item_key(None) == ""


def test_assign_canonical_ids_fills_missing_and_keeps_existing():
    items = [
        {"name": "Zinger Burger"},
        {"name": "Fries", "canonical_id": "custom_fries"},
        {"name": "   "},
        {"price": 10},
    ]
    assign_canonical_ids(items)
    assert items[0]["canonical_id"] == "zinger_burger"
    assert items[1]["canonical_id"] == "custom_fries"
    assert "canonical_id" not in items[2]
    assert "canonical_id" not in items[3]


def test_unavailable_flag():
    assert is_item_available({"name": "x"}, MONDAY_1PM)  # default available
    assert not is_item_available({"available": False}, MONDAY_1PM)


def test_temporary_item_window():
    base = {"is_temporary": True}
    assert not is_item_available({**base, "valid_from": datetime(2026, 12, 20)}, MONDAY_1PM)
    assert not is_item_available({**base, "valid_until": datetime(2026, 12, 1)}, MONDAY_1PM)
    assert is_item_available(
        {**base, "valid_from": datetime(2026, 12, 1), "valid_until": datetime(2026, 12, 31)},
        MONDAY_1PM,
    )
    # window fields are ignored for non-temporary items
    assert is_item_available({"valid_until": datetime(2026, 12, 1)}, MONDAY_1PM)


def _schedule(days, start="12:00", end="14:00", available=True):
    return {
        "enabled": True,
        "time_slots": [
            {"day_of_week": days, "start_time": start, "end_time": end, "available": available}
        ],
    }


def test_schedule_availability():
    on = {"availability_schedule": _schedule(["Monday"])}
    assert is_item_available(on, MONDAY_1PM)
    assert not is_item_available({"availability_schedule": _schedule(["Tuesday"])}, MONDAY_1PM)
    assert not is_item_available(
        {"availability_schedule": _schedule(["monday"], "14:30", "16:00")}, MONDAY_1PM
    )
    assert not is_item_available(
        {"availability_schedule": _schedule(["Monday"], available=False)}, MONDAY_1PM
    )
    # disabled / null schedule is ignored
    assert is_item_available({"availability_schedule": {"enabled": False}}, MONDAY_1PM)
    assert is_item_available({"availability_schedule": None}, MONDAY_1PM)


def test_promotion_schedule_rules():
    assert is_promotion_active({}, MONDAY_1PM)
    assert is_promotion_active({"schedule": {"enabled": False}}, MONDAY_1PM)

    promo = {"schedule": {"enabled": True, "active_days": ["Monday"]}}
    assert is_promotion_active(promo, MONDAY_1PM)
    promo = {"schedule": {"enabled": True, "active_days": ["Friday"]}}
    assert not is_promotion_active(promo, MONDAY_1PM)

    hours = {"schedule": {"enabled": True, "active_hours": {"start": "09:00", "end": "11:00"}}}
    assert not is_promotion_active(hours, MONDAY_1PM)
    hours = {"schedule": {"enabled": True, "active_hours": {"start": "12:00", "end": "14:00"}}}
    assert is_promotion_active(hours, MONDAY_1PM)
