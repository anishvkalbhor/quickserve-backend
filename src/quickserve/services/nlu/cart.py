"""Cart operations on the same cart format the LLM engine returns.

Cart line: {item_name, quantity, unit_price, modifiers, subtotal}. Prices always
come from the menu, never from what was said.
"""

import copy
from typing import Any, Dict, List, Optional

Cart = List[Dict[str, Any]]


def clone(cart: Optional[Cart]) -> Cart:
    return copy.deepcopy(list(cart or []))


def find(cart: Cart, name: str) -> Optional[Dict[str, Any]]:
    return next((line for line in cart if line.get("item_name") == name), None)


def _refresh(line: Dict[str, Any]) -> None:
    line["subtotal"] = round(float(line["unit_price"]) * int(line["quantity"]), 2)


def add(cart: Cart, name: str, price: float, quantity: int = 1, modifiers=()) -> Dict[str, Any]:
    line = find(cart, name)
    if line is None:
        line = {"item_name": name, "quantity": 0, "unit_price": float(price), "modifiers": [], "subtotal": 0.0}
        cart.append(line)
    line["quantity"] = int(line["quantity"]) + max(1, int(quantity))
    line["unit_price"] = float(price)
    for mod in modifiers:
        if mod not in line["modifiers"]:
            line["modifiers"].append(mod)
    _refresh(line)
    return line


def remove(cart: Cart, name: str, quantity: Optional[int] = None) -> int:
    """Remove *quantity* (all when None or >= what is there). Returns how many were removed."""
    line = find(cart, name)
    if line is None:
        return 0
    have = int(line["quantity"])
    if quantity is None or quantity >= have:
        cart.remove(line)
        return have
    line["quantity"] = have - quantity
    _refresh(line)
    return quantity


def set_quantity(cart: Cart, name: str, quantity: int) -> bool:
    line = find(cart, name)
    if line is None:
        return False
    if quantity <= 0:
        cart.remove(line)
        return True
    line["quantity"] = int(quantity)
    _refresh(line)
    return True


def replace(cart: Cart, old: str, new: str, new_price: float) -> bool:
    """Swap *old* for *new*, keeping quantity and modifiers."""
    line = find(cart, old)
    if line is None:
        return False
    cart.remove(line)
    add(cart, new, new_price, int(line["quantity"]), line.get("modifiers") or [])
    return True


def total(cart: Cart) -> float:
    return round(sum(float(line.get("subtotal", 0)) for line in cart), 2)


def count(cart: Cart) -> int:
    return sum(int(line.get("quantity", 0)) for line in cart)


def from_order_items(items: List[Dict[str, Any]]) -> Cart:
    """Session ``current_order.items`` -> cart lines."""
    cart: Cart = []
    for item in items or []:
        name = str(item.get("name") or item.get("item_name") or "").strip()
        if not name:
            continue
        qty = max(1, int(item.get("quantity", 1)))
        price = float(item.get("price", item.get("unit_price", 0)) or 0)
        cart.append({
            "item_name": name, "quantity": qty, "unit_price": price,
            "modifiers": list(item.get("modifiers") or []),
            "subtotal": round(price * qty, 2),
        })
    return cart
