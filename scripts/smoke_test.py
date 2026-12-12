"""Black-box smoke test. Run against the legacy and the new backend and
compare the output:

    python scripts/smoke_test.py http://localhost:8000          # legacy
    python scripts/smoke_test.py http://localhost:8001          # v2
    python scripts/smoke_test.py http://localhost:8001 --chat   # also one LLM turn

``--chat`` sends a real message through the LLM (uses OpenRouter quota), so it
is opt-in. Only the standard library is used, so it runs anywhere.
"""

import json
import sys
import urllib.error
import urllib.parse
import urllib.request


def request(method: str, url: str, form: dict | None = None):
    data = urllib.parse.urlencode(form).encode() if form is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        except Exception:
            return exc.code, None
    except Exception as exc:  # connection refused, timeout, ...
        return None, str(exc)


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip())
    return ok


def main(base: str, with_chat: bool) -> int:
    base = base.rstrip("/")
    results = []

    status, body = request("GET", f"{base}/")
    results.append(check("GET /", status == 200 and body.get("status") == "running"))

    status, body = request("GET", f"{base}/api/health")
    results.append(check("GET /api/health", status == 200 and "services" in (body or {})))
    if isinstance(body, dict):
        print("       services:", json.dumps(body.get("services")))

    status, body = request("GET", f"{base}/api/menu")
    menu_ok = (
        status == 200
        and isinstance(body, dict)
        and body.get("success") is True
        and isinstance(body.get("menu"), dict)
        and len(body["menu"]) > 0
        and isinstance(body.get("offers"), list)
        and isinstance(body.get("version"), int)
    )
    results.append(check("GET /api/menu", menu_ok))
    if menu_ok:
        count = sum(len(items) for items in body["menu"].values())
        print(f"       {count} items in {len(body['menu'])} categories, {len(body['offers'])} offers")

    status, _ = request("GET", f"{base}/api/session/does-not-exist")
    results.append(check("GET /api/session/<unknown> -> 404", status == 404))

    status, _ = request("DELETE", f"{base}/api/session/does-not-exist")
    results.append(check("DELETE /api/session/<unknown> -> 404", status == 404))

    if with_chat:
        status, body = request("POST", f"{base}/api/chat", {"message": "Hello, I want one zinger burger"})
        chat_ok = (
            status == 200
            and isinstance(body, dict)
            and body.get("success") is True
            and bool(body.get("session_id"))
            and isinstance(body.get("ai_response"), str)
            and isinstance(body.get("order_items"), list)
        )
        results.append(check("POST /api/chat", chat_ok))
        if chat_ok:
            print(f"       reply: {body['ai_response'][:100]!r}")
            print(f"       cart:  {[i.get('name') for i in body['order_items']]} total={body['order_total']}")
            request("DELETE", f"{base}/api/session/{body['session_id']}")

    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} checks passed against {base}")
    return 1 if failed else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(args[0] if args else "http://localhost:8001", "--chat" in sys.argv))
