"""Black-box parity check. Run against the legacy and the new backend and
compare the output:

    python scripts/smoke_test.py http://localhost:8000   # legacy
    python scripts/smoke_test.py http://localhost:8001   # v2

Only the standard library is used so it runs anywhere. Checks are added as
each phase lands (menu, chat, session, websocket handshake).
"""

import json
import sys
import urllib.error
import urllib.request


def get_json(url: str):
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception as exc:  # connection refused, timeout, ...
        return None, str(exc)


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip())
    return ok


def main(base: str) -> int:
    base = base.rstrip("/")
    results = []

    status, body = get_json(f"{base}/")
    results.append(check("GET /", status == 200 and isinstance(body, dict) and body.get("status") == "running"))

    status, body = get_json(f"{base}/api/health")
    results.append(check("GET /api/health", status == 200 and isinstance(body, dict) and "services" in body))

    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} checks passed against {base}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"))
