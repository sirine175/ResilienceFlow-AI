import time
import httpx

BASE = "http://127.0.0.1"
FAULT_URL = f"{BASE}:8003/simulation/fault"

PAYMENT = {
    "customer_id": 1,
    "account_id": 101,
    "amount_cents": 1
}

TRANSFER = {
    "customer_id": 1,
    "source_account": 101,
    "target_account": 102,
    "amount_cents": 1
}


with httpx.Client(timeout=20) as client:

    def check(name, method, port, path, expected, payload=None):
        start = time.perf_counter()

        response = client.request(
            method,
            f"{BASE}:{port}{path}",
            json=payload
        )

        duration = (time.perf_counter() - start) * 1000

        print(
            f"{name:15} | HTTP {response.status_code} "
            f"| {duration:.2f} ms"
        )

        assert response.status_code == expected, (
            f"{name}: expected {expected}, "
            f"received {response.status_code}"
        )

        return response.json()

    def check_services(expected):
        check("Account", "GET", 8003,
              "/accounts/101", expected)

        check("Payment", "POST", 8004,
              "/payments", expected, PAYMENT)

        check("Transfer", "POST", 8005,
              "/transfers", expected, TRANSFER)

        check("Customer", "GET", 8002,
              "/customers/1", 200)

        check("Auth", "POST", 8001,
              "/auth/verify", 200, {"customer_id": 1})

    client.delete(FAULT_URL).raise_for_status()

    print("\n=== PHASE 1: BASELINE ===")
    check_services(200)

    try:
        print("\n=== PHASE 2: FAULT INJECTION ===")

        response = client.post(
            FAULT_URL,
            json={
                "mode": "dependency_failure",
                "intensity": 1.0,
                "duration_seconds": 90
            }
        )

        response.raise_for_status()
        print(response.json())

        for i in range(4):
            print(f"\n--- Incident round {i + 1} ---")
            check_services(503)

            if i < 3:
                time.sleep(10)

        time.sleep(12)

    finally:
        print("\n=== RESET FAULT ===")
        response = client.delete(FAULT_URL)
        response.raise_for_status()
        print(response.json())

    print("\n=== PHASE 3: RECOVERY ===")
    check_services(200)

print("\nS06 VALIDATED SUCCESSFULLY")
