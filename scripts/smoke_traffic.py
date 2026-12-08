import time
import httpx

BASE = "http://127.0.0.1"


with httpx.Client(timeout=20) as client:

    for i in range(5):

        requests = [
            ("GET", f"{BASE}:8002/customers/1", None),
            ("GET", f"{BASE}:8003/accounts/101", None),
            ("POST", f"{BASE}:8001/auth/verify",
             {"customer_id": 1}),
            ("POST", f"{BASE}:8004/payments",
             {
                 "customer_id": 1,
                 "account_id": 101,
                 "amount_cents": 1
             }),
            ("POST", f"{BASE}:8005/transfers",
             {
                 "customer_id": 1,
                 "source_account": 101,
                 "target_account": 102,
                 "amount_cents": 1
             })
        ]

        for method, url, payload in requests:

            response = client.request(
                method, url, json=payload
            )

            print(
                f"Round {i + 1} | "
                f"{method} {url} | "
                f"HTTP {response.status_code}"
            )

            response.raise_for_status()

        time.sleep(10)

print("Monitoring smoke test completed")
