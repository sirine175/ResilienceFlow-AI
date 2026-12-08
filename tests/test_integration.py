import os

import httpx
import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION_TESTS") != "1",
    reason="Docker integration tests are opt-in"
)

BASE = "http://127.0.0.1"


def get_account(account_id):
    response = httpx.get(
        f"{BASE}:8003/accounts/{account_id}",
        timeout=15
    )
    response.raise_for_status()
    return response.json()


@pytest.mark.parametrize(
    "port,service",
    [
        (8001, "auth"),
        (8002, "customer"),
        (8003, "account"),
        (8004, "payment"),
        (8005, "transfer"),
        (8006, "notification"),
    ]
)
def test_service_health(port, service):
    response = httpx.get(
        f"{BASE}:{port}/health",
        timeout=10
    )

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["service"] == service


def test_auth_customer():
    response = httpx.post(
        f"{BASE}:8001/auth/verify",
        json={"customer_id": 1},
        timeout=15
    )

    assert response.status_code == 200
    assert response.json()["verified"] is True


def test_customer_not_found():
    response = httpx.get(
        f"{BASE}:8002/customers/999999",
        timeout=10
    )

    assert response.status_code == 404


def test_payment():
    before = get_account(101)["balance_cents"]

    response = httpx.post(
        f"{BASE}:8004/payments",
        json={
            "customer_id": 1,
            "account_id": 101,
            "amount_cents": 100
        },
        timeout=20
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert response.json()["notification_sent"] is True

    after = get_account(101)["balance_cents"]

    assert after == before - 100


def test_transfer():
    source_before = get_account(101)["balance_cents"]
    target_before = get_account(102)["balance_cents"]

    response = httpx.post(
        f"{BASE}:8005/transfers",
        json={
            "customer_id": 1,
            "source_account": 101,
            "target_account": 102,
            "amount_cents": 200
        },
        timeout=20
    )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert response.json()["notification_sent"] is True

    assert get_account(101)["balance_cents"] == source_before - 200
    assert get_account(102)["balance_cents"] == target_before + 200


def test_invalid_transfer():
    before = get_account(101)["balance_cents"]

    response = httpx.post(
        f"{BASE}:8005/transfers",
        json={
            "customer_id": 1,
            "source_account": 101,
            "target_account": 101,
            "amount_cents": 100
        },
        timeout=15
    )

    assert response.status_code == 400
    assert get_account(101)["balance_cents"] == before


def test_insufficient_balance():
    before = get_account(101)["balance_cents"]

    response = httpx.post(
        f"{BASE}:8004/payments",
        json={
            "customer_id": 1,
            "account_id": 101,
            "amount_cents": before + 1
        },
        timeout=15
    )

    assert response.status_code == 400
    assert get_account(101)["balance_cents"] == before
