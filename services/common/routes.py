import sqlite3
from services.common.faults import apply_fault

import httpx
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from services.common.database import get_connection


class AuthRequest(BaseModel):
    customer_id: int


class PaymentRequest(BaseModel):
    customer_id: int
    account_id: int
    amount_cents: int = Field(gt=0)


class TransferRequest(BaseModel):
    customer_id: int
    source_account: int
    target_account: int
    amount_cents: int = Field(gt=0)


class NotificationRequest(BaseModel):
    customer_id: int
    message: str


def call_service(service, method, path, payload=None):
    url = f"http://{service}:8000{path}"

    try:
        response = httpx.request(
            method,
            url,
            json=payload,
            timeout=5.0
        )
        response.raise_for_status()
        return response.json()

    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code

        if status == 404:
            raise HTTPException(
                status_code=404,
                detail=f"{service}: resource not found"
            )

        raise HTTPException(
            status_code=503,
            detail=f"{service}: upstream error"
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail=f"{service} unavailable"
        )


def read_record(query, params):
    conn = get_connection()

    try:
        row = conn.execute(query, params).fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Resource not found"
            )

        return dict(row)

    finally:
        conn.close()


def verify_customer(customer_id):
    return call_service(
        "auth",
        "POST",
        "/auth/verify",
        {"customer_id": customer_id}
    )


def send_notification(customer_id, message):
    try:
        call_service(
            "notification",
            "POST",
            "/notifications",
            {
                "customer_id": customer_id,
                "message": message
            }
        )
        return True

    except HTTPException:
        return False


def execute_transaction(
    customer_id,
    source_account,
    amount_cents,
    transaction_type,
    target_account=None
):
    conn = get_connection()

    try:
        conn.execute("BEGIN IMMEDIATE")

        source = conn.execute(
            "SELECT * FROM accounts WHERE id = ?",
            (source_account,)
        ).fetchone()

        if source is None:
            raise HTTPException(404, "Account not found")

        if source["customer_id"] != customer_id:
            raise HTTPException(403, "Account ownership error")

        if source["balance_cents"] < amount_cents:
            raise HTTPException(400, "Insufficient balance")

        if target_account is not None:
            target = conn.execute(
                "SELECT id FROM accounts WHERE id = ?",
                (target_account,)
            ).fetchone()

            if target is None:
                raise HTTPException(404, "Target not found")

        conn.execute(
            """
            UPDATE accounts
            SET balance_cents = balance_cents - ?
            WHERE id = ?
            """,
            (amount_cents, source_account)
        )

        if target_account is not None:
            conn.execute(
                """
                UPDATE accounts
                SET balance_cents = balance_cents + ?
                WHERE id = ?
                """,
                (amount_cents, target_account)
            )

        cursor = conn.execute(
            """
            INSERT INTO transactions
            (transaction_type, source_account,
             target_account, amount_cents, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                transaction_type,
                source_account,
                target_account,
                amount_cents,
                "success"
            )
        )

        transaction_id = cursor.lastrowid
        conn.commit()

        return transaction_id

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def build_router(service_name):
    router = APIRouter(tags=[service_name], dependencies=[Depends(apply_fault)])

    if service_name == "customer":

        @router.get("/customers/{customer_id}")
        def get_customer(customer_id: int):
            return read_record(
                "SELECT * FROM customers WHERE id = ?",
                (customer_id,)
            )

    elif service_name == "account":

        @router.get("/accounts/{account_id}")
        def get_account(account_id: int):
            return read_record(
                "SELECT * FROM accounts WHERE id = ?",
                (account_id,)
            )

    elif service_name == "auth":

        @router.post("/auth/verify")
        def verify(request: AuthRequest):
            customer = call_service(
                "customer",
                "GET",
                f"/customers/{request.customer_id}"
            )

            return {
                "verified": True,
                "customer_id": customer["id"],
                "mode": "simulation"
            }

    elif service_name == "notification":

        @router.post("/notifications")
        def notify(request: NotificationRequest):
            conn = get_connection()

            try:
                cursor = conn.execute(
                    """
                    INSERT INTO notifications
                    (customer_id, message)
                    VALUES (?, ?)
                    """,
                    (request.customer_id, request.message)
                )

                conn.commit()

                return {
                    "notification_id": cursor.lastrowid,
                    "status": "sent"
                }

            finally:
                conn.close()

    elif service_name == "payment":

        @router.post("/payments")
        def payment(request: PaymentRequest):
            verify_customer(request.customer_id)

            call_service(
                "account",
                "GET",
                f"/accounts/{request.account_id}"
            )

            transaction_id = execute_transaction(
                request.customer_id,
                request.account_id,
                request.amount_cents,
                "payment"
            )

            notified = send_notification(
                request.customer_id,
                "Payment completed"
            )

            return {
                "transaction_id": transaction_id,
                "status": "success",
                "notification_sent": notified
            }

    elif service_name == "transfer":

        @router.post("/transfers")
        def transfer(request: TransferRequest):

            if request.source_account == request.target_account:
                raise HTTPException(400, "Same account")

            verify_customer(request.customer_id)

            for account_id in (
                request.source_account,
                request.target_account
            ):
                call_service(
                    "account",
                    "GET",
                    f"/accounts/{account_id}"
                )

            transaction_id = execute_transaction(
                request.customer_id,
                request.source_account,
                request.amount_cents,
                "transfer",
                request.target_account
            )

            notified = send_notification(
                request.customer_id,
                "Transfer completed"
            )

            return {
                "transaction_id": transaction_id,
                "status": "success",
                "notification_sent": notified
            }

    return router
