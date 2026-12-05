"""Tests for JWT Authentication endpoints."""

from fastapi.testclient import TestClient


def test_register_login_and_me(test_client: TestClient):
    reg = test_client.post(
        "/api/v1/auth/register",
        json={
            "username": "alice",
            "email": "alice@finance.io",
            "password": "Password123!",
            "full_name": "Alice Auditor",
        },
    )
    assert reg.status_code == 201
    body = reg.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["username"] == "alice"

    # Duplicate registration rejected
    dup = test_client.post(
        "/api/v1/auth/register",
        json={
            "username": "alice",
            "email": "alice@finance.io",
            "password": "Password123!",
        },
    )
    assert dup.status_code == 409

    # Login via JSON
    login = test_client.post(
        "/api/v1/auth/login",
        json={"username": "alice", "password": "Password123!"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]

    # Protected /me endpoint
    me = test_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@finance.io"


def test_protected_routes_require_valid_jwt(test_client: TestClient):
    unauth = test_client.get("/api/v1/invoices")
    assert unauth.status_code == 401

    bad = test_client.get("/api/v1/invoices", headers={"Authorization": "Bearer invalid.jwt.token"})
    assert bad.status_code == 401
