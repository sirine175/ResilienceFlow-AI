from fastapi.testclient import TestClient
from services.common.app import app, SERVICE_NAME

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["project"] == "ResilienceFlow AI"
    assert response.json()["service"] == SERVICE_NAME
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert "timestamp" in response.json()


def test_info():
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["environment"] == "simulation"


def test_unknown_endpoint():
    response = client.get("/unknown")
    assert response.status_code == 404
