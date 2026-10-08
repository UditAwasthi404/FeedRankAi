from fastapi.testclient import TestClient


def test_health_check_endpoint(client: TestClient) -> None:
    """
    Verifies base API operational checks return standard properties.
    """
    response = client.get("/health")
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["status"] == "healthy"
    assert "version" in json_data
    assert "uptime" in json_data


def test_feed_generation_endpoint(client: TestClient) -> None:
    """
    Verifies feed pipelines generation endpoints parse payloads and return mock items.
    """
    payload = {
        "user_id": "user_001",
        "num_results": 10,
        "retriever_type": "random",
        "ranker_type": "random_forest"
    }
    response = client.post("/feed", json=payload)
    assert response.status_code == 200
    json_data = response.json()
    assert json_data["user_id"] == "user_001"
    assert len(json_data["items"]) <= 10
    assert json_data["retriever_used"] == "random"
    assert json_data["ranker_used"] == "random_forest"
    assert "latency_ms" in json_data
