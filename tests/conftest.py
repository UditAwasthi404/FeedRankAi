import pytest
from fastapi.testclient import TestClient
from feedrankai.app.api.main import create_app


@pytest.fixture
def client() -> TestClient:
    """
    TestClient fixture serving app routers endpoints.
    """
    app = create_app()
    return TestClient(app)
