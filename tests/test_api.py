import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

# Import app to test
from api.main import app
import api.main as main_module

@pytest.fixture
def mock_registry():
    # Mock registry
    mock_reg = MagicMock()
    mock_reg.list_adapters.return_value = {
        "base_model": "mock-model",
        "active_adapter": None,
        "registered_adapters": {"test-adapter": "/path/to/test"},
        "loaded_in_memory": []
    }
    mock_reg.active_adapter = None
    
    # Mock model and tokenizer
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    
    # Dummy token outputs
    mock_inputs = {"input_ids": MagicMock()}
    mock_inputs["input_ids"].shape = [1, 5]
    mock_tokenizer.return_value = mock_inputs
    mock_model.generate.return_value = [[0, 1, 2, 3, 4, 5, 6, 7]]
    mock_tokenizer.decode.return_value = "Mocked Response text"
    
    mock_reg.get_model_and_tokenizer.return_value = (mock_model, mock_tokenizer)
    
    # Store old registry reference and swap
    old_registry = main_module.registry
    main_module.registry = mock_reg
    yield mock_reg
    main_module.registry = old_registry

def test_index_route():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "LLM-Surgery serving layer" in response.text

def test_metrics_route():
    client = TestClient(app)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")

def test_list_adapters(mock_registry):
    client = TestClient(app)
    response = client.get("/adapters")
    assert response.status_code == 200
    data = response.json()
    assert data["base_model"] == "mock-model"
    assert "test-adapter" in data["registered_adapters"]

def test_generate_text(mock_registry):
    client = TestClient(app)
    payload = {
        "prompt": "Hello world",
        "max_new_tokens": 10
    }
    response = client.post("/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["response"] == "Mocked Response text"
    assert data["adapter_used"] is None
    assert "generation_time_sec" in data
