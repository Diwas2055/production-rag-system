"""
Integration tests for API endpoints
"""

import pytest
from httpx import AsyncClient
from unittest.mock import patch, AsyncMock

from rag_system.api.server import app
from rag_system.models.base import ModelResponse


@pytest.mark.asyncio
async def test_root_endpoint():
    """Test root endpoint"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "Production RAG API"
        assert data["version"] == "1.0.0"


@pytest.mark.asyncio
async def test_health_endpoint():
    """Test health check endpoint"""
    with patch("rag_system.api.server.rag_system") as mock_rag:
        mock_rag.health_check.return_value = {
            "status": "healthy",
            "primary_provider": {"provider": "openai", "available": True},
            "fallback_providers": [],
        }

        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.get("/health")

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_query_endpoint():
    """Test query endpoint"""
    with patch("rag_system.api.server.rag_system") as mock_rag:
        mock_rag.query.return_value = {
            "answer": "Test answer",
            "model": "gpt-3.5-turbo",
            "usage": {"tokens": 100},
        }

        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                "/query", json={"question": "What is AI?", "return_sources": True}
            )

            assert response.status_code == 200
            data = response.json()
            assert data["answer"] == "Test answer"
            assert data["model"] == "gpt-3.5-turbo"


@pytest.mark.asyncio
async def test_query_validation():
    """Test query input validation"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        # Empty question
        response = await client.post("/query", json={"question": ""})
        assert response.status_code == 422  # Validation error

        # Too long question
        response = await client.post("/query", json={"question": "x" * 2001})
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_batch_query_endpoint():
    """Test batch query endpoint"""
    with patch("rag_system.api.server.rag_system") as mock_rag:
        mock_rag.batch_query.return_value = [
            {"answer": "Answer 1"},
            {"answer": "Answer 2"},
        ]

        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                "/query/batch",
                json={
                    "questions": ["Question 1", "Question 2"],
                    "return_sources": False,
                },
            )

            assert response.status_code == 200
            data = response.json()
            assert len(data["results"]) == 2


@pytest.mark.asyncio
async def test_config_endpoint():
    """Test config endpoint"""
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get("/config")

        assert response.status_code == 200
        data = response.json()
        assert "environment" in data
        assert "primary_model" in data
