"""
Test RAG system core functionality
"""

import pytest
from unittest.mock import AsyncMock, patch

from rag_system.core.rag import RAGSystem
from rag_system.core.config import Settings, ModelConfig, AIProvider


class TestRAGSystem:
    """Test RAG system"""

    @pytest.mark.asyncio
    async def test_initialization(self, test_settings: Settings):
        """Test RAG system initialization"""
        with patch(
            "rag_system.models.factory.ModelProviderFactory.create_provider"
        ) as mock_factory:
            mock_provider = AsyncMock()
            mock_provider.is_available.return_value = True
            mock_factory.return_value = mock_provider

            rag = RAGSystem(test_settings)
            await rag.initialize()

            assert rag.is_initialized
            assert rag.primary_provider is not None

    @pytest.mark.asyncio
    async def test_query_validation(self, rag_system: RAGSystem):
        """Test query input validation"""
        # Empty question
        with pytest.raises(ValueError, match="non-empty string"):
            await rag_system.query("")

        # Too long question
        long_question = "x" * 2001
        with pytest.raises(ValueError, match="exceeds maximum length"):
            await rag_system.query(long_question)

    @pytest.mark.asyncio
    async def test_query_success(self, rag_system: RAGSystem):
        """Test successful query"""
        with patch.object(rag_system, "_generate_with_fallback") as mock_generate:
            from rag_system.models.base import ModelResponse

            mock_generate.return_value = ModelResponse(
                content="Test answer", model="gpt-3.5-turbo", usage={"tokens": 100}
            )

            result = await rag_system.query("What is AI?")

            assert result["answer"] == "Test answer"
            assert result["model"] == "gpt-3.5-turbo"
            assert result["usage"]["tokens"] == 100

    @pytest.mark.asyncio
    async def test_batch_query(self, rag_system: RAGSystem):
        """Test batch query processing"""
        with patch.object(rag_system, "query") as mock_query:
            mock_query.return_value = {"answer": "Test answer"}

            questions = ["Question 1", "Question 2"]
            results = await rag_system.batch_query(questions)

            assert len(results) == 2
            assert mock_query.call_count == 2

    @pytest.mark.asyncio
    async def test_health_check(self, rag_system: RAGSystem):
        """Test health check"""
        health = await rag_system.health_check()

        assert "status" in health
        assert "primary_provider" in health
        assert "fallback_providers" in health
