"""
Pytest configuration and fixtures
"""

import pytest
import asyncio
from typing import AsyncGenerator

from rag_system.core.config import Settings, ModelConfig, AIProvider
from rag_system.core.rag import RAGSystem


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def test_settings() -> Settings:
    """Test settings fixture"""
    return Settings(
        environment="development",
        debug=True,
        primary_model=ModelConfig(
            provider=AIProvider.OPENAI, model_name="gpt-3.5-turbo", api_key="test-key"
        ),
        openai_api_key="test-key",
    )


@pytest.fixture
async def rag_system(test_settings: Settings) -> AsyncGenerator[RAGSystem, None]:
    """RAG system fixture"""
    system = RAGSystem(test_settings)
    await system.initialize()
    yield system
    await system.shutdown()
