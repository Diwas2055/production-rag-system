"""
Async RAG System Core Implementation with Performance Optimizations
"""

import asyncio
import logging
import time
from typing import List, Dict, Optional, Any
from pathlib import Path
from contextlib import asynccontextmanager
import structlog

from rag_system.core.config import Settings, get_settings
from rag_system.models.factory import ModelProviderFactory
from rag_system.models.base import BaseAIProvider, ChatMessage, ModelResponse

logger = structlog.get_logger(__name__)


class RAGSystem:
    """
    Production-ready Async RAG System with performance optimizations
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.primary_provider: Optional[BaseAIProvider] = None
        self.fallback_providers: List[BaseAIProvider] = []
        self.is_initialized = False

        # Performance tracking
        self.query_count = 0
        self.total_query_time = 0.0
        self.error_count = 0

        # Connection pools and caches
        self._provider_cache = {}
        self._query_cache = {}

        # Async locks for thread safety
        self._init_lock = asyncio.Lock()
        self._provider_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize the RAG system with proper async patterns"""
        async with self._init_lock:
            if self.is_initialized:
                return

            logger.info("Initializing RAG system", settings=self.settings.environment)

            try:
                # Initialize primary model provider
                await self._initialize_primary_provider()

                # Initialize fallback providers concurrently
                await self._initialize_fallback_providers()

                # Initialize other components
                await self._initialize_components()

                self.is_initialized = True
                logger.info(
                    "RAG system initialized successfully",
                    primary_provider=self.settings.primary_model.provider,
                    fallback_count=len(self.fallback_providers),
                )

            except Exception as e:
                logger.error("Failed to initialize RAG system", error=str(e))
                raise

    async def _initialize_primary_provider(self) -> None:
        """Initialize primary model provider"""
        try:
            self.primary_provider = ModelProviderFactory.create_provider(
                self.settings.primary_model
            )

            # Test the provider
            if not self.primary_provider.is_available():
                raise RuntimeError(
                    f"Primary provider {self.settings.primary_model.provider} is not available"
                )

            logger.info(
                "Primary provider initialized",
                provider=self.settings.primary_model.provider,
                model=self.settings.primary_model.model_name,
            )

        except Exception as e:
            logger.error("Failed to initialize primary provider", error=str(e))
            raise

    async def _initialize_fallback_providers(self) -> None:
        """Initialize fallback providers concurrently"""
        if not self.settings.fallback_models:
            logger.info("No fallback providers configured")
            return

        async def init_provider(model_config):
            try:
                provider = ModelProviderFactory.create_provider(model_config)
                if provider.is_available():
                    return provider
                else:
                    logger.warning(
                        "Fallback provider not available",
                        provider=model_config.provider,
                    )
                    return None
            except Exception as e:
                logger.warning(
                    "Failed to initialize fallback provider",
                    provider=model_config.provider,
                    error=str(e),
                )
                return None

        # Initialize all fallback providers concurrently
        tasks = [init_provider(config) for config in self.settings.fallback_models]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter successful providers
        self.fallback_providers = [
            provider
            for provider in results
            if provider is not None and not isinstance(provider, Exception)
        ]

        logger.info(
            "Fallback providers initialized",
            configured=len(self.settings.fallback_models),
            available=len(self.fallback_providers),
        )

    async def _initialize_components(self) -> None:
        """Initialize other system components"""
        logger.info("Initializing additional components")

        try:
            # Initialize document processors
            await self._initialize_document_processors()

            # Initialize vector stores
            await self._initialize_vector_stores()

            # Initialize search components
            await self._initialize_search_components()

            # Initialize caching layer
            await self._initialize_caching()

            logger.info("Additional components initialized successfully")

        except Exception as e:
            logger.error("Failed to initialize components", error=str(e))
            raise

    async def _initialize_document_processors(self) -> None:
        """Initialize document processing components"""
        logger.debug("Initializing document processors")

        # Document loaders for different file types
        self._document_loaders = {
            ".txt": self._load_text_document,
            ".md": self._load_markdown_document,
            ".pdf": self._load_pdf_document,
            ".docx": self._load_docx_document,
            ".html": self._load_html_document,
            ".json": self._load_json_document,
        }

        # Text splitter for chunking
        self._text_splitter = {
            "chunk_size": self.settings.rag.chunk_size,
            "chunk_overlap": self.settings.rag.chunk_overlap,
        }

        logger.debug("Document processors initialized")

    async def _initialize_vector_stores(self) -> None:
        """Initialize vector database connections"""
        logger.debug(
            "Initializing vector stores", provider=self.settings.vector_db.provider
        )

        # Vector store configuration
        self._vector_store_config = {
            "provider": self.settings.vector_db.provider,
            "collection_name": self.settings.vector_db.collection_name,
            "embedding_model": self.settings.rag.embedding_model,
            "dimensions": self.settings.rag.embedding_dimensions,
        }

        # Initialize based on provider
        if self.settings.vector_db.provider == "chroma":
            await self._initialize_chroma()
        elif self.settings.vector_db.provider == "pinecone":
            await self._initialize_pinecone()
        elif self.settings.vector_db.provider == "weaviate":
            await self._initialize_weaviate()
        elif self.settings.vector_db.provider == "qdrant":
            await self._initialize_qdrant()

        logger.debug("Vector stores initialized")

    async def _initialize_search_components(self) -> None:
        """Initialize search and retrieval components"""
        logger.debug("Initializing search components")

        # Hybrid search configuration
        self._search_config = {
            "hybrid_search": self.settings.rag.hybrid_search,
            "use_reranking": self.settings.rag.use_reranking,
            "retrieval_k": self.settings.rag.retrieval_k,
        }

        # BM25 search for keyword matching
        if self.settings.rag.hybrid_search:
            self._bm25_index = None  # Will be initialized when documents are indexed

        # Reranking model
        if self.settings.rag.use_reranking:
            self._reranker = None  # Will be initialized when needed

        logger.debug("Search components initialized")

    async def _initialize_caching(self) -> None:
        """Initialize caching layer"""
        logger.debug("Initializing caching layer")

        if self.settings.redis.enabled:
            try:
                # Redis cache configuration
                self._cache_config = {
                    "host": self.settings.redis.host,
                    "port": self.settings.redis.port,
                    "db": self.settings.redis.db,
                    "password": self.settings.redis.password,
                }

                # Test Redis connection (placeholder)
                logger.debug("Redis cache configured", host=self.settings.redis.host)

            except Exception as e:
                logger.warning("Redis cache initialization failed", error=str(e))
                self.settings.redis.enabled = False

        logger.debug("Caching layer initialized")

    async def _initialize_chroma(self) -> None:
        """Initialize ChromaDB vector store"""
        logger.debug("Initializing ChromaDB")
        # ChromaDB initialization would go here
        pass

    async def _initialize_pinecone(self) -> None:
        """Initialize Pinecone vector store"""
        logger.debug("Initializing Pinecone")
        # Pinecone initialization would go here
        pass

    async def _initialize_weaviate(self) -> None:
        """Initialize Weaviate vector store"""
        logger.debug("Initializing Weaviate")
        # Weaviate initialization would go here
        pass

    async def _initialize_qdrant(self) -> None:
        """Initialize Qdrant vector store"""
        logger.debug("Initializing Qdrant")
        # Qdrant initialization would go here
        pass

    # Document loader methods
    async def _load_text_document(self, file_path: str) -> str:
        """Load plain text document"""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    async def _load_markdown_document(self, file_path: str) -> str:
        """Load markdown document"""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    async def _load_pdf_document(self, file_path: str) -> str:
        """Load PDF document (placeholder)"""
        logger.warning("PDF loading not yet implemented", file_path=file_path)
        return ""

    async def _load_docx_document(self, file_path: str) -> str:
        """Load DOCX document (placeholder)"""
        logger.warning("DOCX loading not yet implemented", file_path=file_path)
        return ""

    async def _load_html_document(self, file_path: str) -> str:
        """Load HTML document"""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            # Basic HTML tag removal
            import re

            return re.sub(r"<[^>]+>", "", content).strip()

    async def _load_json_document(self, file_path: str) -> str:
        """Load JSON document"""
        import json

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return json.dumps(data, indent=2)

    async def query(
        self, question: str, context: Optional[str] = None, return_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Process a query asynchronously with comprehensive error handling

        Args:
            question: The question to answer
            context: Optional context to include
            return_sources: Whether to return source information

        Returns:
            Dict containing answer and metadata
        """
        if not self.is_initialized:
            await self.initialize()

        # Validate input
        if not question or not isinstance(question, str):
            raise ValueError("Question must be a non-empty string")

        question = question.strip()
        if len(question) > 2000:
            raise ValueError("Question exceeds maximum length of 2000 characters")

        start_time = time.time()
        query_id = f"query_{int(time.time() * 1000)}"

        logger.info(
            "Processing query",
            query_id=query_id,
            question_length=len(question),
            has_context=context is not None,
        )

        try:
            # Check cache first
            cache_key = self._get_cache_key(question, context)
            if cache_key in self._query_cache:
                logger.info("Cache hit", query_id=query_id)
                cached_result = self._query_cache[cache_key]
                cached_result["query_time"] = time.time() - start_time
                return cached_result

            # Prepare messages
            messages = []

            if context:
                messages.append(
                    ChatMessage(
                        role="system",
                        content=f"Use the following context to answer the question: {context}",
                    )
                )

            messages.append(ChatMessage(role="user", content=question))

            # Try primary provider first, then fallbacks
            response = await self._generate_with_fallback(messages, query_id)

            # Format result
            result = {
                "answer": response.content,
                "model": response.model,
                "usage": response.usage,
                "query_time": time.time() - start_time,
                "query_id": query_id,
            }

            if return_sources and context:
                result["sources"] = [{"content": context[:200] + "..."}]

            # Cache the result
            self._query_cache[cache_key] = result.copy()

            # Update metrics
            self.query_count += 1
            self.total_query_time += result["query_time"]

            logger.info(
                "Query completed successfully",
                query_id=query_id,
                query_time=result["query_time"],
                model=response.model,
            )

            return result

        except Exception as e:
            self.error_count += 1
            logger.error(
                "Query failed",
                query_id=query_id,
                error=str(e),
                query_time=time.time() - start_time,
            )
            raise

    async def _generate_with_fallback(
        self, messages: List[ChatMessage], query_id: str
    ) -> ModelResponse:
        """Generate response with fallback providers"""

        # Try primary provider
        if self.primary_provider and self.primary_provider.is_available():
            try:
                logger.debug("Trying primary provider", query_id=query_id)
                return await self.primary_provider.generate(
                    messages=messages,
                    model=self.settings.primary_model.model_name,
                    temperature=self.settings.primary_model.temperature,
                    max_tokens=self.settings.primary_model.max_tokens,
                )
            except Exception as e:
                logger.warning(
                    "Primary provider failed", query_id=query_id, error=str(e)
                )

        # Try fallback providers
        for i, provider in enumerate(self.fallback_providers):
            if provider.is_available():
                try:
                    model_config = self.settings.fallback_models[i]
                    logger.debug(
                        "Trying fallback provider",
                        query_id=query_id,
                        provider=model_config.provider,
                        index=i,
                    )

                    return await provider.generate(
                        messages=messages,
                        model=model_config.model_name,
                        temperature=model_config.temperature,
                        max_tokens=model_config.max_tokens,
                    )
                except Exception as e:
                    logger.warning(
                        "Fallback provider failed",
                        query_id=query_id,
                        provider=model_config.provider,
                        index=i,
                        error=str(e),
                    )
                    continue

        raise RuntimeError("All AI providers failed")

    async def batch_query(
        self, questions: List[str], max_concurrent: int = 10
    ) -> List[Dict[str, Any]]:
        """Process multiple queries concurrently with rate limiting"""
        if not questions:
            return []

        logger.info(
            "Processing batch query",
            question_count=len(questions),
            max_concurrent=max_concurrent,
        )

        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_single(question: str) -> Dict[str, Any]:
            async with semaphore:
                try:
                    return await self.query(question, return_sources=False)
                except Exception as e:
                    logger.warning(
                        "Batch item failed", question=question[:50], error=str(e)
                    )
                    return {
                        "answer": f"Error: {str(e)}",
                        "error": True,
                        "query_time": 0.0,
                    }

        # Process all questions concurrently
        tasks = [process_single(q) for q in questions]
        results = await asyncio.gather(*tasks, return_exceptions=False)

        logger.info(
            "Batch query completed",
            total=len(results),
            successful=sum(1 for r in results if not r.get("error", False)),
        )

        return results

    async def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check"""
        if not self.is_initialized:
            return {"status": "not_initialized"}

        health = {
            "status": "healthy",
            "primary_provider": {
                "provider": self.settings.primary_model.provider,
                "available": (
                    self.primary_provider.is_available()
                    if self.primary_provider
                    else False
                ),
                "model": self.settings.primary_model.model_name,
            },
            "fallback_providers": [],
        }

        for i, provider in enumerate(self.fallback_providers):
            model_config = self.settings.fallback_models[i]
            health["fallback_providers"].append(
                {
                    "provider": model_config.provider,
                    "available": provider.is_available(),
                    "model": model_config.model_name,
                }
            )

        return health

    async def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        avg_query_time = (
            self.total_query_time / self.query_count if self.query_count > 0 else 0
        )

        return {
            "total_queries": self.query_count,
            "total_time": self.total_query_time,
            "avg_query_time": avg_query_time,
            "estimated_qps": 1.0 / avg_query_time if avg_query_time > 0 else 0,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(self.query_count, 1),
            "cache_size": len(self._query_cache),
            "providers": {
                "primary": (
                    self.primary_provider.is_available()
                    if self.primary_provider
                    else False
                ),
                "fallback_count": len(self.fallback_providers),
                "fallback_available": sum(
                    1 for p in self.fallback_providers if p.is_available()
                ),
            },
        }

    def _get_cache_key(self, question: str, context: Optional[str] = None) -> str:
        """Generate cache key for query"""
        import hashlib

        content = f"{question}:{context or ''}"
        return hashlib.md5(content.encode()).hexdigest()

    async def shutdown(self) -> None:
        """Cleanup resources"""
        logger.info("Shutting down RAG system")

        # Clear caches
        self._query_cache.clear()
        self._provider_cache.clear()

        # Reset state
        self.is_initialized = False

        logger.info("RAG system shutdown complete")
