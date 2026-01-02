"""
Production FastAPI Server - Async-First RAG System
High-performance, scalable API with modern FastAPI patterns
"""

import asyncio
import logging
import time
import psutil
import os
from contextlib import asynccontextmanager
from typing import Annotated, List, Optional, Dict, Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, status, Depends, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
import structlog

from rag_system.core.config import Settings
from rag_system.core.rag import RAGSystem

# Setup structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)


def get_memory_usage() -> Dict[str, Any]:
    """Get current memory usage statistics"""
    try:
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        memory_percent = process.memory_percent()

        # System memory info
        system_memory = psutil.virtual_memory()

        return {
            "process": {
                "rss": memory_info.rss,  # Resident Set Size
                "vms": memory_info.vms,  # Virtual Memory Size
                "rss_mb": round(memory_info.rss / 1024 / 1024, 2),
                "vms_mb": round(memory_info.vms / 1024 / 1024, 2),
                "percent": round(memory_percent, 2),
            },
            "system": {
                "total_mb": round(system_memory.total / 1024 / 1024, 2),
                "available_mb": round(system_memory.available / 1024 / 1024, 2),
                "used_mb": round(system_memory.used / 1024 / 1024, 2),
                "percent": round(system_memory.percent, 2),
            },
        }
    except Exception as e:
        logger.warning("Failed to get memory usage", error=str(e))
        return {
            "process": {"error": "Unable to retrieve process memory"},
            "system": {"error": "Unable to retrieve system memory"},
        }


# Global instances with proper typing
settings: Optional[Settings] = None
rag_system: Optional[RAGSystem] = None


# Dependency injection
async def get_rag_system() -> RAGSystem:
    """Dependency to get RAG system instance"""
    if rag_system is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG system not initialized",
        )
    return rag_system


async def get_settings() -> Settings:
    """Dependency to get settings instance"""
    if settings is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Settings not initialized",
        )
    return settings


# Request/Response Models with Pydantic V2
class QueryRequest(BaseModel):
    """Query request with comprehensive validation"""

    model_config = ConfigDict(
        str_strip_whitespace=True, validate_assignment=True, extra="forbid"
    )

    question: Annotated[
        str,
        Field(
            min_length=1,
            max_length=2000,
            description="Question to ask the RAG system",
            examples=["What are our security features?"],
        ),
    ]
    context: Annotated[
        Optional[str],
        Field(
            default=None,
            max_length=10000,
            description="Additional context for the query",
        ),
    ]
    return_sources: Annotated[
        bool, Field(default=True, description="Whether to include source citations")
    ]
    max_sources: Annotated[
        int,
        Field(
            default=3, ge=1, le=10, description="Maximum number of sources to return"
        ),
    ]
    stream: Annotated[bool, Field(default=False, description="Stream the response")]


class SourceDocument(BaseModel):
    """Source document model"""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(description="Document content excerpt")
    metadata: Dict[str, Any] = Field(description="Document metadata")
    relevance_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Relevance score"
    )


class QueryResponse(BaseModel):
    """Query response with comprehensive metadata"""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="Generated answer")
    query_id: str = Field(description="Unique query identifier")
    model: Optional[str] = Field(default=None, description="Model used")
    usage: Optional[Dict[str, Any]] = Field(default=None, description="Token usage")
    sources: Optional[List[SourceDocument]] = Field(
        default=None, description="Source documents"
    )
    citations: Optional[str] = Field(default=None, description="Formatted citations")
    query_time: float = Field(description="Query processing time in seconds")
    timestamp: str = Field(description="Response timestamp")


class BatchQueryRequest(BaseModel):
    """Batch query request with validation"""

    model_config = ConfigDict(extra="forbid")

    questions: Annotated[
        List[str],
        Field(min_length=1, max_length=100, description="List of questions to process"),
    ]
    return_sources: Annotated[
        bool,
        Field(default=False, description="Include sources (increases response size)"),
    ]
    max_concurrent: Annotated[
        int, Field(default=10, ge=1, le=50, description="Maximum concurrent queries")
    ]


class BatchQueryResponse(BaseModel):
    """Batch query response"""

    model_config = ConfigDict(extra="forbid")

    results: List[QueryResponse]
    total_queries: int
    successful_queries: int
    failed_queries: int
    total_time: float


class HealthResponse(BaseModel):
    """Health check response"""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(description="Service status")
    version: str = Field(description="API version")
    uptime: float = Field(description="Uptime in seconds")
    primary_provider: Dict[str, Any] = Field(description="Primary AI provider status")
    fallback_providers: List[Dict[str, Any]] = Field(description="Fallback providers")
    system_info: Dict[str, Any] = Field(description="System information")


class ErrorResponse(BaseModel):
    """Standardized error response"""

    model_config = ConfigDict(extra="forbid")

    error: str = Field(description="Error type")
    message: str = Field(description="Error message")
    details: Optional[Dict[str, Any]] = Field(default=None, description="Error details")
    request_id: Optional[str] = Field(
        default=None, description="Request ID for tracking"
    )


# Middleware for request tracking
class RequestTrackingMiddleware:
    """Middleware to track requests with correlation IDs"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            request_id = str(uuid4())
            scope["request_id"] = request_id

            # Add to structured logging context
            structlog.contextvars.clear_contextvars()
            structlog.contextvars.bind_contextvars(request_id=request_id)

        await self.app(scope, receive, send)


# Application lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan with proper resource management"""
    global settings, rag_system

    start_time = time.time()
    logger.info("Starting RAG API server", version="1.0.0")

    try:
        # Import for startup
        from rag_system.core.config import get_settings as _get_settings
        from rag_system.core.rag import RAGSystem

        # Initialize settings
        settings = _get_settings()
        logger.info("Settings initialized", environment=settings.environment)

        # Initialize RAG system
        rag_system = RAGSystem(settings)
        await rag_system.initialize()

        startup_time = time.time() - start_time
        logger.info(
            "RAG system ready",
            startup_time=startup_time,
            providers=len(settings.fallback_models) + 1,
        )

        yield

    except Exception as e:
        logger.error("Failed to initialize RAG system", error=str(e))
        raise
    finally:
        # Cleanup resources
        if rag_system:
            logger.info("Shutting down RAG system")
            await rag_system.shutdown()
        logger.info("Server shutdown complete")


# Initialize FastAPI with modern configuration
app = FastAPI(
    title="Production RAG API",
    description="High-performance async RAG system with multi-AI provider support",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    responses={
        422: {"model": ErrorResponse, "description": "Validation Error"},
        500: {"model": ErrorResponse, "description": "Internal Server Error"},
        503: {"model": ErrorResponse, "description": "Service Unavailable"},
    },
)

# Add middleware stack
app.add_middleware(RequestTrackingMiddleware)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


# Custom exception handlers
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors"""
    request_id = getattr(request.scope, "request_id", None)
    logger.warning("Validation error", error=str(exc), request_id=request_id)

    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=ErrorResponse(
            error="ValidationError", message=str(exc), request_id=request_id
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected errors"""
    request_id = getattr(request.scope, "request_id", None)
    logger.error("Unexpected error", error=str(exc), request_id=request_id)

    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=ErrorResponse(
            error="InternalServerError",
            message="An unexpected error occurred",
            request_id=request_id,
        ).model_dump(),
    )


# API Endpoints
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Production RAG API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "features": [
            "Multi-AI provider support",
            "Async processing",
            "Source citations",
            "Batch queries",
            "Streaming responses",
        ],
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    rag: Annotated[RAGSystem, Depends(get_rag_system)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Comprehensive health check endpoint"""
    try:
        health_data = await rag.health_check()

        return HealthResponse(
            status="healthy",
            version="1.0.0",
            uptime=(
                time.time() - app.state.start_time
                if hasattr(app.state, "start_time")
                else 0
            ),
            primary_provider=health_data.get("primary_provider", {}),
            fallback_providers=health_data.get("fallback_providers", []),
            system_info={
                "environment": settings.environment,
                "debug": settings.debug,
                "api_workers": settings.api_workers,
            },
        )
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service unhealthy"
        )


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_endpoint(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    rag: Annotated["RAGSystem", Depends(get_rag_system)],
    http_request: Request,
):
    """
    Process a single query with comprehensive error handling

    - **question**: The question to ask (1-2000 characters)
    - **context**: Optional additional context
    - **return_sources**: Include source citations
    - **max_sources**: Maximum sources to return (1-10)
    - **stream**: Stream the response (not implemented yet)
    """
    query_id = str(uuid4())
    request_id = getattr(http_request.scope, "request_id", None)
    start_time = time.time()

    logger.info(
        "Processing query",
        query_id=query_id,
        request_id=request_id,
        question_length=len(request.question),
    )

    try:
        # Process the query
        result = await rag.query(
            question=request.question,
            context=request.context,
            return_sources=request.return_sources,
        )

        # Format response
        response = QueryResponse(
            answer=result["answer"],
            query_id=query_id,
            model=result.get("model"),
            usage=result.get("usage"),
            sources=(
                [
                    SourceDocument(
                        content=source["content"],
                        metadata=source["metadata"],
                        relevance_score=source.get("relevance_score"),
                    )
                    for source in result.get("sources", [])[: request.max_sources]
                ]
                if result.get("sources")
                else None
            ),
            citations=result.get("citations"),
            query_time=time.time() - start_time,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

        # Log successful query (background task)
        background_tasks.add_task(
            log_query_metrics,
            query_id=query_id,
            question_length=len(request.question),
            response_length=len(response.answer),
            query_time=response.query_time,
            sources_count=len(response.sources) if response.sources else 0,
        )

        return response

    except ValueError as e:
        logger.warning("Query validation error", query_id=query_id, error=str(e))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error("Query processing failed", query_id=query_id, error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Query processing failed",
        )


@app.post("/query/batch", response_model=BatchQueryResponse, tags=["Query"])
async def batch_query_endpoint(
    request: BatchQueryRequest,
    background_tasks: BackgroundTasks,
    rag: Annotated["RAGSystem", Depends(get_rag_system)],
    http_request: Request,
):
    """
    Process multiple queries concurrently with rate limiting

    - **questions**: List of questions (1-100)
    - **return_sources**: Include sources (increases response size)
    - **max_concurrent**: Maximum concurrent queries (1-50)
    """
    batch_id = str(uuid4())
    request_id = getattr(http_request.scope, "request_id", None)
    start_time = time.time()

    logger.info(
        "Processing batch query",
        batch_id=batch_id,
        request_id=request_id,
        question_count=len(request.questions),
        max_concurrent=request.max_concurrent,
    )

    try:
        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(request.max_concurrent)

        async def process_single_query(question: str, index: int) -> QueryResponse:
            async with semaphore:
                query_id = f"{batch_id}-{index}"
                try:
                    result = await rag.query(
                        question=question, return_sources=request.return_sources
                    )

                    return QueryResponse(
                        answer=result["answer"],
                        query_id=query_id,
                        model=result.get("model"),
                        usage=result.get("usage"),
                        sources=(
                            [
                                SourceDocument(
                                    content=source["content"],
                                    metadata=source["metadata"],
                                )
                                for source in result.get("sources", [])
                            ]
                            if result.get("sources")
                            else None
                        ),
                        citations=result.get("citations"),
                        query_time=0.0,  # Individual timing not tracked in batch
                        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    )
                except Exception as e:
                    logger.warning(
                        "Batch query item failed", query_id=query_id, error=str(e)
                    )
                    return QueryResponse(
                        answer=f"Error: {str(e)}",
                        query_id=query_id,
                        query_time=0.0,
                        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    )

        # Process all queries concurrently
        tasks = [
            process_single_query(question, i)
            for i, question in enumerate(request.questions)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=False)

        # Calculate metrics
        successful_queries = sum(
            1 for r in results if not r.answer.startswith("Error:")
        )
        failed_queries = len(results) - successful_queries
        total_time = time.time() - start_time

        # Log batch metrics (background task)
        background_tasks.add_task(
            log_batch_metrics,
            batch_id=batch_id,
            total_queries=len(results),
            successful_queries=successful_queries,
            failed_queries=failed_queries,
            total_time=total_time,
        )

        return BatchQueryResponse(
            results=results,
            total_queries=len(results),
            successful_queries=successful_queries,
            failed_queries=failed_queries,
            total_time=total_time,
        )

    except Exception as e:
        logger.error("Batch processing failed", batch_id=batch_id, error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch processing failed",
        )


@app.get("/config", tags=["Configuration"])
async def get_config(settings: Annotated["Settings", Depends(get_settings)]):
    """Get current system configuration (non-sensitive data only)"""
    return {
        "environment": settings.environment,
        "version": "1.0.0",
        "primary_model": {
            "provider": settings.primary_model.provider,
            "model_name": settings.primary_model.model_name,
        },
        "fallback_models": [
            {
                "provider": model.provider,
                "model_name": model.model_name,
            }
            for model in settings.fallback_models
        ],
        "rag_config": {
            "chunk_size": settings.rag.chunk_size,
            "retrieval_k": settings.rag.retrieval_k,
            "hybrid_search": settings.rag.hybrid_search,
        },
        "api_config": {
            "workers": settings.api_workers,
            "host": settings.api_host,
            "port": settings.api_port,
        },
    }


@app.get("/metrics", tags=["Monitoring"])
async def get_metrics(rag: Annotated["RAGSystem", Depends(get_rag_system)]):
    """Get system performance metrics"""
    try:
        stats = await rag.get_performance_stats()
        return {
            "queries": {
                "total": stats.get("total_queries", 0),
                "avg_time": stats.get("avg_query_time", 0),
                "estimated_qps": stats.get("estimated_qps", 0),
            },
            "system": {
                "uptime": (
                    time.time() - app.state.start_time
                    if hasattr(app.state, "start_time")
                    else 0
                ),
                "memory_usage": get_memory_usage(),
            },
        }
    except Exception as e:
        logger.error("Failed to get metrics", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve metrics",
        )


# Background task functions
async def log_query_metrics(
    query_id: str,
    question_length: int,
    response_length: int,
    query_time: float,
    sources_count: int,
):
    """Log query metrics for monitoring"""
    logger.info(
        "Query completed",
        query_id=query_id,
        question_length=question_length,
        response_length=response_length,
        query_time=query_time,
        sources_count=sources_count,
    )


async def log_batch_metrics(
    batch_id: str,
    total_queries: int,
    successful_queries: int,
    failed_queries: int,
    total_time: float,
):
    """Log batch processing metrics"""
    logger.info(
        "Batch completed",
        batch_id=batch_id,
        total_queries=total_queries,
        successful_queries=successful_queries,
        failed_queries=failed_queries,
        total_time=total_time,
        success_rate=successful_queries / total_queries if total_queries > 0 else 0,
    )


def main():
    """Run the server with optimized configuration"""
    import uvicorn

    # Import settings
    from rag_system.core.config import get_settings as _get_settings

    settings = _get_settings()

    # Store start time
    app.state.start_time = time.time()

    # Configure uvicorn for production
    uvicorn_config = {
        "app": "rag_system.api.server:app",
        "host": settings.api_host,
        "port": settings.api_port,
        "workers": 1,  # Use 1 worker for async applications
        "loop": "uvloop",  # Use uvloop for better performance
        "http": "httptools",  # Use httptools for better HTTP parsing
        "reload": settings.is_development,
        "log_level": settings.log_level.lower(),
        "access_log": True,
        "server_header": False,  # Don't expose server info
        "date_header": False,  # Don't add date header
    }

    logger.info("Starting FastAPI server", config=uvicorn_config)
    uvicorn.run(**uvicorn_config)


if __name__ == "__main__":
    main()
