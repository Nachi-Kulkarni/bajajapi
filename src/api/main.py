"""FastAPI application for Bajaj Insurance RAG Chatbot"""

import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import logging
import time
import traceback
import asyncio

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from core.config_manager import get_settings, get_config_manager
from core.startup_manager import StartupManager
from core.service_registry import ServiceCriticality

# Get unified configuration
settings = get_settings()
config_manager = get_config_manager()

from fastapi import FastAPI, HTTPException, Request, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.exception_handlers import http_exception_handler
import uvicorn

from api.models import (
    HackRXRequest, 
    HackRXResponse, 
    DetailedHackRXResponse,
    HealthCheckResponse, 
    ErrorResponse
)
from api.document_processor import DocumentProcessor
from api.enhanced_rag_integration import EnhancedRAGIntegrationService
from src.models.database_utils import db_service
from rag_system.embeddings.distributed_vector_database import DistributedVectorDatabase, VectorStoreConfig
from services.connection_pool import ConnectionPoolManager
from services.task_queue import TaskQueueManager, TaskPriority, initialize_task_queue, get_task_queue_manager, close_task_queue
from services.rag_task_handlers import (
    register_rag_handlers, 
    submit_document_processing_task,
    submit_query_processing_task,
    submit_embedding_generation_task
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Service instances (will be populated by StartupManager)
app_services = {}

# Initialize startup manager
startup_manager = StartupManager(config_manager, app_services)

# Service initializer functions
async def initialize_connection_pool():
    """Initialize connection pool manager"""
    from services.connection_pool import ConnectionPoolConfig
    
    # Create connection pool configuration from settings
    pool_config = ConnectionPoolConfig(
        http_max_connections=getattr(config_manager.settings, 'connection_pool_size', 100),
        http_max_connections_per_host=30,
        http_timeout=30,
        db_min_connections=5,
        db_max_connections=getattr(config_manager.settings, 'db_pool_size', 20),
        db_timeout=getattr(config_manager.settings, 'db_pool_timeout', 60),
        redis_max_connections=50,
        redis_timeout=30,
        health_check_interval=getattr(config_manager.settings, 'health_check_interval', 60)
    )
    
    # Get database and redis URLs from settings
    database_url = getattr(config_manager.settings, 'database_url', None)
    redis_url = getattr(config_manager.settings, 'redis_url', None)
    
    # Build database URL if not provided directly
    if not database_url and hasattr(config_manager.settings, 'db_host'):
        db_password = getattr(config_manager.settings, 'db_password', '')
        password_part = f":{db_password}" if db_password else ""
        database_url = f"postgresql://{config_manager.settings.db_user}{password_part}@{config_manager.settings.db_host}:{config_manager.settings.db_port}/{config_manager.settings.db_name}"
    
    # Log configuration status
    if not database_url:
        logger.warning("Database URL not configured - database pool will be disabled")
    if not redis_url:
        logger.warning("Redis URL not configured - Redis pool will be disabled")
    
    # Initialize connection pool manager (it handles None URLs gracefully)
    connection_pool_manager = ConnectionPoolManager(pool_config, database_url, redis_url)
    await connection_pool_manager.initialize()
    logger.info("Connection pool manager initialized successfully")
    return connection_pool_manager

async def initialize_database():
    """Initialize PostgreSQL database"""
    logger.info("Initializing PostgreSQL database...")
    
    # Check if database URL is configured
    database_url = getattr(config_manager.settings, 'database_url', None)
    if not database_url:
        # Try to build from individual components
        if hasattr(config_manager.settings, 'db_host'):
            db_password = getattr(config_manager.settings, 'db_password', '')
            password_part = f":{db_password}" if db_password else ""
            database_url = f"postgresql://{config_manager.settings.db_user}{password_part}@{config_manager.settings.db_host}:{config_manager.settings.db_port}/{config_manager.settings.db_name}"
            logger.info(f"Built database URL from components: postgresql://{config_manager.settings.db_user}:***@{config_manager.settings.db_host}:{config_manager.settings.db_port}/{config_manager.settings.db_name}")
        else:
            logger.warning("No database configuration found. Database service will be initialized without connection.")
    
    try:
        db_service.initialize_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        logger.warning("Database service will continue in limited mode")
    
    return db_service

async def initialize_vector_database():
    """Initialize distributed vector database with validation"""
    try:
        # Validate Redis availability if it's the primary backend
        if distributed_config and distributed_config.get('primary_backend') == 'redis':
            redis_config = distributed_config.get('redis', {})
            redis_host = redis_config.get('host', 'localhost')
            redis_port = redis_config.get('port', 6379)
            
            # Test Redis connection before initializing vector database
            import redis.asyncio as aioredis
            try:
                redis_client = aioredis.Redis(host=redis_host, port=redis_port, decode_responses=False)
                await redis_client.ping()
                await redis_client.close()
                logger.info(f"Redis connection validated for vector database: {redis_host}:{redis_port}")
            except Exception as redis_error:
                error_msg = f"Redis validation failed for vector database primary backend: {redis_error}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            
            # Validate dimension consistency
            expected_dimension = distributed_config.get('dimension', 1024)
            if expected_dimension != vector_config.dimension:
                error_msg = f"Dimension mismatch: config has {expected_dimension}, VectorStoreConfig has {vector_config.dimension}"
                logger.error(error_msg)
                raise ValueError(error_msg)
        
        # Initialize the vector database
        await vector_db_service.initialize()
        logger.info(f"Distributed vector database initialized successfully with {vector_config.backend} backend")
        return vector_db_service
        
    except Exception as e:
        logger.error(f"Failed to initialize vector database: {e}")
        raise

async def initialize_task_queue_service():
    """Initialize task queue system"""
    settings = config_manager.settings
    use_redis = getattr(settings, 'redis_url', None) is not None
    redis_url = settings.redis_url
    num_workers = getattr(settings, 'connection_pool_size', 4)
    
    task_queue_manager = await initialize_task_queue(
        use_redis=use_redis,
        redis_url=redis_url,
        queue_name="rag_task_queue",
        num_workers=num_workers
    )
    
    logger.info(f"Task queue system initialized with {num_workers} workers (Redis: {use_redis})")
    return task_queue_manager

async def initialize_rag_service():
    """Initialize RAG service"""
    await rag_service.initialize()
    
    # Register RAG task handlers after both task queue and RAG service are ready
    task_queue_manager = app_services.get('task_queue')
    if task_queue_manager:
        register_rag_handlers(
            task_queue_manager,
            document_processor,
            vector_db_service,
            rag_service
        )
        logger.info("RAG task handlers registered")
    
    logger.info("RAG service initialized successfully")
    return rag_service

# Cleanup handlers
async def cleanup_connection_pool(service_instance):
    """Cleanup connection pool manager"""
    if service_instance:
        await service_instance.close()
        logger.info("Connection pool manager closed")

async def cleanup_task_queue(service_instance):
    """Cleanup task queue system"""
    if service_instance:
        await service_instance.stop()
        logger.info("Task queue system stopped")

async def cleanup_vector_database(service_instance):
    """Cleanup distributed vector database"""
    if service_instance:
        await service_instance.close()
        logger.info("Distributed vector database closed")

# Register service initializers with the startup manager
startup_manager.register_service_initializer(
    'connection_pool',
    initialize_connection_pool,
    ServiceCriticality.IMPORTANT,
    dependencies=[],
    cleanup_handler=cleanup_connection_pool
)

startup_manager.register_service_initializer(
    'database',
    initialize_database,
    ServiceCriticality.IMPORTANT,
    dependencies=[],  # Database uses direct connection, not connection pool
    cleanup_handler=None  # Database doesn't need explicit cleanup
)

# Get vector database configuration early for service registration
vector_db_config = getattr(config_manager.settings, 'vector_database', {})
distributed_config = vector_db_config.get('distributed', {})

# Determine vector database criticality and dependencies based on backend
vector_db_criticality = ServiceCriticality.CRITICAL if distributed_config and distributed_config.get('primary_backend') == 'redis' else ServiceCriticality.IMPORTANT
vector_db_dependencies = ['database']

# Add Redis as dependency if it's the primary backend
if distributed_config and distributed_config.get('primary_backend') == 'redis':
    vector_db_dependencies.append('redis')

startup_manager.register_service_initializer(
    'vector_db',
    initialize_vector_database,
    vector_db_criticality,
    dependencies=vector_db_dependencies,
    cleanup_handler=cleanup_vector_database
)

startup_manager.register_service_initializer(
    'task_queue',
    initialize_task_queue_service,
    ServiceCriticality.IMPORTANT,
    dependencies=[],
    cleanup_handler=cleanup_task_queue
)

startup_manager.register_service_initializer(
    'rag_service',
    initialize_rag_service,
    ServiceCriticality.IMPORTANT,
    dependencies=['database', 'vector_db', 'task_queue'],
    cleanup_handler=None  # RAG service cleanup is handled internally
)

# Initialize FastAPI app with robust startup system
app = FastAPI(
    title="Bajaj Insurance RAG Chatbot API",
    description="API for processing insurance documents and answering questions using RAG",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=startup_manager.lifespan_context
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add trusted host middleware for security
app.add_middleware(
    TrustedHostMiddleware, 
    allowed_hosts=settings.allowed_hosts
)

# Initialize services
document_processor = DocumentProcessor()
rag_service = EnhancedRAGIntegrationService()

# Initialize distributed vector database
# Create vector store config from settings
# Note: VectorStoreConfig import and vector_db_config/distributed_config are already defined above for service registration

if distributed_config:
    # Use distributed configuration
    primary_backend = distributed_config.get('primary_backend', 'faiss')
    redis_config = distributed_config.get('redis', {})
    chromadb_config = distributed_config.get('chromadb', {})
    sharding_config = distributed_config.get('sharding', {})
    
    vector_config = VectorStoreConfig(
        backend=primary_backend,
        dimension=distributed_config.get('dimension', config_manager.settings.vector_dimension),
        collection_name=distributed_config.get('collection_name', config_manager.settings.vector_store_collection_name),
        host=redis_config.get('host', config_manager.settings.redis.get('host', 'localhost')),
        port=redis_config.get('port', config_manager.settings.redis.get('port', 6379)),
        redis_prefix=redis_config.get('prefix', config_manager.settings.vector_store_redis_prefix),
        chroma_persist_directory=chromadb_config.get('persist_directory', config_manager.settings.vector_store_chroma_persist_directory),
        shard_count=sharding_config.get('shard_count', config_manager.settings.vector_store_shard_count),
        replication_factor=sharding_config.get('replication_factor', config_manager.settings.vector_store_replication_factor),
        sharding_enabled=sharding_config.get('enabled', config_manager.settings.vector_store_sharding_enabled)
    )
else:
    # Fallback to simple configuration
    vector_config = VectorStoreConfig(
        backend=config_manager.settings.vector_store_type,
        dimension=config_manager.settings.vector_dimension,
        collection_name=config_manager.settings.vector_store_collection_name
    )

vector_db_service = DistributedVectorDatabase(vector_config)

# Connection pool manager will be initialized on startup
connection_pool_manager = None

# Service accessors (for backward compatibility)
def get_connection_pool_manager():
    return app_services.get('connection_pool')

def get_task_queue_manager():
    return app_services.get('task_queue')

def get_vector_db_service():
    return app_services.get('vector_database', vector_db_service)

def get_rag_service():
    return app_services.get('rag_service', rag_service)

# Backward compatibility globals
connection_pool_manager = None
task_queue_manager = None

async def _wait_for_task_completion(task_id: str, timeout: float = 300) -> Optional[Any]:
    """Wait for task completion with timeout"""
    start_time = time.time()
    task_queue_manager = get_task_queue_manager()
    
    if not task_queue_manager:
        logger.error("Task queue manager not available")
        return None
    
    while time.time() - start_time < timeout:
        try:
            result = await task_queue_manager.get_task_result(task_id)
            if result and (getattr(result.status, 'value', result.status) in ['completed', 'failed']):
                return result
            
            # Wait before checking again
            await asyncio.sleep(1.0)
            
        except Exception as e:
            logger.error(f"Error checking task {task_id}: {e}")
            await asyncio.sleep(1.0)
    
    logger.warning(f"Task {task_id} timed out after {timeout} seconds")
    return None

async def _process_hackrx_sync(request: HackRXRequest, start_time: float) -> HackRXResponse:
    """Fallback synchronous processing when task queue is not available"""
    logger.info("Using synchronous processing fallback")
    
    # Process document
    document_content, document_metadata = document_processor.process_document_from_url(
        str(request.documents)
    )
    
    # Convert metadata filters to dictionary if provided
    metadata_filters = None
    if request.metadata_filters:
        metadata_filters = rag_service.create_metadata_filters(
            policy_types=request.metadata_filters.policy_types,
            date_range=request.metadata_filters.date_range,
            coverage_range=request.metadata_filters.coverage_range,
            regions=request.metadata_filters.regions,
            customer_segments=request.metadata_filters.customer_segments,
            tags=request.metadata_filters.tags
        )
    
    # Process questions
    answers = rag_service.process_questions(
        document_content=document_content,
        document_metadata=document_metadata,
        questions=request.questions,
        metadata_filters=metadata_filters
    )
    
    return HackRXResponse(answers=answers)

# Service availability and request logging middleware
@app.middleware("http")
async def service_availability_middleware(request: Request, call_next):
    """Check service availability before processing requests"""
    start_time = time.time()
    
    # Get operational mode manager from app state
    operational_mode_manager = getattr(app.state, 'operational_mode_manager', None)
    
    if operational_mode_manager:
        # Check if the request can be handled in current operational mode
        can_handle, reason = operational_mode_manager.can_handle_request(
            str(request.url.path)
        )
        
        if not can_handle:
            logger.warning(f"Request blocked due to operational mode: {reason}")
            return JSONResponse(
                status_code=503,
                content={
                    "error": "Service Temporarily Unavailable",
                    "message": reason,
                    "operational_mode": operational_mode_manager.current_mode.value,
                    "retry_after": 30
                }
            )
    
    # Process the request
    response = await call_next(request)
    
    # Log the request
    process_time = time.time() - start_time
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Time: {process_time:.4f}s"
    )
    
    return response

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception: {exc}")
    logger.error(traceback.format_exc())
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="InternalServerError",
            message="An unexpected error occurred",
            details={"type": type(exc).__name__, "message": str(exc)},
            timestamp=datetime.now().isoformat()
        ).dict()
    )

# HTTP exception handler
@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")
    
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=f"HTTP{exc.status_code}",
            message=exc.detail,
            timestamp=datetime.now().isoformat()
        ).dict()
    )

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Bajaj Insurance RAG Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint with robust service status"""
    try:
        # Get service registry and operational mode from app state
        service_registry = getattr(app.state, 'service_registry', None)
        operational_mode_manager = getattr(app.state, 'operational_mode_manager', None)
        
        if service_registry and operational_mode_manager:
            # Use robust service status from registry
            service_stats = service_registry.get_service_statistics()
            operational_mode = operational_mode_manager.current_mode.value
            
            # Determine overall health based on operational mode
            overall_status = "healthy"
            if operational_mode in ["EMERGENCY", "MAINTENANCE"]:
                overall_status = "degraded"
            elif operational_mode == "MINIMAL":
                overall_status = "limited"
            
            services = {}
            for service_name in service_registry.services:
                service_info = service_registry.get_service_info(service_name)
                if service_info:
                    services[service_name] = {
                        "status": service_info.status.value,
                        "health_score": service_info.health_score,
                        "last_check": service_info.last_health_check.isoformat() if service_info.last_health_check else None
                    }
            
            return HealthCheckResponse(
                status=overall_status,
                timestamp=datetime.now().isoformat(),
                version="1.0.0",
                components={
                    "operational_mode": operational_mode,
                    "service_details": services,
                    "statistics": service_stats
                }
            )
        else:
            # Fallback to basic health check
            rag_status = rag_service.health_check()
            cache_stats = document_processor.get_cache_stats()
            
            # Determine overall status
            critical_components = ['rag_pipeline', 'pdf_parser']
            overall_status = "healthy"
            
            for component in critical_components:
                if rag_status.get(component) != 'available':
                    overall_status = "degraded"
                    break
            
            return HealthCheckResponse(
                status=overall_status,
                timestamp=datetime.now().isoformat(),
                version="1.0.0",
                components={
                    **rag_status,
                    "document_cache": "available",
                    "cache_files": str(cache_stats['cached_files']),
                    "cache_size_mb": str(cache_stats['total_cache_size_mb']),
                    "note": "Using fallback health check - startup system not fully initialized"
                }
            )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service health check failed"
        )

@app.post("/hackrx/run", response_model=HackRXResponse)
async def process_hackrx_request(request: HackRXRequest, background_tasks: BackgroundTasks):
    """
    Main endpoint for processing HackRX requests using async task queue
    
    Processes a document from URL and answers questions using RAG with task queue system
    """
    start_time = time.time()
    
    try:
        logger.info(f"Processing HackRX request with {len(request.questions)} questions")
        logger.info(f"Document URL: {request.documents}")
        
        # Validate request and check for potential OOM risks
        if not request.questions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one question is required"
            )
        
        if len(request.questions) > 50:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Maximum 50 questions allowed per request to prevent memory issues"
            )
        
        # Check total payload size to prevent OOM
        total_question_length = sum(len(q) for q in request.questions)
        if total_question_length > 50000:  # 50KB total question text
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Total question text too large. Please reduce the length of your questions or split into multiple requests."
            )
        
        # Check individual question length
        for i, question in enumerate(request.questions, 1):
            if len(question) > 5000:  # 5KB per question
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Question {i} is too long ({len(question)} characters). Maximum 5000 characters per question."
                )
        
        # Check if task queue is available
        if not task_queue_manager:
            # Fallback to synchronous processing
            logger.warning("Task queue not available, using synchronous processing")
            return await _process_hackrx_sync(request, start_time)
        
        # Step 1: Submit document processing task
        logger.info("Step 1: Submitting document processing task")
        try:
            doc_task_id = await submit_document_processing_task(
                task_queue_manager,
                url=str(request.documents),
                options={"chunk_size": 1000, "chunk_overlap": 200},
                priority=TaskPriority.HIGH
            )
            
            # Wait for document processing to complete (with timeout)
            doc_result = await _wait_for_task_completion(doc_task_id, timeout=300)
            
            if not doc_result or getattr(doc_result.status, 'value', doc_result.status) != 'completed':
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Document processing failed or timed out"
                )
                
        except Exception as e:
            logger.error(f"Document processing task failed: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to process document: {str(e)}"
            )
        
        # Step 2: Submit query processing task
        logger.info("Step 2: Submitting query processing task")
        try:
            # Convert metadata filters to dictionary if provided
            metadata_filters = None
            if request.metadata_filters:
                metadata_filters = rag_service.create_metadata_filters(
                    policy_types=request.metadata_filters.policy_types,
                    date_range=request.metadata_filters.date_range,
                    coverage_range=request.metadata_filters.coverage_range,
                    regions=request.metadata_filters.regions,
                    customer_segments=request.metadata_filters.customer_segments,
                    tags=request.metadata_filters.tags
                )
                logger.info(f"Applied metadata filters: {metadata_filters}")
            
            query_task_id = await submit_query_processing_task(
                task_queue_manager,
                questions=request.questions,
                metadata_filter=metadata_filters or {},
                detailed=False,
                priority=TaskPriority.HIGH
            )
            
            # Wait for query processing to complete
            query_result = await _wait_for_task_completion(query_task_id, timeout=120)
            
            if not query_result or getattr(query_result.status, 'value', query_result.status) != 'completed':
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Query processing failed or timed out"
                )
                
            answers = query_result.result.get("responses", [])
            
        except Exception as e:
            logger.error(f"RAG processing task failed: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process questions: {str(e)}"
            )
        
        # Validate answers
        if len(answers) != len(request.questions):
            logger.warning(f"Answer count mismatch: {len(answers)} answers for {len(request.questions)} questions")
            # Pad with informative error messages if needed
            while len(answers) < len(request.questions):
                missing_index = len(answers) + 1
                answers.append(f"Unable to generate answer for question {missing_index}. This could be due to processing limitations, document complexity, or system resource constraints. Please try with a simpler question or smaller document.")
        
        processing_time = time.time() - start_time
        logger.info(f"HackRX request processed successfully in {processing_time:.2f}s")
        
        return HackRXResponse(answers=answers)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in HackRX processing: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your request"
        )

@app.post("/hackrx/run/detailed", response_model=DetailedHackRXResponse)
async def process_hackrx_request_detailed(request: HackRXRequest):
    """
    Detailed endpoint for processing HackRX requests with additional metadata
    """
    start_time = time.time()
    
    try:
        logger.info(f"Processing detailed HackRX request with {len(request.questions)} questions")
        
        # Validate request and check for potential OOM risks
        if not request.questions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one question is required"
            )
        
        if len(request.questions) > 50:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Maximum 50 questions allowed per request to prevent memory issues"
            )
        
        # Check total payload size to prevent OOM
        total_question_length = sum(len(q) for q in request.questions)
        if total_question_length > 50000:  # 50KB total question text
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Total question text too large. Please reduce the length of your questions or split into multiple requests."
            )
        
        # Check individual question length
        for i, question in enumerate(request.questions, 1):
            if len(question) > 5000:  # 5KB per question
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Question {i} is too long ({len(question)} characters). Maximum 5000 characters per question."
                )
        
        # Process document
        document_content, document_metadata = document_processor.process_document_from_url(
            str(request.documents)
        )
        
        # Process questions with detailed response and metadata filtering
        # Convert metadata filters to dictionary if provided
        metadata_filters = None
        if request.metadata_filters:
            metadata_filters = rag_service.create_metadata_filters(
                policy_types=request.metadata_filters.policy_types,
                date_range=request.metadata_filters.date_range,
                coverage_range=request.metadata_filters.coverage_range,
                regions=request.metadata_filters.regions,
                customer_segments=request.metadata_filters.customer_segments,
                tags=request.metadata_filters.tags
            )
            logger.info(f"Applied metadata filters to detailed request: {metadata_filters}")
        
        detailed_response = rag_service.process_questions_detailed(
            document_content=document_content,
            document_metadata=document_metadata,
            questions=request.questions,
            metadata_filters=metadata_filters
        )
        
        processing_time = time.time() - start_time
        
        # Create metadata summary for the test expectation
        metadata = {
            "processing_time": processing_time,
            "document_metadata": detailed_response.get('document_metadata'),
            "vectorization_stats": detailed_response.get('vectorization_stats'),
            "vector_db_stats": detailed_response.get('vector_db_stats'),
            "timestamp": datetime.now().isoformat()
        }
        
        return DetailedHackRXResponse(
            answers=detailed_response['answers'],
            confidence_scores=detailed_response.get('confidence_scores'),
            processing_time=processing_time,
            document_metadata=detailed_response.get('document_metadata'),
            citations=detailed_response.get('citations'),
            vectorization_stats=detailed_response.get('vectorization_stats'),
            vector_db_stats=detailed_response.get('vector_db_stats'),
            query_understanding_data=detailed_response.get('query_understanding_data'),
            metadata=metadata,
            timestamp=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in detailed HackRX processing: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your request"
        )

# Global variable to track startup time
startup_time = time.time()

@app.get("/stats", response_model=Dict[str, Any])
async def get_stats():
    """Get application statistics with startup system details"""
    try:
        current_time = time.time()
        uptime_seconds = current_time - startup_time
        
        # Get startup manager from app state if available
        startup_manager = getattr(app.state, 'startup_manager', None)
        
        stats = {
            "document_processor": document_processor.get_cache_stats(),
            "rag_service": rag_service.get_stats(),
            "uptime": uptime_seconds,
            "timestamp": datetime.now().isoformat()
        }
        
        if startup_manager:
            startup_summary = startup_manager.get_startup_summary()
            stats["startup_system"] = startup_summary
        
        return stats
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve statistics"
        )

@app.get("/system/startup-status", response_model=Dict[str, Any])
async def get_startup_status():
    """Get detailed startup system status"""
    try:
        # Get components from app state
        startup_manager = getattr(app.state, 'startup_manager', None)
        service_registry = getattr(app.state, 'service_registry', None)
        operational_mode_manager = getattr(app.state, 'operational_mode_manager', None)
        
        if not all([startup_manager, service_registry, operational_mode_manager]):
            return {
                "status": "startup_system_not_available",
                "message": "Robust startup system components not found in app state",
                "fallback_mode": True
            }
        
        # Get comprehensive status
        startup_summary = startup_manager.get_startup_summary()
        service_stats = service_registry.get_service_statistics()
        operational_mode = operational_mode_manager.current_mode.value
        
        # Get detailed service information
        services_detail = {}
        for service_name in service_registry.services:
            service_info = service_registry.get_service_info(service_name)
            if service_info:
                services_detail[service_name] = {
                    "status": service_info.status.value,
                    "criticality": service_info.criticality.value,
                    "health_score": service_info.health_score,
                    "failure_count": service_info.failure_count,
                    "last_health_check": service_info.last_health_check.isoformat() if service_info.last_health_check else None,
                    "dependencies": service_info.dependencies,
                    "metadata": service_info.metadata
                }
        
        # Get operational mode capabilities
        current_capabilities = operational_mode_manager.get_current_capabilities()
        
        return {
            "status": "operational",
            "startup_summary": startup_summary,
            "operational_mode": {
                "current": operational_mode,
                "capabilities": current_capabilities
            },
            "services": {
                "statistics": service_stats,
                "details": services_detail
            },
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting startup status: {e}")
        return {
            "status": "error",
            "message": f"Failed to get startup status: {str(e)}",
            "timestamp": datetime.now().isoformat()
        }

@app.post("/admin/cleanup")
async def cleanup_cache():
    """Admin endpoint to cleanup cache"""
    try:
        document_processor.cleanup_cache()
        return {"message": "Cache cleanup completed", "timestamp": datetime.now()}
    except Exception as e:
        logger.error(f"Cache cleanup failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Cache cleanup failed"
        )

@app.post("/admin/embedding-pipeline/trigger")
async def trigger_embedding_pipeline():
    """Admin endpoint to trigger the embedding pipeline for pre-loading knowledge base"""
    try:
        logger.info("Triggering embedding pipeline for knowledge base pre-loading")
        result = rag_service.trigger_embedding_pipeline()
        return {
            "message": "Embedding pipeline completed successfully",
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Embedding pipeline failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding pipeline failed: {str(e)}"
        )

@app.post("/admin/embedding-pipeline/update")
async def update_knowledge_base():
    """Admin endpoint to update knowledge base with new documents"""
    try:
        logger.info("Updating knowledge base with new documents")
        result = rag_service.update_knowledge_base()
        return {
            "message": "Knowledge base updated successfully",
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Knowledge base update failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge base update failed: {str(e)}"
        )

@app.get("/admin/embedding-pipeline/status")
async def get_embedding_pipeline_status():
    """Get status and statistics of the embedding pipeline"""
    try:
        status_info = rag_service.get_embedding_pipeline_status()
        return {
            "status": status_info,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to get embedding pipeline status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get embedding pipeline status: {str(e)}"
        )

# New endpoints for task management and monitoring

@app.get("/tasks/{task_id}/status")
async def get_task_status(task_id: str):
    """Get status of a specific task"""
    try:
        if not task_queue_manager:
            raise HTTPException(status_code=503, detail="Task queue not available")
        
        result = await task_queue_manager.get_task_result(task_id)
        if not result:
            raise HTTPException(status_code=404, detail="Task not found")
        
        return {
            "task_id": task_id,
            "status": getattr(result.status, 'value', result.status),
            "result": result.result,
            "error": result.error,
            "start_time": result.start_time.isoformat() if result.start_time else None,
            "end_time": result.end_time.isoformat() if result.end_time else None,
            "execution_time": result.execution_time,
            "retry_count": result.retry_count,
            "metadata": result.metadata
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting task status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/system/stats")
async def get_system_stats():
    """Get comprehensive system statistics"""
    try:
        stats = {
            "timestamp": datetime.now().isoformat(),
            "status": "healthy"
        }
        
        # Task queue stats
        if task_queue_manager:
            queue_stats = await task_queue_manager.get_stats()
            stats["task_queue"] = queue_stats
        else:
            stats["task_queue"] = {"status": "not_available"}
        
        # Connection pool stats
        try:
            pool_stats = await connection_pool_manager.get_stats()
            stats["connection_pools"] = pool_stats
        except Exception as e:
            stats["connection_pools"] = {"status": "error", "error": str(e)}
        
        # Vector database stats
        try:
            vector_stats = await vector_db_service.get_stats()
            stats["vector_database"] = vector_stats
        except Exception as e:
            stats["vector_database"] = {"status": "error", "error": str(e)}
        
        # RAG service stats
        try:
            rag_stats = rag_service.get_stats()
            stats["rag_service"] = rag_stats
        except Exception as e:
            stats["rag_service"] = {"status": "error", "error": str(e)}
        
        return stats
    
    except Exception as e:
        logger.error(f"Error getting system stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/tasks/submit/document-processing")
async def submit_document_processing(request: Dict[str, Any]):
    """Submit a document processing task"""
    try:
        if not task_queue_manager:
            raise HTTPException(status_code=503, detail="Task queue not available")
        
        url = request.get('url')
        file_path = request.get('file_path')
        options = request.get('options', {})
        priority_str = request.get('priority', 'normal')
        
        if not url and not file_path:
            raise HTTPException(status_code=400, detail="Either 'url' or 'file_path' must be provided")
        
        # Convert priority string to enum
        priority_map = {
            'low': TaskPriority.LOW,
            'normal': TaskPriority.NORMAL,
            'high': TaskPriority.HIGH,
            'critical': TaskPriority.CRITICAL
        }
        priority = priority_map.get(priority_str.lower(), TaskPriority.NORMAL)
        
        task_id = await submit_document_processing_task(
            task_queue_manager,
            url=url,
            file_path=file_path,
            options=options,
            priority=priority
        )
        
        return {
            "task_id": task_id,
            "status": "submitted",
            "priority": priority_str,
            "timestamp": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting document processing task: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/tasks/submit/query-processing")
async def submit_query_processing(request: Dict[str, Any]):
    """Submit a query processing task"""
    try:
        if not task_queue_manager:
            raise HTTPException(status_code=503, detail="Task queue not available")
        
        questions = request.get('questions', [])
        metadata_filter = request.get('metadata_filter', {})
        detailed = request.get('detailed', False)
        priority_str = request.get('priority', 'high')
        
        if not questions:
            raise HTTPException(status_code=400, detail="'questions' list cannot be empty")
        
        # Convert priority string to enum
        priority_map = {
            'low': TaskPriority.LOW,
            'normal': TaskPriority.NORMAL,
            'high': TaskPriority.HIGH,
            'critical': TaskPriority.CRITICAL
        }
        priority = priority_map.get(priority_str.lower(), TaskPriority.HIGH)
        
        task_id = await submit_query_processing_task(
            task_queue_manager,
            questions=questions,
            metadata_filter=metadata_filter,
            detailed=detailed,
            priority=priority
        )
        
        return {
            "task_id": task_id,
            "status": "submitted",
            "questions_count": len(questions),
            "detailed": detailed,
            "priority": priority_str,
            "timestamp": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting query processing task: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/system/maintenance/vector-db")
async def trigger_vector_db_maintenance(request: Dict[str, Any]):
    """Trigger vector database maintenance task"""
    try:
        if not task_queue_manager:
            raise HTTPException(status_code=503, detail="Task queue not available")
        
        maintenance_type = request.get('maintenance_type', 'optimize')
        priority_str = request.get('priority', 'low')
        
        valid_types = ['optimize', 'cleanup', 'reindex', 'backup']
        if maintenance_type not in valid_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid maintenance_type. Must be one of: {valid_types}"
            )
        
        # Convert priority string to enum
        priority_map = {
            'low': TaskPriority.LOW,
            'normal': TaskPriority.NORMAL,
            'high': TaskPriority.HIGH,
            'critical': TaskPriority.CRITICAL
        }
        priority = priority_map.get(priority_str.lower(), TaskPriority.LOW)
        
        task_id = await task_queue_manager.submit_task(
            task_type='vector_db_maintenance',
            payload=request,
            priority=priority,
            timeout=1800.0  # 30 minutes timeout
        )
        
        return {
            "task_id": task_id,
            "maintenance_type": maintenance_type,
            "status": "submitted",
            "priority": priority_str,
            "timestamp": datetime.now().isoformat()
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting maintenance task: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=config_manager.is_development(),
        log_level="info"
    )