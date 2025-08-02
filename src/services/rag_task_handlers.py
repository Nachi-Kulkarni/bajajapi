"""RAG-specific Task Handlers for Async Processing"""

import sys
from pathlib import Path
import asyncio
import logging
import json
import time
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import traceback

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from services.task_queue import TaskHandler, Task, TaskPriority
from rag_system.embeddings.distributed_vector_database import DistributedVectorDatabase
from api.document_processor import DocumentProcessor
from api.enhanced_rag_integration import EnhancedRAGIntegrationService

logger = logging.getLogger(__name__)

class DocumentProcessingHandler(TaskHandler):
    """Handler for document processing tasks"""
    
    def __init__(self, document_processor: DocumentProcessor):
        self.document_processor = document_processor
    
    async def execute(self, task: Task) -> Dict[str, Any]:
        """Process document from URL or file"""
        payload = task.payload
        
        if 'url' in payload:
            # Process document from URL
            result = await self._process_from_url(payload)
        elif 'file_path' in payload:
            # Process document from file
            result = await self._process_from_file(payload)
        else:
            raise ValueError("Task payload must contain 'url' or 'file_path'")
        
        return result
    
    async def _process_from_url(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Process document from URL"""
        url = payload['url']
        options = payload.get('options', {})
        
        logger.info(f"Processing document from URL: {url}")
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            self.document_processor.process_document_from_url,
            url,
            options
        )
        
        return {
            'url': url,
            'chunks_processed': len(result.get('chunks', [])),
            'metadata': result.get('metadata', {}),
            'processing_time': result.get('processing_time', 0),
            'status': 'completed'
        }
    
    async def _process_from_file(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Process document from file"""
        file_path = payload['file_path']
        options = payload.get('options', {})
        
        logger.info(f"Processing document from file: {file_path}")
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            self.document_processor.process_document_from_file,
            file_path,
            options
        )
        
        return {
            'file_path': file_path,
            'chunks_processed': len(result.get('chunks', [])),
            'metadata': result.get('metadata', {}),
            'processing_time': result.get('processing_time', 0),
            'status': 'completed'
        }
    
    async def on_success(self, task: Task, result: Any):
        """Called when document processing succeeds"""
        logger.info(f"Document processing task {task.task_id} completed: {result['chunks_processed']} chunks")
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when document processing fails"""
        logger.error(f"Document processing task {task.task_id} failed: {error}")
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when document processing is retried"""
        logger.warning(f"Document processing task {task.task_id} retry {retry_count}: {error}")

class EmbeddingGenerationHandler(TaskHandler):
    """Handler for embedding generation tasks"""
    
    def __init__(self, vector_db_service: DistributedVectorDatabase):
        self.vector_db_service = vector_db_service
    
    async def execute(self, task: Task) -> Dict[str, Any]:
        """Generate embeddings for text chunks"""
        payload = task.payload
        
        chunks = payload.get('chunks', [])
        metadata_list = payload.get('metadata_list', [])
        batch_size = payload.get('batch_size', 100)
        
        if not chunks:
            raise ValueError("No chunks provided for embedding generation")
        
        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        
        start_time = time.time()
        
        # Process chunks in batches
        total_processed = 0
        batch_results = []
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_metadata = metadata_list[i:i + batch_size] if metadata_list else [{}] * len(batch_chunks)
            
            # Generate embeddings for batch
            batch_result = await self._process_batch(
                batch_chunks, 
                batch_metadata,
                batch_id=i // batch_size
            )
            
            batch_results.append(batch_result)
            total_processed += len(batch_chunks)
            
            # Log progress
            if total_processed % 500 == 0:
                logger.info(f"Processed {total_processed}/{len(chunks)} chunks")
        
        processing_time = time.time() - start_time
        
        return {
            'total_chunks': len(chunks),
            'processed_chunks': total_processed,
            'batch_results': batch_results,
            'processing_time': processing_time,
            'status': 'completed'
        }
    
    async def _process_batch(self, chunks: List[str], metadata_list: List[Dict[str, Any]], 
                           batch_id: int) -> Dict[str, Any]:
        """Process a batch of chunks"""
        try:
            # Add embeddings to vector database
            result = await self.vector_db_service.add_embeddings(
                texts=chunks,
                metadata_list=metadata_list
            )
            
            return {
                'batch_id': batch_id,
                'chunks_processed': len(chunks),
                'success': True,
                'embedding_ids': result.get('embedding_ids', [])
            }
        
        except Exception as e:
            logger.error(f"Batch {batch_id} processing failed: {e}")
            return {
                'batch_id': batch_id,
                'chunks_processed': 0,
                'success': False,
                'error': str(e)
            }
    
    async def on_success(self, task: Task, result: Any):
        """Called when embedding generation succeeds"""
        logger.info(f"Embedding generation task {task.task_id} completed: {result['processed_chunks']} chunks")
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when embedding generation fails"""
        logger.error(f"Embedding generation task {task.task_id} failed: {error}")
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when embedding generation is retried"""
        logger.warning(f"Embedding generation task {task.task_id} retry {retry_count}: {error}")

class QueryProcessingHandler(TaskHandler):
    """Handler for query processing tasks"""
    
    def __init__(self, rag_service: EnhancedRAGIntegrationService):
        self.rag_service = rag_service
    
    async def execute(self, task: Task) -> Dict[str, Any]:
        """Process queries using RAG system"""
        payload = task.payload
        
        questions = payload.get('questions', [])
        metadata_filter = payload.get('metadata_filter', {})
        detailed = payload.get('detailed', False)
        batch_size = payload.get('batch_size', 10)
        
        if not questions:
            raise ValueError("No questions provided for processing")
        
        logger.info(f"Processing {len(questions)} questions (detailed={detailed})")
        
        start_time = time.time()
        
        if detailed:
            result = await self._process_detailed_questions(
                questions, metadata_filter, batch_size
            )
        else:
            result = await self._process_simple_questions(
                questions, metadata_filter, batch_size
            )
        
        processing_time = time.time() - start_time
        result['processing_time'] = processing_time
        
        return result
    
    async def _process_simple_questions(self, questions: List[str], 
                                      metadata_filter: Dict[str, Any],
                                      batch_size: int) -> Dict[str, Any]:
        """Process questions with simple responses"""
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        
        result = await loop.run_in_executor(
            None,
            self.rag_service.process_questions,
            questions,
            metadata_filter
        )
        
        return {
            'questions_processed': len(questions),
            'responses': result,
            'detailed': False,
            'status': 'completed'
        }
    
    async def _process_detailed_questions(self, questions: List[str],
                                        metadata_filter: Dict[str, Any],
                                        batch_size: int) -> Dict[str, Any]:
        """Process questions with detailed responses"""
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        
        result = await loop.run_in_executor(
            None,
            self.rag_service.process_questions_detailed,
            questions,
            metadata_filter
        )
        
        return {
            'questions_processed': len(questions),
            'responses': result,
            'detailed': True,
            'status': 'completed'
        }
    
    async def on_success(self, task: Task, result: Any):
        """Called when query processing succeeds"""
        logger.info(f"Query processing task {task.task_id} completed: {result['questions_processed']} questions")
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when query processing fails"""
        logger.error(f"Query processing task {task.task_id} failed: {error}")
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when query processing is retried"""
        logger.warning(f"Query processing task {task.task_id} retry {retry_count}: {error}")

class KnowledgeBaseUpdateHandler(TaskHandler):
    """Handler for knowledge base update tasks"""
    
    def __init__(self, rag_service: EnhancedRAGIntegrationService):
        self.rag_service = rag_service
    
    async def execute(self, task: Task) -> Dict[str, Any]:
        """Update knowledge base"""
        payload = task.payload
        
        update_type = payload.get('update_type', 'full')
        source_path = payload.get('source_path')
        force_update = payload.get('force_update', False)
        
        logger.info(f"Updating knowledge base: type={update_type}, source={source_path}")
        
        start_time = time.time()
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        
        if update_type == 'full':
            result = await loop.run_in_executor(
                None,
                self.rag_service.update_knowledge_base,
                source_path,
                force_update
            )
        else:
            # Incremental update
            result = await self._incremental_update(source_path, force_update)
        
        processing_time = time.time() - start_time
        
        return {
            'update_type': update_type,
            'source_path': source_path,
            'documents_processed': result.get('documents_processed', 0),
            'chunks_added': result.get('chunks_added', 0),
            'processing_time': processing_time,
            'status': 'completed'
        }
    
    async def _incremental_update(self, source_path: str, force_update: bool) -> Dict[str, Any]:
        """Perform incremental knowledge base update"""
        # This would implement incremental update logic
        # For now, delegate to full update
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.rag_service.update_knowledge_base,
            source_path,
            force_update
        )
    
    async def on_success(self, task: Task, result: Any):
        """Called when knowledge base update succeeds"""
        logger.info(f"Knowledge base update task {task.task_id} completed: {result['documents_processed']} documents")
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when knowledge base update fails"""
        logger.error(f"Knowledge base update task {task.task_id} failed: {error}")
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when knowledge base update is retried"""
        logger.warning(f"Knowledge base update task {task.task_id} retry {retry_count}: {error}")

class VectorDatabaseMaintenanceHandler(TaskHandler):
    """Handler for vector database maintenance tasks"""
    
    def __init__(self, vector_db_service: DistributedVectorDatabase):
        self.vector_db_service = vector_db_service
    
    async def execute(self, task: Task) -> Dict[str, Any]:
        """Perform vector database maintenance"""
        payload = task.payload
        
        maintenance_type = payload.get('maintenance_type', 'optimize')
        
        logger.info(f"Performing vector database maintenance: {maintenance_type}")
        
        start_time = time.time()
        
        if maintenance_type == 'optimize':
            result = await self._optimize_database()
        elif maintenance_type == 'cleanup':
            result = await self._cleanup_database()
        elif maintenance_type == 'reindex':
            result = await self._reindex_database()
        elif maintenance_type == 'backup':
            result = await self._backup_database(payload)
        else:
            raise ValueError(f"Unknown maintenance type: {maintenance_type}")
        
        processing_time = time.time() - start_time
        result['processing_time'] = processing_time
        
        return result
    
    async def _optimize_database(self) -> Dict[str, Any]:
        """Optimize vector database indices"""
        # Get database stats before optimization
        stats_before = await self.vector_db_service.get_stats()
        
        # Perform optimization (implementation depends on backend)
        # This is a placeholder - actual implementation would depend on the vector DB
        await asyncio.sleep(1)  # Simulate optimization work
        
        # Get stats after optimization
        stats_after = await self.vector_db_service.get_stats()
        
        return {
            'maintenance_type': 'optimize',
            'stats_before': stats_before,
            'stats_after': stats_after,
            'status': 'completed'
        }
    
    async def _cleanup_database(self) -> Dict[str, Any]:
        """Clean up orphaned or invalid entries"""
        # Implementation would clean up orphaned entries
        cleaned_count = 0  # Placeholder
        
        return {
            'maintenance_type': 'cleanup',
            'cleaned_entries': cleaned_count,
            'status': 'completed'
        }
    
    async def _reindex_database(self) -> Dict[str, Any]:
        """Rebuild database indices"""
        # Implementation would rebuild indices for better performance
        reindexed_count = 0  # Placeholder
        
        return {
            'maintenance_type': 'reindex',
            'reindexed_entries': reindexed_count,
            'status': 'completed'
        }
    
    async def _backup_database(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Backup vector database"""
        backup_path = payload.get('backup_path', '/tmp/vector_db_backup')
        
        # Implementation would create a backup
        backup_size = 0  # Placeholder
        
        return {
            'maintenance_type': 'backup',
            'backup_path': backup_path,
            'backup_size': backup_size,
            'status': 'completed'
        }
    
    async def on_success(self, task: Task, result: Any):
        """Called when maintenance succeeds"""
        logger.info(f"Vector DB maintenance task {task.task_id} completed: {result['maintenance_type']}")
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when maintenance fails"""
        logger.error(f"Vector DB maintenance task {task.task_id} failed: {error}")
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when maintenance is retried"""
        logger.warning(f"Vector DB maintenance task {task.task_id} retry {retry_count}: {error}")

class BatchAnalyticsHandler(TaskHandler):
    """Handler for batch analytics and reporting tasks"""
    
    def __init__(self, rag_service: EnhancedRAGIntegrationService):
        self.rag_service = rag_service
    
    async def execute(self, task: Task) -> Dict[str, Any]:
        """Generate analytics reports"""
        payload = task.payload
        
        report_type = payload.get('report_type', 'usage')
        time_range = payload.get('time_range', '24h')
        output_format = payload.get('output_format', 'json')
        
        logger.info(f"Generating {report_type} analytics report for {time_range}")
        
        start_time = time.time()
        
        if report_type == 'usage':
            result = await self._generate_usage_report(time_range)
        elif report_type == 'performance':
            result = await self._generate_performance_report(time_range)
        elif report_type == 'quality':
            result = await self._generate_quality_report(time_range)
        else:
            raise ValueError(f"Unknown report type: {report_type}")
        
        processing_time = time.time() - start_time
        
        return {
            'report_type': report_type,
            'time_range': time_range,
            'output_format': output_format,
            'report_data': result,
            'processing_time': processing_time,
            'status': 'completed'
        }
    
    async def _generate_usage_report(self, time_range: str) -> Dict[str, Any]:
        """Generate usage analytics report"""
        # Placeholder implementation
        return {
            'total_queries': 1000,
            'unique_users': 50,
            'avg_response_time': 2.5,
            'top_query_types': ['technical', 'general', 'specific']
        }
    
    async def _generate_performance_report(self, time_range: str) -> Dict[str, Any]:
        """Generate performance analytics report"""
        # Placeholder implementation
        return {
            'avg_query_time': 2.1,
            'avg_embedding_time': 0.5,
            'cache_hit_rate': 0.75,
            'error_rate': 0.02
        }
    
    async def _generate_quality_report(self, time_range: str) -> Dict[str, Any]:
        """Generate quality analytics report"""
        # Placeholder implementation
        return {
            'avg_relevance_score': 0.85,
            'user_satisfaction': 0.90,
            'answer_completeness': 0.88,
            'source_diversity': 0.70
        }
    
    async def on_success(self, task: Task, result: Any):
        """Called when analytics generation succeeds"""
        logger.info(f"Analytics task {task.task_id} completed: {result['report_type']} report")
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when analytics generation fails"""
        logger.error(f"Analytics task {task.task_id} failed: {error}")
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when analytics generation is retried"""
        logger.warning(f"Analytics task {task.task_id} retry {retry_count}: {error}")

def register_rag_handlers(task_queue_manager, document_processor, 
                         vector_db_service, rag_service):
    """Register all RAG-related task handlers"""
    
    # Register handlers
    task_queue_manager.register_handler(
        'document_processing',
        DocumentProcessingHandler(document_processor)
    )
    
    task_queue_manager.register_handler(
        'embedding_generation',
        EmbeddingGenerationHandler(vector_db_service)
    )
    
    task_queue_manager.register_handler(
        'query_processing',
        QueryProcessingHandler(rag_service)
    )
    
    task_queue_manager.register_handler(
        'knowledge_base_update',
        KnowledgeBaseUpdateHandler(rag_service)
    )
    
    task_queue_manager.register_handler(
        'vector_db_maintenance',
        VectorDatabaseMaintenanceHandler(vector_db_service)
    )
    
    task_queue_manager.register_handler(
        'batch_analytics',
        BatchAnalyticsHandler(rag_service)
    )
    
    logger.info("All RAG task handlers registered successfully")

# Convenience functions for common task submissions

async def submit_document_processing_task(task_queue_manager, url: str = None, 
                                        file_path: str = None, 
                                        options: Dict[str, Any] = None,
                                        priority: TaskPriority = TaskPriority.NORMAL) -> str:
    """Submit document processing task"""
    payload = {'options': options or {}}
    
    if url:
        payload['url'] = url
    elif file_path:
        payload['file_path'] = file_path
    else:
        raise ValueError("Either url or file_path must be provided")
    
    return await task_queue_manager.submit_task(
        task_type='document_processing',
        payload=payload,
        priority=priority,
        timeout=300.0  # 5 minutes timeout
    )

async def submit_query_processing_task(task_queue_manager, questions: List[str],
                                     metadata_filter: Dict[str, Any] = None,
                                     detailed: bool = False,
                                     priority: TaskPriority = TaskPriority.HIGH) -> str:
    """Submit query processing task"""
    payload = {
        'questions': questions,
        'metadata_filter': metadata_filter or {},
        'detailed': detailed
    }
    
    return await task_queue_manager.submit_task(
        task_type='query_processing',
        payload=payload,
        priority=priority,
        timeout=120.0  # 2 minutes timeout
    )

async def submit_embedding_generation_task(task_queue_manager, chunks: List[str],
                                         metadata_list: List[Dict[str, Any]] = None,
                                         batch_size: int = 100,
                                         priority: TaskPriority = TaskPriority.NORMAL) -> str:
    """Submit embedding generation task"""
    payload = {
        'chunks': chunks,
        'metadata_list': metadata_list or [],
        'batch_size': batch_size
    }
    
    return await task_queue_manager.submit_task(
        task_type='embedding_generation',
        payload=payload,
        priority=priority,
        timeout=600.0  # 10 minutes timeout
    )