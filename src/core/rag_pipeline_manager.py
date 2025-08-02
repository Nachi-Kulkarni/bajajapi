import threading
import time
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
import hashlib
from functools import lru_cache

# Import RAG components
from rag_system.pipeline.complete_rag_pipeline import CompleteRAGPipeline
from rag_system.embeddings.vector_database import FAISSVectorDatabase
from rag_system.embeddings.embedding_service import OllamaEmbeddingService

logger = logging.getLogger(__name__)

class DocumentCache:
    """In-memory document cache with LRU eviction and content hashing"""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache = {}
        self.access_times = {}
        self.content_hashes = set()
        self._lock = threading.Lock()
    
    def _generate_content_hash(self, content: str) -> str:
        """Generate MD5 hash of document content"""
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    def is_document_cached(self, content: str) -> bool:
        """Check if document content is already cached"""
        content_hash = self._generate_content_hash(content)
        with self._lock:
            return content_hash in self.content_hashes
    
    def add_document(self, content: str, metadata: Dict[str, Any]) -> str:
        """Add document to cache and return content hash"""
        content_hash = self._generate_content_hash(content)
        
        with self._lock:
            # Check if already cached
            if content_hash in self.content_hashes:
                logger.info(f"Document already cached: {content_hash[:8]}...")
                return content_hash
            
            # Evict oldest if cache is full
            if len(self.cache) >= self.max_size:
                self._evict_oldest()
            
            # Add to cache
            self.cache[content_hash] = {
                'content': content,
                'metadata': metadata,
                'cached_at': time.time()
            }
            self.access_times[content_hash] = time.time()
            self.content_hashes.add(content_hash)
            
            logger.info(f"Document cached: {content_hash[:8]}... (cache size: {len(self.cache)})")
            return content_hash
    
    def get_document(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """Retrieve document from cache"""
        with self._lock:
            if content_hash in self.cache:
                self.access_times[content_hash] = time.time()
                return self.cache[content_hash]
            return None
    
    def _evict_oldest(self):
        """Evict the least recently used document"""
        if not self.access_times:
            return
        
        oldest_hash = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        del self.cache[oldest_hash]
        del self.access_times[oldest_hash]
        self.content_hashes.discard(oldest_hash)
        logger.info(f"Evicted document from cache: {oldest_hash[:8]}...")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            return {
                'cache_size': len(self.cache),
                'max_size': self.max_size,
                'hit_rate': len(self.content_hashes) / max(1, len(self.cache)),
                'total_documents': len(self.content_hashes)
            }

class RAGPipelineManager:
    """Singleton manager for persistent RAG pipeline instances"""
    
    _instance = None
    _lock = threading.Lock()
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        # Prevent multiple initialization using class-level flag
        if RAGPipelineManager._initialized:
            return
            
        with self._lock:
            if RAGPipelineManager._initialized:
                return
                
            logger.info("Initializing RAG Pipeline Manager (Singleton)...")
            
            RAGPipelineManager._initialized = True
            
            # Core components
            self.pipeline = None
            self.vector_db = None
            self.embedding_service = None
            self.document_cache = DocumentCache(max_size=100)
            
            # Configuration
            self.documents_path = "parsed_outputs"
            self.vector_db_path = "storage/vector_db"
            
            # Thread safety
            self._pipeline_lock = threading.Lock()
            self._vectorization_lock = threading.Lock()
            
            # Statistics
            self.stats = {
                'requests_served': 0,
                'cache_hits': 0,
                'cache_misses': 0,
                'vectorizations_performed': 0,
                'pipeline_initializations': 0,
                'startup_time': None
            }
            
            # Initialize components
            self._initialize_components()
            
            logger.info("✅ RAG Pipeline Manager initialized successfully")
    
    async def initialize_async(self):
        """Async initialization for startup"""
        if RAGPipelineManager._initialized:
            logger.info("RAG Pipeline Manager already initialized")
            return
            
        try:
            with self._pipeline_lock:
                if not RAGPipelineManager._initialized:
                    # Perform any async initialization if needed
                    # For now, just verify components are ready
                    if self.pipeline is None or self.vector_db is None or self.embedding_service is None:
                        logger.warning("Some components not initialized, re-initializing...")
                        self._initialize_components()
                    
                    RAGPipelineManager._initialized = True
                    logger.info("RAG Pipeline Manager async initialization completed")
                    
        except Exception as e:
            logger.error(f"Failed to initialize RAG Pipeline Manager: {e}")
            raise
    
    def _initialize_components(self):
        """Initialize persistent RAG components once"""
        start_time = time.time()
        
        try:
            logger.info("Initializing persistent RAG components...")
            
            # Initialize embedding service
            self.embedding_service = OllamaEmbeddingService()
            logger.info("✅ Embedding service initialized")
            
            # Initialize persistent vector database
            self.vector_db = FAISSVectorDatabase(storage_path=self.vector_db_path)
            logger.info("✅ Vector database initialized")
            
            # Initialize complete RAG pipeline
            self.pipeline = CompleteRAGPipeline(
                documents_path=self.documents_path,
                vector_db_path=self.vector_db_path,
                enable_query_understanding=True
            )
            logger.info("✅ Complete RAG pipeline initialized")
            
            initialization_time = time.time() - start_time
            self.stats['startup_time'] = initialization_time
            self.stats['pipeline_initializations'] = 1
            
            logger.info(f"✅ All components initialized in {initialization_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG components: {e}")
            raise
    
    def process_document_and_questions(self, 
                                     document_content: str, 
                                     document_metadata: Dict[str, Any],
                                     questions: List[str],
                                     metadata_filters: Optional[Dict[str, Any]] = None) -> List[str]:
        """Process questions using persistent pipeline (eliminates per-request initialization)"""
        
        with self._pipeline_lock:
            self.stats['requests_served'] += 1
            
            try:
                # Check document cache first
                content_hash = self.document_cache._generate_content_hash(document_content)
                
                if self.document_cache.is_document_cached(document_content):
                    logger.info(f"Document found in cache: {content_hash[:8]}...")
                    self.stats['cache_hits'] += 1
                else:
                    logger.info(f"New document detected: {content_hash[:8]}...")
                    self.stats['cache_misses'] += 1
                    
                    # Add to cache and vectorize if new
                    self.document_cache.add_document(document_content, document_metadata)
                    self._vectorize_document_incremental(document_content, document_metadata)
                
                # Process questions using persistent pipeline
                answers = []
                for i, question in enumerate(questions, 1):
                    logger.info(f"Processing question {i}/{len(questions)} using persistent pipeline")
                    
                    try:
                        # Use the persistent pipeline directly (no re-initialization)
                        answer = self._process_single_question(question, metadata_filters)
                        answers.append(answer)
                        
                    except Exception as e:
                        logger.error(f"Error processing question {i}: {e}")
                        answers.append(f"Error processing question: {str(e)}")
                
                return answers
                
            except Exception as e:
                logger.error(f"Error in document processing: {e}")
                raise
    
    def _vectorize_document_incremental(self, content: str, metadata: Dict[str, Any]):
        """Add document to vector database incrementally (no full rebuild)"""
        
        with self._vectorization_lock:
            try:
                logger.info("Adding document to vector database incrementally...")
                
                # Generate embedding for the document
                embedding_result = self.embedding_service.get_single_embedding(content)
                
                if embedding_result is not None:
                    # Add to vector database without rebuilding entire index
                    self.vector_db.add_document(
                        text=content,
                        metadata=metadata,
                        embedding=embedding_result
                    )
                    
                    # Save the updated database
                    self.vector_db.save_database()
                    
                    self.stats['vectorizations_performed'] += 1
                    logger.info("✅ Document added to vector database incrementally")
                    
                else:
                    logger.warning("Failed to generate embedding for document")
                    
            except Exception as e:
                logger.error(f"Error in incremental vectorization: {e}")
                raise
    
    def _process_single_question(self, question: str, metadata_filters: Optional[Dict[str, Any]] = None) -> str:
        """Process a single question using the persistent pipeline"""
        
        try:
            # Use query understanding if available
            understanding_result = None
            if self.pipeline.enable_query_understanding and self.pipeline.query_understanding:
                understanding_result = self.pipeline.query_understanding.process_query(question)
            
            # Retrieve context using persistent components
            context_results = self.pipeline.retrieve_context(question, understanding_result)
            
            # Process context
            processed_context = self.pipeline.process_context(context_results)
            
            # Generate response
            response = self.pipeline.generate_response(question, processed_context)
            
            return response.get('answer', 'No answer generated')
            
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            return f"Error processing question: {str(e)}"
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        cache_stats = self.document_cache.get_stats()
        
        return {
            **self.stats,
            'cache_stats': cache_stats,
            'pipeline_status': 'initialized' if self.pipeline else 'not_initialized',
            'vector_db_status': 'initialized' if self.vector_db else 'not_initialized'
        }
    
    def health_check(self) -> Dict[str, str]:
        """Perform health check on all components"""
        status = {
            'pipeline_manager': 'healthy',
            'rag_pipeline': 'unknown',
            'vector_database': 'unknown',
            'embedding_service': 'unknown',
            'document_cache': 'unknown'
        }
        
        try:
            # Check pipeline
            if self.pipeline:
                status['rag_pipeline'] = 'healthy'
            else:
                status['rag_pipeline'] = 'not_initialized'
            
            # Check vector database
            if self.vector_db:
                status['vector_database'] = 'healthy'
            else:
                status['vector_database'] = 'not_initialized'
            
            # Check embedding service
            if self.embedding_service:
                status['embedding_service'] = 'healthy'
            else:
                status['embedding_service'] = 'not_initialized'
            
            # Check document cache
            cache_stats = self.document_cache.get_stats()
            if cache_stats['cache_size'] >= 0:
                status['document_cache'] = 'healthy'
            
        except Exception as e:
            logger.error(f"Health check error: {e}")
            status['pipeline_manager'] = 'error'
        
        return status
    
    def get_pipeline(self) -> CompleteRAGPipeline:
        """Get the persistent RAG pipeline instance"""
        if self.pipeline is None:
            raise RuntimeError("RAG pipeline not initialized")
        return self.pipeline
    
    def get_vector_db(self) -> FAISSVectorDatabase:
        """Get the persistent vector database instance"""
        if self.vector_db is None:
            raise RuntimeError("Vector database not initialized")
        return self.vector_db
    
    def get_embedding_service(self) -> OllamaEmbeddingService:
        """Get the persistent embedding service instance"""
        if self.embedding_service is None:
            raise RuntimeError("Embedding service not initialized")
        return self.embedding_service
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.vector_db:
                self.vector_db.save_database()
                logger.info("Vector database saved during cleanup")
        except Exception as e:
            logger.warning(f"Error during cleanup: {e}")

# Global function to get the singleton instance
def get_rag_pipeline_manager() -> RAGPipelineManager:
    """Get the singleton RAG pipeline manager instance"""
    return RAGPipelineManager()