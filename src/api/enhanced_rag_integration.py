"""Enhanced RAG integration layer for API with proper vectorization support"""

import os
import sys
import tempfile
import shutil
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import time
import numpy as np
import json

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from rag_system.pipeline.complete_rag_pipeline import CompleteRAGPipeline
from rag_system.embeddings.embedding_service import OllamaEmbeddingService, EmbeddingResult
from rag_system.embeddings.vector_database import FAISSVectorDatabase
from rag_system.pipeline.document_loader import MarkdownDocumentLoader
from rag_system.pipeline.embedding_pipeline import EmbeddingPipeline
from src.models.database_utils import db_service

# Import metadata components
from rag_system.metadata.metadata_schema import MetadataValidator, MetadataFilter, InsuranceMetadataSchema
from rag_system.pipeline.metadata_extractor import InsuranceMetadataExtractor
from rag_system.pipeline.metadata_aware_filtering import MetadataAwareFiltering

# Import the singleton RAG pipeline manager
from core.rag_pipeline_manager import get_rag_pipeline_manager

logger = logging.getLogger(__name__)

class EnhancedRAGIntegrationService:
    """Enhanced service to integrate API with RAG pipeline including proper vectorization"""
    
    def __init__(self, 
                 temp_documents_dir: str = "temp_documents",
                 vector_db_path: str = "storage/vector_db",
                 use_persistent_storage: bool = False,
                 enable_dynamic_vectorization: bool = True):
        """
        Initialize enhanced RAG integration service
        
        Args:
            temp_documents_dir: Directory for temporary document storage
            vector_db_path: Path to vector database
            use_persistent_storage: Whether to use persistent storage for documents
            enable_dynamic_vectorization: Whether to vectorize new documents on-the-fly
        """
        self.temp_documents_dir = Path(temp_documents_dir)
        self.temp_documents_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_path = vector_db_path
        self.use_persistent_storage = use_persistent_storage
        self.enable_dynamic_vectorization = enable_dynamic_vectorization
        
        # Get singleton pipeline manager (initialized once per application)
        self.pipeline_manager = get_rag_pipeline_manager()
        
        # Initialize core components
        self.embedding_service = None
        self.vector_db = None
        self.document_loader = None
        self.pipeline = None
        self.embedding_pipeline = None
        
        # Initialize metadata components
        self.metadata_extractor = InsuranceMetadataExtractor()
        self.metadata_validator = MetadataValidator()
        self.metadata_filter = MetadataFilter()
        self.metadata_aware_filtering = None  # Will be initialized after vector_db
        
        # Initialize components lazily
        self._initialize_components()
        
        logger.info("Enhanced RAG Integration Service initialized with singleton pipeline manager")
        logger.info(f"Pipeline manager status: {self.pipeline_manager.health_check()}")
    
    async def initialize(self):
        """Initialize the service and ensure RAG pipeline manager is ready"""
        try:
            # Ensure the singleton pipeline manager is properly initialized
            await self.pipeline_manager.initialize_async()
            logger.info("RAG pipeline manager initialized successfully")
            
            # Verify pipeline health
            health_status = self.pipeline_manager.health_check()
            if health_status.get('status') != 'healthy':
                logger.warning(f"Pipeline manager health check failed: {health_status}")
            
            logger.info("Enhanced RAG Integration Service startup initialization completed")
            
        except Exception as e:
            logger.error(f"Failed to initialize Enhanced RAG Integration Service: {e}")
            raise
    
    def _initialize_components(self):
        """Initialize embedding and vector database components"""
        try:
            # Initialize embedding service
            self.embedding_service = OllamaEmbeddingService()
            logger.info("Embedding service initialized")
            
            # Initialize vector database
            self.vector_db = FAISSVectorDatabase(storage_path=self.vector_db_path)
            logger.info("Vector database initialized")
            
            # Initialize metadata-aware filtering after vector database
            self.metadata_aware_filtering = MetadataAwareFiltering(
                vector_db=self.vector_db
            )
            logger.info("Metadata-aware filtering initialized")
            
            # Initialize document loader
            self.document_loader = MarkdownDocumentLoader()
            logger.info("Document loader initialized")
            
            # Initialize embedding pipeline
            self.embedding_pipeline = EmbeddingPipeline(
                documents_path="parsed_outputs",
                vector_db_path=self.vector_db_path
            )
            logger.info("Embedding pipeline initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def _initialize_pipeline(self, documents_path: str) -> 'CompleteRAGPipeline':
        """Initialize RAG pipeline with documents"""
        try:
            from rag_system.pipeline.complete_rag_pipeline import CompleteRAGPipeline
            
            logger.info(f"Initializing RAG pipeline with documents: {documents_path}")
            
            # Create pipeline with existing vector database
            pipeline = CompleteRAGPipeline(
                documents_path=documents_path,
                vector_db_path=self.vector_db_path,
                relevance_threshold=0.1,
                max_context_length=3000,
                top_k_retrieval=15,
                top_k_final=5,
                enable_query_understanding=True
            )
            
            # Replace the pipeline's vector database with our enhanced one
            pipeline.vector_db = self.vector_db
            
            logger.info("RAG pipeline initialized successfully with enhanced vector database")
            return pipeline
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise
    
    def _create_temporary_document(self, content: str, metadata: Dict[str, Any]) -> Path:
        """Create temporary markdown document from parsed content"""
        # Generate unique filename
        timestamp = int(time.time())
        doc_name = f"temp_document_{timestamp}.md"
        doc_path = self.temp_documents_dir / doc_name
        
        # Create markdown content with metadata header
        markdown_content = f"""# Document: {metadata.get('title', 'Uploaded Document')}

**Source:** {metadata.get('source_url', 'Unknown')}
**Pages:** {metadata.get('total_pages', 'Unknown')}
**File Size:** {metadata.get('file_size', 'Unknown')} bytes
**Processing Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}

---

{content}
"""
        
        # Write to file
        with open(doc_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        logger.info(f"Created temporary document: {doc_path}")
        return doc_path
    
    def _vectorize_document(self, doc_path: Path, metadata: Dict[str, Any]) -> int:
        """Vectorize a single document and add to vector database with enhanced metadata extraction"""
        if not self.enable_dynamic_vectorization:
            logger.info("Dynamic vectorization disabled, skipping")
            return 0
        
        try:
            logger.info(f"Starting vectorization for document: {doc_path}")
            logger.info(f"Document exists: {doc_path.exists()}")
            logger.info(f"Document size: {doc_path.stat().st_size if doc_path.exists() else 'N/A'} bytes")
            
            # Read document content for metadata storage
            with open(doc_path, 'r', encoding='utf-8') as f:
                document_content = f.read()
            
            # Store document metadata in PostgreSQL
            try:
                doc_id = db_service.add_document_metadata(
                    filename=doc_path.name,
                    file_path=str(doc_path),
                    file_size=doc_path.stat().st_size,
                    content=document_content,
                    document_type=metadata.get('document_type', 'uploaded_pdf'),
                    chunk_count=0,  # Will be updated after chunking
                    embedding_model=self.embedding_service.model_name if hasattr(self.embedding_service, 'model_name') else 'dengcao/Qwen3-Embedding-0.6B:Q8_0',
                    metadata=metadata
                )
                logger.info(f"Stored document metadata in PostgreSQL with ID: {doc_id}")
            except Exception as e:
                logger.warning(f"Failed to store document metadata in PostgreSQL: {e}")
                doc_id = None
            
            # Load the document using the document loader
            temp_loader = MarkdownDocumentLoader(str(doc_path.parent))
            logger.info(f"Loading documents from directory: {doc_path.parent}")
            all_documents = temp_loader.load_all_documents()
            logger.info(f"Total documents loaded: {len(all_documents)}")
            
            # Filter to only the document we want
            documents = [doc for doc in all_documents if doc.filename == doc_path.name]
            logger.info(f"Documents matching filename '{doc_path.name}': {len(documents)}")
            if not documents:
                logger.warning(f"No documents loaded from {doc_path}")
                logger.warning(f"Available documents: {[doc.filename for doc in all_documents]}")
                return 0
            
            doc = documents[0]
            chunks = doc.chunks
            logger.info(f"Document loaded successfully: {len(chunks)} chunks found")
            
            # Extract enhanced metadata from document content
            full_content = ' '.join([chunk.content for chunk in chunks])
            extracted_metadata = self.metadata_extractor.extract_metadata(full_content)
            logger.info(f"Extracted metadata: {extracted_metadata}")
            
            # Validate and normalize metadata
            combined_metadata = {**metadata, **extracted_metadata}
            # Add required fields for InsuranceMetadataSchema validation with fallbacks
            combined_metadata['filename'] = getattr(doc, 'filename', doc_path.name)
            if 'document_id' not in combined_metadata:
                combined_metadata['document_id'] = getattr(doc, 'document_id', f"doc_{int(time.time())}_{doc_path.stem}")
            # Ensure policy_type is set with a default value
            if 'policy_type' not in combined_metadata:
                combined_metadata['policy_type'] = 'unknown'
            validated_metadata_obj = self.metadata_validator.validate_metadata(combined_metadata)
            # Convert Pydantic model to dictionary for easier access
            validated_metadata = validated_metadata_obj.model_dump() if hasattr(validated_metadata_obj, 'model_dump') else validated_metadata_obj.dict()
            logger.info(f"Validated metadata: {validated_metadata}")
            
            # Update chunk count in PostgreSQL
            if doc_id:
                try:
                    from models.database import DocumentMetadata
                    # Update the document metadata with actual chunk count
                    with db_service.get_db_session() as session:
                        doc_metadata = session.query(DocumentMetadata).filter_by(id=doc_id).first()
                        if doc_metadata:
                            doc_metadata.chunk_count = len(chunks)
                    logger.info(f"Updated chunk count to {len(chunks)} for document {doc_id}")
                except Exception as e:
                    logger.warning(f"Failed to update chunk count: {e}")
            
            # Convert DocumentChunk objects to format expected by embedding service with enhanced metadata
            chunk_dicts = []
            for chunk in chunks:
                # Merge document-level metadata with chunk metadata and validated metadata
                merged_metadata = chunk.metadata.copy()
                merged_metadata.update({
                    'document_name': doc.filename,
                    'policy_type': validated_metadata.get('policy_type', metadata.get('policy_type', 'uploaded_document')),
                    'document_metadata': validated_metadata,
                    'is_temporary': True,
                    'upload_timestamp': time.time()
                })
                
                # Create dictionary format expected by embedding service
                chunk_dict = {
                    'content': chunk.content,
                    'metadata': merged_metadata,
                    'chunk_id': f"{doc.filename}_{chunk.chunk_id}"
                }
                chunk_dicts.append(chunk_dict)
            
            logger.info(f"Extracted {len(chunk_dicts)} chunks from document with enhanced metadata")
            
            # Generate embeddings
            logger.info("Generating embeddings for document chunks...")
            embedding_results = self.embedding_service.embed_document_chunks(chunk_dicts)
            
            if not embedding_results:
                logger.warning("No embeddings generated")
                return 0
            
            logger.info(f"Generated {len(embedding_results)} embeddings")
            
            # Add embeddings to vector database
            logger.info("Adding embeddings to vector database...")
            stored_count = self.vector_db.add_embeddings(embedding_results)
            
            logger.info(f"Successfully vectorized document: {stored_count} embeddings added")
            return stored_count
            
        except Exception as e:
            logger.error(f"Failed to vectorize document {doc_path}: {e}")
            return 0
    
    def _cleanup_temporary_documents(self, doc_path: Path):
        """Clean up temporary documents"""
        if not self.use_persistent_storage:
            try:
                if doc_path.exists():
                    doc_path.unlink()
                    logger.info(f"Cleaned up temporary document: {doc_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up {doc_path}: {e}")
    
    def process_questions(self, 
                         document_content: str, 
                         document_metadata: Dict[str, Any],
                         questions: List[str],
                         metadata_filters: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Process questions using singleton pipeline manager (eliminates per-request initialization)
        
        Args:
            document_content: Parsed document content
            document_metadata: Document metadata
            questions: List of questions to answer
            metadata_filters: Optional metadata filters for enhanced retrieval
            
        Returns:
            List of answers
        """
        try:
            logger.info(f"Processing {len(questions)} questions using persistent pipeline manager")
            
            # Use singleton pipeline manager - no temporary files, no re-initialization
            answers = self.pipeline_manager.process_document_and_questions(
                document_content=document_content,
                document_metadata=document_metadata,
                questions=questions,
                metadata_filters=metadata_filters
            )
            
            logger.info(f"✅ Successfully processed {len(questions)} questions using persistent pipeline")
            return answers
            
        except Exception as e:
            logger.error(f"Error processing questions with singleton pipeline: {e}")
            # Fallback to legacy processing if singleton fails
            return self._fallback_process_questions(document_content, document_metadata, questions, metadata_filters)
    
    def _fallback_process_questions(self, 
                                  document_content: str, 
                                  document_metadata: Dict[str, Any],
                                  questions: List[str],
                                  metadata_filters: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Fallback processing method using legacy approach (for emergency use only)
        """
        logger.warning("Using fallback processing method - this should not happen in production")
        
        doc_path = None
        temp_pipeline = None
        
        try:
            # Legacy approach with temporary files
            doc_path = self._create_temporary_document(document_content, document_metadata)
            
            if self.enable_dynamic_vectorization:
                vectorized_count = self._vectorize_document(doc_path, document_metadata)
                if vectorized_count > 0:
                    self.vector_db.save_database()
            
            temp_pipeline = self._initialize_pipeline(str(self.temp_documents_dir))
            
            answers = []
            for i, question in enumerate(questions, 1):
                try:
                    if metadata_filters and self.metadata_aware_filtering:
                        filter_query = self.metadata_filter.create_filter_query(**metadata_filters)
                        filtered_results = self.metadata_aware_filtering.filter_and_rerank(
                            query=question,
                            top_k=10,
                            metadata_filter=filter_query
                        )
                        
                        if filtered_results:
                            # Use filtered results as context for the pipeline
                            context = '\n\n'.join([result['content'] for result in filtered_results[:5]])
                            enhanced_question = f"Context: {context}\n\nQuestion: {question}"
                            response = temp_pipeline.query(enhanced_question)
                        else:
                            logger.warning("No results found with metadata filters, using standard query")
                            response = temp_pipeline.query(question)
                    else:
                        # Standard query without metadata filtering
                        response = temp_pipeline.query(question)
                    
                    # Extract answer
                    answer = response.answer if hasattr(response, 'answer') else str(response)
                    
                    # Clean up answer
                    answer = ' '.join(answer.split())
                    
                    answers.append(answer)
                    
                    # Calculate processing time for this question
                    question_processing_time = int((time.time() - question_start_time) * 1000)
                    
                    # Store query history in PostgreSQL
                    try:
                        context_docs = []
                        similarity_scores = []
                        if hasattr(response, 'citations') and response.citations:
                            context_docs = [citation.get('document_id', 'unknown') for citation in response.citations]
                        if hasattr(response, 'similarity_scores'):
                            similarity_scores = response.similarity_scores
                        
                        db_service.add_query_history(
                            query_text=question,
                            response_text=answer,
                            context_documents=context_docs,
                            embedding_model=self.embedding_service.model_name if hasattr(self.embedding_service, 'model_name') else 'dengcao/Qwen3-Embedding-0.6B:Q8_0',
                            llm_model='deepseek/deepseek-chat-v3-0324:free',  # From config
                            processing_time_ms=question_processing_time,
                            similarity_scores=similarity_scores
                        )
                        logger.info(f"Stored query history for question {i}")
                    except Exception as e:
                        logger.warning(f"Failed to store query history for question {i}: {e}")
                    
                    logger.info(f"Question {i} processed successfully. Answer length: {len(answer)} chars")
                    
                except Exception as e:
                    logger.error(f"Failed to process question {i}: {e}")
                    error_category = self._categorize_processing_error(e)
                    error_answer = f"Unable to process this question due to a {error_category['type']}: {error_category['message']}. Please try rephrasing your question or check if the document contains the relevant information."
                    answers.append(error_answer)
                    
                    # Store error in query history
                    try:
                        question_processing_time = int((time.time() - question_start_time) * 1000)
                        db_service.add_query_history(
                            query_text=question,
                            response_text=error_answer,
                            context_documents=[],
                            embedding_model=self.embedding_service.model_name if hasattr(self.embedding_service, 'model_name') else 'dengcao/Qwen3-Embedding-0.6B:Q8_0',
                            llm_model='deepseek/deepseek-chat-v3-0324:free',
                            processing_time_ms=question_processing_time,
                            similarity_scores=[]
                        )
                    except Exception as db_e:
                        logger.warning(f"Failed to store error query history: {db_e}")
            
            # Update vector store metadata
            try:
                db_service.update_vector_store_metadata(
                    store_type='faiss',
                    index_name='main_index',
                    dimension=self.vector_db.dimension if hasattr(self.vector_db, 'dimension') else 1024,
                    total_vectors=self.vector_db.get_vector_count() if hasattr(self.vector_db, 'get_vector_count') else vectorized_count,
                    config={'persistent_storage': self.use_persistent_storage, 'dynamic_vectorization': self.enable_dynamic_vectorization},
                    file_path=self.vector_db_path
                )
                logger.info("Updated vector store metadata in PostgreSQL")
            except Exception as e:
                logger.warning(f"Failed to update vector store metadata: {e}")
            
            logger.info(f"Successfully processed {len(answers)} questions with {vectorized_count} vectorized chunks")
            return answers
            
        except Exception as e:
            logger.error(f"Failed to process questions: {e}")
            raise
        
        finally:
            # Cleanup
            if doc_path:
                self._cleanup_temporary_documents(doc_path)
    
    def create_metadata_filters(self, 
                              policy_types: Optional[List[str]] = None,
                              date_range: Optional[Dict[str, str]] = None,
                              coverage_range: Optional[Dict[str, float]] = None,
                              regions: Optional[List[str]] = None,
                              customer_segments: Optional[List[str]] = None,
                              tags: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Create metadata filters from API parameters
        
        Args:
            policy_types: List of policy types to filter by
            date_range: Date range with 'start' and 'end' keys
            coverage_range: Coverage range with 'min' and 'max' keys
            regions: List of regions to filter by
            customer_segments: List of customer segments to filter by
            tags: List of tags to filter by
            
        Returns:
            Dictionary of metadata filters
        """
        filters = {}
        
        if policy_types:
            filters['policy_types'] = policy_types
        
        if date_range:
            filters['date_range'] = date_range
        
        if coverage_range:
            filters['coverage_range'] = coverage_range
        
        if regions:
            filters['regions'] = regions
        
        if customer_segments:
            filters['customer_segments'] = customer_segments
        
        if tags:
            filters['tags'] = tags
        
        return filters
    
    def process_questions_detailed(self, 
                                 document_content: str, 
                                 document_metadata: Dict[str, Any],
                                 questions: List[str],
                                 metadata_filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Process questions with detailed response including vectorization and metadata filtering
        
        Args:
            document_content: Parsed document content
            document_metadata: Document metadata
            questions: List of questions to answer
            metadata_filters: Optional metadata filters for enhanced retrieval
            
        Returns:
            Detailed response with answers, confidence scores, citations, vectorization info, etc.
        """
        doc_path = None
        temp_pipeline = None
        start_time = time.time()
        vectorization_stats = {
            'enabled': self.enable_dynamic_vectorization,
            'embeddings_added': 0,
            'vectorization_time': 0,
            'success': False
        }
        
        try:
            # Step 1: Create temporary document
            doc_path = self._create_temporary_document(document_content, document_metadata)
            
            # Step 2: Vectorize the document with timing
            if self.enable_dynamic_vectorization:
                vectorization_start = time.time()
                logger.info("Vectorizing uploaded document...")
                
                vectorized_count = self._vectorize_document(doc_path, document_metadata)
                vectorization_stats['embeddings_added'] = vectorized_count
                vectorization_stats['vectorization_time'] = time.time() - vectorization_start
                
                if vectorized_count > 0:
                    vectorization_stats['success'] = True
                    logger.info(f"Successfully vectorized document: {vectorized_count} embeddings")
                    # Save the updated vector database
                    self.vector_db.save_database()
                else:
                    logger.warning("Document vectorization failed")
            
            # Step 3: Use singleton pipeline manager instead of per-request initialization
            temp_pipeline = self.pipeline_manager.get_pipeline()
            
            # Step 4: Process questions
            answers = []
            confidence_scores = []
            all_citations = []
            query_understanding_data = []
            
            for i, question in enumerate(questions, 1):
                logger.info(f"Processing question {i}/{len(questions)}: {question[:100]}...")
                
                try:
                    # Query the pipeline
                    response = temp_pipeline.query(question)
                    
                    # Extract detailed information
                    answer = response.answer if hasattr(response, 'answer') else str(response)
                    confidence = response.confidence if hasattr(response, 'confidence') else 0.5
                    citations = response.citations if hasattr(response, 'citations') else []
                    
                    # Extract query understanding metadata
                    query_understanding = {
                        'detected_language': response.detected_language if hasattr(response, 'detected_language') else None,
                        'extracted_entities': response.extracted_entities if hasattr(response, 'extracted_entities') else None,
                        'expanded_query_terms': response.expanded_query_terms if hasattr(response, 'expanded_query_terms') else None,
                        'query_understanding_data': response.query_understanding if hasattr(response, 'query_understanding') else None
                    }
                    
                    # Clean up answer
                    answer = ' '.join(answer.split())
                    
                    answers.append(answer)
                    confidence_scores.append(confidence)
                    all_citations.extend(citations)
                    query_understanding_data.append(query_understanding)
                    
                except Exception as e:
                    logger.error(f"Failed to process question {i}: {e}")
                    error_category = self._categorize_processing_error(e)
                    answers.append(f"Unable to process this question due to a {error_category['type']}: {error_category['message']}. Please try rephrasing your question or check if the document contains the relevant information.")
                    confidence_scores.append(0.0)
            
            processing_time = time.time() - start_time
            
            return {
                'answers': answers,
                'confidence_scores': confidence_scores,
                'processing_time': processing_time,
                'document_metadata': document_metadata,
                'citations': all_citations,
                'query_understanding_data': query_understanding_data,
                'vectorization_stats': vectorization_stats,  # NEW: Vectorization information
                'vector_db_stats': self.vector_db.get_stats() if self.vector_db else {},
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
        except Exception as e:
            logger.error(f"Failed to process questions with details: {e}")
            raise
        
        finally:
            # Cleanup
            if doc_path:
                self._cleanup_temporary_documents(doc_path)
    
    def trigger_embedding_pipeline(self) -> Dict[str, Any]:
        """
        Trigger the embedding pipeline to process all documents in parsed_outputs
        and populate the FAISS database
        """
        try:
            logger.info("Starting embedding pipeline execution")
            
            # Process all documents through the embedding pipeline
            results = self.embedding_pipeline.process_documents()
            
            # Get pipeline statistics
            stats = self.embedding_pipeline.get_pipeline_stats()
            
            logger.info(f"Embedding pipeline completed: {results['documents_loaded']} documents, {results['chunks_processed']} chunks")
            
            return {
                "success": True,
                "processing_results": results,
                "pipeline_stats": stats,
                "message": "Embedding pipeline executed successfully"
            }
            
        except Exception as e:
            logger.error(f"Embedding pipeline execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "Embedding pipeline execution failed"
            }
    
    def update_knowledge_base(self) -> Dict[str, Any]:
        """
        Update the knowledge base by re-processing documents and updating embeddings
        """
        try:
            logger.info("Starting knowledge base update")
            
            # Clear existing vector database to ensure fresh update
            if self.vector_db:
                logger.info("Clearing existing vector database")
                self.vector_db.clear_database()
            
            # Re-initialize embedding pipeline
            self.embedding_pipeline = EmbeddingPipeline(
                documents_path="parsed_outputs",
                vector_db_path=self.vector_db_path
            )
            
            # Process all documents
            results = self.embedding_pipeline.process_documents()
            
            # Get updated statistics
            stats = self.embedding_pipeline.get_pipeline_stats()
            
            logger.info(f"Knowledge base updated: {results['documents_loaded']} documents, {results['chunks_processed']} chunks")
            
            return {
                "success": True,
                "processing_results": results,
                "pipeline_stats": stats,
                "message": "Knowledge base updated successfully"
            }
            
        except Exception as e:
            logger.error(f"Knowledge base update failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "Knowledge base update failed"
            }
    
    def get_embedding_pipeline_status(self) -> Dict[str, Any]:
        """
        Get current status and statistics of the embedding pipeline
        """
        try:
            if not self.embedding_pipeline:
                return {
                    "initialized": False,
                    "message": "Embedding pipeline not initialized"
                }
            
            # Get comprehensive statistics
            pipeline_stats = self.embedding_pipeline.get_pipeline_stats()
            vector_db_stats = self.vector_db.get_stats() if self.vector_db else {}
            
            return {
                "initialized": True,
                "pipeline_stats": pipeline_stats,
                "vector_db_stats": vector_db_stats,
                "documents_path": "parsed_outputs",
                "vector_db_path": self.vector_db_path,
                "dynamic_vectorization_enabled": self.enable_dynamic_vectorization,
                "persistent_storage_enabled": self.use_persistent_storage
            }
            
        except Exception as e:
            logger.error(f"Failed to get embedding pipeline status: {e}")
            return {
                "initialized": False,
                "error": str(e),
                "message": "Failed to get embedding pipeline status"
            }
    
    def health_check(self) -> Dict[str, str]:
        """Check if enhanced RAG components are available"""
        status = {}
        
        try:
            from rag_system.pipeline.complete_rag_pipeline import CompleteRAGPipeline
            status['rag_pipeline'] = 'available'
        except ImportError:
            status['rag_pipeline'] = 'unavailable'
        
        try:
            from enhanced_pdf_parser_fixed import EnhancedPDFParser
            status['pdf_parser'] = 'available'
        except ImportError:
            status['pdf_parser'] = 'unavailable'
        
        # Check embedding service
        if self.embedding_service:
            try:
                # Test embedding generation
                test_embedding = self.embedding_service.get_single_embedding("test")
                status['embedding_service'] = 'available' if test_embedding is not None else 'error'
            except Exception:
                status['embedding_service'] = 'error'
        else:
            status['embedding_service'] = 'unavailable'
        
        # Check vector database
        if self.vector_db:
            status['vector_database'] = f'available ({self.vector_db.index.ntotal} embeddings)'
        else:
            status['vector_database'] = 'unavailable'
        
        # Check vector database path
        if Path(self.vector_db_path).exists():
            status['vector_db_storage'] = 'available'
        else:
            status['vector_db_storage'] = 'not_found'
        
        # Check temp directory
        if self.temp_documents_dir.exists():
            status['temp_storage'] = 'available'
        else:
            status['temp_storage'] = 'unavailable'
        
        # Dynamic vectorization status
        status['dynamic_vectorization'] = 'enabled' if self.enable_dynamic_vectorization else 'disabled'
        
        return status
    
    def get_stats(self) -> Dict[str, Any]:
        """Get enhanced service statistics"""
        temp_files = list(self.temp_documents_dir.glob('*.md'))
        
        stats = {
            'temp_documents_dir': str(self.temp_documents_dir),
            'temp_files_count': len(temp_files),
            'vector_db_path': self.vector_db_path,
            'use_persistent_storage': self.use_persistent_storage,
            'dynamic_vectorization_enabled': self.enable_dynamic_vectorization,
            'health_status': self.health_check()
        }
        
        # Add vector database stats if available
        if self.vector_db:
            stats['vector_db_stats'] = self.vector_db.get_stats()
        
        # Add embedding service stats if available
        if self.embedding_service:
            stats['embedding_service_stats'] = self.embedding_service.get_stats()
        
        return stats
    
    def _categorize_processing_error(self, error: Exception) -> Dict[str, str]:
        """Categorize processing errors to provide specific user feedback"""
        error_str = str(error).lower()
        
        if 'memory' in error_str or 'oom' in error_str:
            return {
                'type': 'memory_error',
                'message': 'insufficient memory to process this request. Try with a shorter document or simpler question'
            }
        elif 'timeout' in error_str:
            return {
                'type': 'timeout_error', 
                'message': 'processing took too long. The document might be too complex or the question too broad'
            }
        elif 'file' in error_str or 'document' in error_str:
            return {
                'type': 'document_error',
                'message': 'issue with document processing. The document might be corrupted or in an unsupported format'
            }
        elif 'vector' in error_str or 'embedding' in error_str:
            return {
                'type': 'vectorization_error',
                'message': 'issue with document vectorization. Try re-uploading the document'
            }
        elif 'connection' in error_str or 'network' in error_str:
            return {
                'type': 'connection_error',
                'message': 'network connectivity issue with AI services. Please try again'
            }
        else:
            return {
                'type': 'processing_error',
                'message': 'unexpected processing error. Please contact support if this persists'
            }
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.vector_db:
                self.vector_db.save_database()
                logger.info("Vector database saved")
        except Exception as e:
            logger.warning(f"Failed to save vector database during cleanup: {e}")