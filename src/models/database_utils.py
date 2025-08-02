"""
Database utilities for PostgreSQL operations
"""
import hashlib
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from .database import (
    db_manager, 
    DocumentMetadata, 
    QueryHistory, 
    VectorStoreMetadata
)

logger = logging.getLogger(__name__)

class DatabaseService:
    """Service for database operations"""
    
    def __init__(self):
        self.db_manager = db_manager
    
    @contextmanager
    def get_db_session(self):
        """Context manager for database sessions"""
        session = self.db_manager.get_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            session.close()
    
    def initialize_database(self):
        """Initialize database tables"""
        try:
            if not self.db_manager.is_connected:
                logger.warning("PostgreSQL not connected, skipping table creation")
                return False
            self.db_manager.create_tables()
            logger.info("Database tables created successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to create database tables: {e}")
            return False
    
    def add_document_metadata(
        self, 
        filename: str, 
        file_path: str, 
        file_size: int,
        content: str,
        document_type: str,
        chunk_count: int,
        embedding_model: str,
        metadata: Dict[str, Any] = None
    ) -> str:
        """Add document metadata to database"""
        if not self.db_manager.is_connected:
            logger.warning("PostgreSQL not connected, skipping document metadata storage")
            return "no-db-connection"
            
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        
        with self.get_db_session() as session:
            # Check if document already exists
            existing = session.query(DocumentMetadata).filter_by(content_hash=content_hash).first()
            if existing:
                logger.info(f"Document with hash {content_hash} already exists")
                return str(existing.id)
            
            doc_metadata = DocumentMetadata(
                filename=filename,
                file_path=file_path,
                file_size=file_size,
                content_hash=content_hash,
                document_type=document_type,
                chunk_count=chunk_count,
                embedding_model=embedding_model,
                doc_metadata=metadata or {}
            )
            
            session.add(doc_metadata)
            session.flush()
            doc_id = str(doc_metadata.id)
            logger.info(f"Added document metadata with ID: {doc_id}")
            return doc_id
    
    def add_query_history(
        self,
        query_text: str,
        response_text: str,
        context_documents: List[str],
        embedding_model: str,
        llm_model: str,
        processing_time_ms: int,
        similarity_scores: List[float] = None,
        rerank_scores: List[float] = None,
        session_id: str = None
    ) -> str:
        """Add query history to database"""
        if not self.db_manager.is_connected:
            logger.warning("PostgreSQL not connected, skipping query history storage")
            return "no-db-connection"
            
        with self.get_db_session() as session:
            query_history = QueryHistory(
                query_text=query_text,
                response_text=response_text,
                context_documents=context_documents,
                embedding_model=embedding_model,
                llm_model=llm_model,
                processing_time_ms=processing_time_ms,
                similarity_scores=similarity_scores or [],
                rerank_scores=rerank_scores or [],
                session_id=session_id
            )
            
            session.add(query_history)
            session.flush()
            query_id = str(query_history.id)
            logger.info(f"Added query history with ID: {query_id}")
            return query_id
    
    def update_vector_store_metadata(
        self,
        store_type: str,
        index_name: str,
        dimension: int,
        total_vectors: int,
        config: Dict[str, Any] = None,
        file_path: str = None
    ) -> str:
        """Update vector store metadata"""
        if not self.db_manager.is_connected:
            logger.warning("PostgreSQL not connected, skipping vector store metadata update")
            return "no-db-connection"
            
        with self.get_db_session() as session:
            # Check if metadata exists
            existing = session.query(VectorStoreMetadata).filter_by(
                store_type=store_type,
                index_name=index_name,
                is_active=True
            ).first()
            
            if existing:
                existing.total_vectors = total_vectors
                existing.last_updated = datetime.now(timezone.utc)
                existing.updated_at = datetime.now(timezone.utc)
                if config:
                    existing.config = config
                if file_path:
                    existing.file_path = file_path
                metadata_id = str(existing.id)
                logger.info(f"Updated vector store metadata with ID: {metadata_id}")
            else:
                vector_metadata = VectorStoreMetadata(
                    store_type=store_type,
                    index_name=index_name,
                    dimension=dimension,
                    total_vectors=total_vectors,
                    config=config or {},
                    file_path=file_path
                )
                session.add(vector_metadata)
                session.flush()
                metadata_id = str(vector_metadata.id)
                logger.info(f"Added vector store metadata with ID: {metadata_id}")
            
            return metadata_id
    
    def get_document_by_hash(self, content_hash: str) -> Optional[DocumentMetadata]:
        """Get document by content hash"""
        with self.get_db_session() as session:
            return session.query(DocumentMetadata).filter_by(
                content_hash=content_hash,
                is_active=True
            ).first()
    
    def get_recent_queries(self, limit: int = 10) -> List[QueryHistory]:
        """Get recent queries"""
        with self.get_db_session() as session:
            return session.query(QueryHistory).order_by(
                QueryHistory.created_at.desc()
            ).limit(limit).all()
    
    def get_vector_store_info(self, store_type: str) -> Optional[VectorStoreMetadata]:
        """Get vector store information"""
        with self.get_db_session() as session:
            return session.query(VectorStoreMetadata).filter_by(
                store_type=store_type,
                is_active=True
            ).first()
    
    def update_query_feedback(self, query_id: str, feedback: str):
        """Update query feedback"""
        with self.get_db_session() as session:
            query = session.query(QueryHistory).filter_by(id=query_id).first()
            if query:
                query.user_feedback = feedback
                logger.info(f"Updated feedback for query {query_id}: {feedback}")
    
    def cleanup_old_data(self, days: int = 30):
        """Cleanup old data (optional maintenance)"""
        cutoff_date = datetime.now(datetime.timezone.utc) - timedelta(days=days)
        
        with self.get_db_session() as session:
            # Mark old documents as inactive instead of deleting
            old_docs = session.query(DocumentMetadata).filter(
                DocumentMetadata.created_at < cutoff_date
            ).update({"is_active": False})
            
            # Delete old query history
            old_queries = session.query(QueryHistory).filter(
                QueryHistory.created_at < cutoff_date
            ).delete()
            
            logger.info(f"Cleaned up {old_docs} documents and {old_queries} queries")

# Global database service instance
db_service = DatabaseService()