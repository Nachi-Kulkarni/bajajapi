"""Database models for PostgreSQL integration"""
import sys
from pathlib import Path
import uuid
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from sqlalchemy import Column, String, DateTime, Text, JSON, Integer, Boolean, create_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.dialects.postgresql import UUID

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from core.config_manager import get_settings, get_config_manager

# Get unified configuration
settings = get_settings()
config_manager = get_config_manager()

Base = declarative_base()

class DocumentMetadata(Base):
    """Model for storing document metadata"""
    __tablename__ = "document_metadata"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer, nullable=False)
    content_hash = Column(String(64), nullable=False, unique=True)
    document_type = Column(String(50), nullable=False)
    processed_at = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc))
    chunk_count = Column(Integer, default=0)
    embedding_model = Column(String(100), nullable=False)
    doc_metadata = Column(JSON, default=dict)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc), onupdate=lambda: datetime.now(datetime.timezone.utc))

class QueryHistory(Base):
    """Model for storing query history and responses"""
    __tablename__ = "query_history"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_text = Column(Text, nullable=False)
    response_text = Column(Text, nullable=False)
    context_documents = Column(JSON, default=list)  # List of document IDs used
    embedding_model = Column(String(100), nullable=False)
    llm_model = Column(String(100), nullable=False)
    processing_time_ms = Column(Integer, nullable=False)
    similarity_scores = Column(JSON, default=list)
    rerank_scores = Column(JSON, default=list)
    user_feedback = Column(String(20))  # 'positive', 'negative', 'neutral'
    session_id = Column(String(100))
    created_at = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc))

class VectorStoreMetadata(Base):
    """Model for tracking vector store state"""
    __tablename__ = "vector_store_metadata"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    store_type = Column(String(50), nullable=False)  # 'faiss', 'pinecone', etc.
    index_name = Column(String(100), nullable=False)
    dimension = Column(Integer, nullable=False)
    total_vectors = Column(Integer, default=0)
    last_updated = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc))
    config = Column(JSON, default=dict)
    file_path = Column(String(500))  # For FAISS file storage
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(datetime.timezone.utc), onupdate=lambda: datetime.now(datetime.timezone.utc))

class DatabaseManager:
    """Database connection and session management"""
    
    def __init__(self):
        self.engine = None
        self.SessionLocal = None
        self.is_connected = False
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database connection with fallback handling"""
        try:
            # Get database URL from config manager
            database_url = config_manager.get_database_url()
            
            self.engine = create_engine(
                database_url,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                pool_recycle=3600
            )
            
            # Test the connection
            from sqlalchemy import text
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            
            self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
            self.is_connected = True
            
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to initialize PostgreSQL connection: {e}")
            logger.info("Application will continue without PostgreSQL support")
            self.is_connected = False
    
    def create_tables(self):
        """Create all tables"""
        if not self.is_connected:
            raise Exception("Database not connected")
        Base.metadata.create_all(bind=self.engine)
    
    def get_session(self):
        """Get database session"""
        if not self.is_connected:
            raise Exception("Database not connected")
        return self.SessionLocal()
    
    def close(self):
        """Close database connection"""
        if self.engine:
            self.engine.dispose()

# Global database manager instance
db_manager = DatabaseManager()