import asyncio
import sqlite3
import logging
import json
import time
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
import os

logger = logging.getLogger(__name__)

@dataclass
class MockResponse:
    data: Any
    status_code: int = 200
    headers: Dict[str, str] = None

class DatabaseMock:
    """SQLite-based database mock for development/testing"""
    
    def __init__(self, db_path: str = "./storage/dev_fallback.db"):
        self.db_path = db_path
        self.connection = None
        self._ensure_db_exists()
    
    def _ensure_db_exists(self):
        """Create the mock database and tables if they don't exist"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create mock tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER,
                embedding TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents (id)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT,
                results TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        conn.commit()
        conn.close()
    
    async def execute(self, query: str, params: tuple = None) -> List[Dict[str, Any]]:
        """Execute a query on the mock database"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._execute_sync, query, params)
    
    def _execute_sync(self, query: str, params: tuple = None) -> List[Dict[str, Any]]:
        """Synchronous query execution"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        try:
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
            
            if query.strip().upper().startswith("SELECT"):
                return [dict(row) for row in cursor.fetchall()]
            else:
                conn.commit()
                return [{"affected_rows": cursor.rowcount}]
        finally:
            conn.close()

class RedisMock:
    """In-memory Redis mock for development/testing"""
    
    def __init__(self):
        self.data: Dict[str, Any] = {}
        self.expiry: Dict[str, datetime] = {}
        self.lock = asyncio.Lock()
    
    async def get(self, key: str) -> Optional[str]:
        """Get a value from the mock Redis"""
        async with self.lock:
            if key in self.expiry and datetime.now() > self.expiry[key]:
                del self.data[key]
                del self.expiry[key]
                return None
            
            return self.data.get(key)
    
    async def set(self, key: str, value: str, ex: int = None):
        """Set a value in the mock Redis"""
        async with self.lock:
            self.data[key] = value
            if ex:
                self.expiry[key] = datetime.now() + timedelta(seconds=ex)
    
    async def delete(self, key: str) -> bool:
        """Delete a key from the mock Redis"""
        async with self.lock:
            if key in self.data:
                del self.data[key]
                if key in self.expiry:
                    del self.expiry[key]
                return True
            return False
    
    async def keys(self, pattern: str = "*") -> List[str]:
        """Get keys matching a pattern"""
        async with self.lock:
            import fnmatch
            return [key for key in self.data.keys() if fnmatch.fnmatch(key, pattern)]
    
    async def ping(self) -> bool:
        """Ping the mock Redis"""
        return True
    
    async def close(self):
        """Close the mock Redis connection"""
        pass

class VectorDBMock:
    """In-memory vector database mock for development/testing"""
    
    def __init__(self):
        self.vectors: List[Dict[str, Any]] = []
        self.metadata: Dict[str, Any] = {}
        self.dimension: Optional[int] = None
    
    async def add_vectors(self, vectors: List[List[float]], metadata: List[Dict[str, Any]]):
        """Add vectors to the mock vector database"""
        if not self.dimension:
            self.dimension = len(vectors[0])
        
        for vector, meta in zip(vectors, metadata):
            self.vectors.append({
                "vector": vector,
                "metadata": meta,
                "id": len(self.vectors)
            })
    
    async def search(self, query_vector: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar vectors"""
        if not self.vectors:
            return []
        
        # Simple cosine similarity calculation
        results = []
        for vec in self.vectors:
            similarity = self._cosine_similarity(query_vector, vec["vector"])
            results.append({
                "similarity": similarity,
                "metadata": vec["metadata"],
                "id": vec["id"]
            })
        
        # Sort by similarity and return top k
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        import math
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(a * a for a in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)

class OpenRouterMock:
    """Mock for OpenRouter API"""
    
    def __init__(self):
        self.mock_responses = {
            "gpt-3.5-turbo": {
                "choices": [{
                    "message": {
                        "content": "This is a mock response from GPT-3.5-turbo"
                    }
                }]
            },
            "gpt-4": {
                "choices": [{
                    "message": {
                        "content": "This is a mock response from GPT-4"
                    }
                }]
            }
        }
    
    async def generate_response(self, model: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Generate a mock response"""
        await asyncio.sleep(0.1)  # Simulate API delay
        
        return self.mock_responses.get(model, {
            "choices": [{
                "message": {
                    "content": f"Mock response for model: {model}"
                }
            }]
        })

class ServiceMockManager:
    """Manages all service mocks for development mode"""
    
    def __init__(self):
        self.database_mock = None
        self.redis_mock = None
        self.vector_db_mock = None
        self.openrouter_mock = None
        self.enabled = False
    
    def enable_mocks(self, config: Dict[str, Any] = None):
        """Enable service mocks"""
        self.enabled = True
        config = config or {}
        
        self.database_mock = DatabaseMock(
            config.get('database', {}).get('sqlite_path', './storage/dev_fallback.db')
        )
        self.redis_mock = RedisMock()
        self.vector_db_mock = VectorDBMock()
        self.openrouter_mock = OpenRouterMock()
        
        logger.info("Service mocks enabled for development mode")
    
    def disable_mocks(self):
        """Disable service mocks"""
        self.enabled = False
        self.database_mock = None
        self.redis_mock = None
        self.vector_db_mock = None
        self.openrouter_mock = None
        logger.info("Service mocks disabled")
    
    def get_mock(self, service_name: str):
        """Get a specific service mock"""
        if not self.enabled:
            return None
        
        mocks = {
            "database": self.database_mock,
            "redis": self.redis_mock,
            "vector_db": self.vector_db_mock,
            "openrouter": self.openrouter_mock
        }
        
        return mocks.get(service_name)
    
    async def populate_mock_data(self):
        """Populate mock data for testing"""
        if not self.enabled:
            return
        
        # Add some mock documents to database
        if self.database_mock:
            await self.database_mock.execute(
                "INSERT INTO documents (content, metadata) VALUES (?, ?)",
                ("This is a sample document for testing", json.dumps({"type": "sample"}))
            )
        
        # Add some mock vectors to vector database
        if self.vector_db_mock:
            await self.vector_db_mock.add_vectors(
                [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
                [{"title": "Sample 1"}, {"title": "Sample 2"}]
            )
        
        logger.info("Mock data populated")

# Global service mock manager
_mock_manager: Optional[ServiceMockManager] = None

def get_service_mock_manager() -> ServiceMockManager:
    """Get the global service mock manager"""
    global _mock_manager
    if _mock_manager is None:
        _mock_manager = ServiceMockManager()
    return _mock_manager