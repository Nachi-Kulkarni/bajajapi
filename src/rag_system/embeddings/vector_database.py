"""
Vector Database using FAISS for storing and searching document embeddings
"""

import faiss
import numpy as np
import pickle
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
import time

# Ensure open function is available
open = open

from .embedding_service import EmbeddingResult

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    """Result from vector similarity search"""
    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    similarity_score: float
    distance: float

class FAISSVectorDatabase:
    """
    FAISS-based vector database for storing and searching document embeddings
    Supports metadata filtering and persistent storage
    """
    
    def __init__(
        self,
        dimension: int = 1024,  # Qwen3 embedding dimension
        index_type: str = "IVF",  # IVF, HNSW, or Flat
        storage_path: str = "storage/vector_db",
        n_clusters: int = 100,
        use_gpu: bool = False
    ):
        self.dimension = dimension
        self.index_type = index_type
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.n_clusters = n_clusters
        self.use_gpu = use_gpu
        
        # Initialize index
        self.index = None
        self.is_trained = False
        
        # Store metadata separately (FAISS only stores vectors)
        self.chunk_metadata = {}  # chunk_id -> metadata
        self.chunk_texts = {}     # chunk_id -> text
        self.id_to_chunk_id = {}  # faiss_id -> chunk_id
        self.chunk_id_to_id = {}  # chunk_id -> faiss_id
        self.next_id = 0
        
        # Initialize index
        self._create_index()
        
        # Try to load existing data
        self._load_database()
        
        logger.info(f"Initialized FAISS Vector Database with {self.index_type} index")
    
    def _create_index(self):
        """Create FAISS index based on specified type"""
        if self.index_type == "Flat":
            # Exact search (slow but accurate)
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product (cosine similarity)
            self.is_trained = True
            
        elif self.index_type == "IVF":
            # Inverted File Index (good balance of speed/accuracy)
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.n_clusters)
            
        elif self.index_type == "HNSW":
            # Hierarchical NSW (fast approximate search)
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 100
            self.is_trained = True
            
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
        
        # Use GPU if available and requested
        if self.use_gpu and faiss.get_num_gpus() > 0:
            logger.info("Using GPU for FAISS index")
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings for cosine similarity"""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        return embeddings / norms
    
    def add_embeddings(self, embedding_results: List[EmbeddingResult]) -> int:
        """
        Add embeddings to the database
        
        Args:
            embedding_results: List of EmbeddingResult objects
            
        Returns:
            Number of embeddings successfully added
        """
        if not embedding_results:
            return 0
        
        # Prepare embeddings and metadata
        embeddings = []
        valid_results = []
        
        for result in embedding_results:
            if result.embedding is not None and len(result.embedding) == self.dimension:
                embeddings.append(result.embedding)
                valid_results.append(result)
            else:
                logger.warning(f"Invalid embedding for chunk {result.chunk_id}")
        
        if not embeddings:
            logger.error("No valid embeddings to add")
            return 0
        
        embeddings_array = np.array(embeddings, dtype=np.float32)
        embeddings_array = self._normalize_embeddings(embeddings_array)
        
        # Train index if needed
        if not self.is_trained and self.index_type == "IVF":
            if len(embeddings) >= self.n_clusters:
                logger.info("Training IVF index...")
                self.index.train(embeddings_array)
                self.is_trained = True
            else:
                logger.warning(f"Need at least {self.n_clusters} embeddings to train IVF index, got {len(embeddings)}")
                # Fall back to flat index for small datasets
                logger.info("Falling back to flat index for small dataset")
                self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
                self.index_type = "Flat"
                self.is_trained = True
        
        # Add embeddings to index
        start_id = self.next_id
        
        try:
            # Use add() for all index types to avoid add_with_ids compatibility issues
            self.index.add(embeddings_array)
            
            # Store metadata with sequential IDs
            for i, result in enumerate(valid_results):
                faiss_id = self.next_id + i
                chunk_id = result.chunk_id
                
                self.chunk_metadata[chunk_id] = result.metadata
                self.chunk_texts[chunk_id] = result.text
                self.id_to_chunk_id[faiss_id] = chunk_id
                self.chunk_id_to_id[chunk_id] = faiss_id
            
            self.next_id += len(valid_results)
            
            logger.info(f"Added {len(valid_results)} embeddings to database (total: {self.index.ntotal})")
            return len(valid_results)
            
        except Exception as e:
            logger.error(f"Failed to add embeddings: {e}")
            return 0
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0
    ) -> List[SearchResult]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            metadata_filter: Optional metadata filtering criteria
            min_score: Minimum similarity score threshold
            
        Returns:
            List of SearchResult objects
        """
        if self.index.ntotal == 0:
            logger.warning("Database is empty")
            return []
        
        # Normalize query embedding
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        query_embedding = self._normalize_embeddings(query_embedding)
        
        # Search with larger k for filtering
        search_k = min(top_k * 3, self.index.ntotal) if metadata_filter else top_k
        
        try:
            distances, indices = self.index.search(query_embedding, search_k)
            
            results = []
            for i in range(len(indices[0])):
                faiss_id = indices[0][i]
                distance = distances[0][i]
                
                if faiss_id == -1:  # FAISS returns -1 for invalid results
                    continue
                
                chunk_id = self.id_to_chunk_id.get(faiss_id)
                if not chunk_id:
                    continue
                
                # Convert distance to similarity score (for normalized vectors, distance = 2 - 2*cosine_similarity)
                similarity_score = 1 - (distance / 2)
                
                if similarity_score < min_score:
                    continue
                
                metadata = self.chunk_metadata.get(chunk_id, {})
                text = self.chunk_texts.get(chunk_id, "")
                
                # Apply metadata filtering
                if metadata_filter and not self._matches_filter(metadata, metadata_filter):
                    continue
                
                result = SearchResult(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=metadata,
                    similarity_score=similarity_score,
                    distance=distance
                )
                results.append(result)
                
                if len(results) >= top_k:
                    break
            
            logger.info(f"Search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def _matches_filter(self, metadata: Dict[str, Any], filter_criteria: Dict[str, Any]) -> bool:
        """Check if metadata matches filter criteria"""
        for key, expected_value in filter_criteria.items():
            metadata_value = metadata.get(key)
            
            if isinstance(expected_value, list):
                # Check if metadata value is in list
                if metadata_value not in expected_value:
                    return False
            elif isinstance(expected_value, dict):
                # Nested filtering
                if not isinstance(metadata_value, dict):
                    return False
                if not self._matches_filter(metadata_value, expected_value):
                    return False
            else:
                # Exact match
                if metadata_value != expected_value:
                    return False
        
        return True
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """Get chunk data by chunk_id"""
        if chunk_id not in self.chunk_metadata:
            return None
        
        return {
            "chunk_id": chunk_id,
            "text": self.chunk_texts.get(chunk_id, ""),
            "metadata": self.chunk_metadata.get(chunk_id, {})
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        return {
            "total_embeddings": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "is_trained": self.is_trained,
            "n_clusters": self.n_clusters if self.index_type == "IVF" else None,
            "storage_path": str(self.storage_path),
            "chunk_count": len(self.chunk_metadata)
        }
    
    def save_database(self):
        """Save database to disk"""
        try:
            # Save FAISS index
            index_path = self.storage_path / "faiss_index.bin"
            faiss.write_index(self.index, str(index_path))
            
            # Save metadata
            metadata_path = self.storage_path / "metadata.pkl"
            metadata = {
                "chunk_metadata": self.chunk_metadata,
                "chunk_texts": self.chunk_texts,
                "id_to_chunk_id": self.id_to_chunk_id,
                "chunk_id_to_id": self.chunk_id_to_id,
                "next_id": self.next_id,
                "is_trained": self.is_trained,
                "dimension": self.dimension,
                "index_type": self.index_type,
                "n_clusters": self.n_clusters
            }
            
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
            
            logger.info(f"Database saved to {self.storage_path}")
            
        except Exception as e:
            logger.error(f"Failed to save database: {e}")
    
    def _load_database(self):
        """Load database from disk"""
        try:
            index_path = self.storage_path / "faiss_index.bin"
            metadata_path = self.storage_path / "metadata.pkl"
            
            if index_path.exists() and metadata_path.exists():
                # Load FAISS index
                self.index = faiss.read_index(str(index_path))
                
                # Load metadata
                with open(metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                
                self.chunk_metadata = metadata["chunk_metadata"]
                self.chunk_texts = metadata["chunk_texts"]
                self.id_to_chunk_id = metadata["id_to_chunk_id"]
                self.chunk_id_to_id = metadata["chunk_id_to_id"]
                self.next_id = metadata["next_id"]
                self.is_trained = metadata["is_trained"]
                
                logger.info(f"Loaded database with {self.index.ntotal} embeddings")
                
        except Exception as e:
            logger.warning(f"Could not load existing database: {e}")
    
    def clear_database(self):
        """Clear all data from database"""
        self._create_index()
        self.chunk_metadata.clear()
        self.chunk_texts.clear()
        self.id_to_chunk_id.clear()
        self.chunk_id_to_id.clear()
        self.next_id = 0
        logger.info("Database cleared")


# Example usage and testing
if __name__ == "__main__":
    # Test the vector database
    db = FAISSVectorDatabase()
    
    # Print initial stats
    stats = db.get_stats()
    print("📊 Database Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
