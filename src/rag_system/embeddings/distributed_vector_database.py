"""Distributed Vector Database Service for Production Scalability"""

import asyncio
import logging
import pickle
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from abc import ABC, abstractmethod

# Redis for distributed caching and coordination
import redis
import redis.asyncio as aioredis

# ChromaDB for distributed vector storage
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logging.warning("ChromaDB not available. Install with: pip install chromadb")

# FAISS for local fallback
import faiss

from .embedding_service import EmbeddingResult
from .vector_database import SearchResult, FAISSVectorDatabase

logger = logging.getLogger(__name__)

@dataclass
class VectorStoreConfig:
    """Configuration for vector store backends"""
    backend: str = "faiss"  # faiss, chroma, redis
    host: str = None
    port: int = None
    collection_name: str = "insurance_docs"
    dimension: int = 1024
    index_type: str = "IVF"
    n_clusters: int = 100
    use_gpu: bool = False
    redis_prefix: str = "vector_db"
    chroma_persist_directory: str = "./chroma_db"
    sharding_enabled: bool = True
    shard_count: int = 4
    replication_factor: int = 2

class VectorStoreBackend(ABC):
    """Abstract base class for vector store backends"""
    
    @abstractmethod
    async def add_embeddings(self, embedding_results: List[EmbeddingResult]) -> int:
        pass
    
    @abstractmethod
    async def search(self, query_embedding: np.ndarray, top_k: int = 10, 
                    metadata_filter: Optional[Dict[str, Any]] = None,
                    min_score: float = 0.0) -> List[SearchResult]:
        pass
    
    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        pass

class RedisVectorBackend(VectorStoreBackend):
    """Redis-based distributed vector storage with sharding"""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.redis_pool = None
        self.shards = []
        self._initialize_shards()
    
    def _initialize_shards(self):
        """Initialize Redis shards for distributed storage"""
        for i in range(self.config.shard_count):
            shard_port = self.config.port + i
            self.shards.append({
                'host': self.config.host,
                'port': shard_port,
                'db': 0,
                'decode_responses': False
            })
    
    async def _get_redis_client(self, shard_id: int = 0) -> aioredis.Redis:
        """Get Redis client for specific shard"""
        shard_config = self.shards[shard_id]
        return aioredis.Redis(**shard_config)
    
    def _get_shard_id(self, chunk_id: str) -> int:
        """Determine shard ID based on chunk ID hash"""
        hash_value = int(hashlib.md5(chunk_id.encode()).hexdigest(), 16)
        return hash_value % self.config.shard_count
    
    async def add_embeddings(self, embedding_results: List[EmbeddingResult]) -> int:
        """Add embeddings to distributed Redis shards"""
        added_count = 0
        
        # Group embeddings by shard
        shard_groups = {i: [] for i in range(self.config.shard_count)}
        for result in embedding_results:
            shard_id = self._get_shard_id(result.chunk_id)
            shard_groups[shard_id].append(result)
        
        # Add to each shard in parallel
        tasks = []
        for shard_id, shard_results in shard_groups.items():
            if shard_results:
                task = self._add_to_shard(shard_id, shard_results)
                tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, int):
                added_count += result
            else:
                logger.error(f"Shard addition failed: {result}")
        
        return added_count
    
    async def _add_to_shard(self, shard_id: int, embedding_results: List[EmbeddingResult]) -> int:
        """Add embeddings to specific shard"""
        try:
            redis_client = await self._get_redis_client(shard_id)
            pipe = redis_client.pipeline()
            
            for result in embedding_results:
                # Store embedding vector
                vector_key = f"{self.config.redis_prefix}:vector:{result.chunk_id}"
                embedding_bytes = pickle.dumps(result.embedding)
                pipe.set(vector_key, embedding_bytes)
                
                # Store metadata
                metadata_key = f"{self.config.redis_prefix}:metadata:{result.chunk_id}"
                metadata_data = {
                    'text': result.text,
                    'metadata': json.dumps(result.metadata),
                    'shard_id': shard_id
                }
                pipe.hset(metadata_key, mapping=metadata_data)
                
                # Add to shard index
                index_key = f"{self.config.redis_prefix}:index:shard:{shard_id}"
                pipe.sadd(index_key, result.chunk_id)
            
            await pipe.execute()
            await redis_client.close()
            return len(embedding_results)
            
        except Exception as e:
            logger.error(f"Failed to add embeddings to shard {shard_id}: {e}")
            return 0
    
    async def search(self, query_embedding: np.ndarray, top_k: int = 10,
                    metadata_filter: Optional[Dict[str, Any]] = None,
                    min_score: float = 0.0) -> List[SearchResult]:
        """Search across all shards and merge results"""
        # Search all shards in parallel
        tasks = []
        for shard_id in range(self.config.shard_count):
            task = self._search_shard(shard_id, query_embedding, top_k * 2, metadata_filter, min_score)
            tasks.append(task)
        
        shard_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Merge and rank results
        all_results = []
        for results in shard_results:
            if isinstance(results, list):
                all_results.extend(results)
            else:
                logger.error(f"Shard search failed: {results}")
        
        # Sort by similarity score and return top_k
        all_results.sort(key=lambda x: x.similarity_score, reverse=True)
        return all_results[:top_k]
    
    async def _search_shard(self, shard_id: int, query_embedding: np.ndarray, 
                           top_k: int, metadata_filter: Optional[Dict[str, Any]],
                           min_score: float) -> List[SearchResult]:
        """Search specific shard"""
        try:
            redis_client = await self._get_redis_client(shard_id)
            
            # Get all chunk IDs from shard
            index_key = f"{self.config.redis_prefix}:index:shard:{shard_id}"
            chunk_ids = await redis_client.smembers(index_key)
            
            results = []
            for chunk_id_bytes in chunk_ids:
                chunk_id = chunk_id_bytes.decode('utf-8')
                
                # Get vector and metadata
                vector_key = f"{self.config.redis_prefix}:vector:{chunk_id}"
                metadata_key = f"{self.config.redis_prefix}:metadata:{chunk_id}"
                
                vector_data = await redis_client.get(vector_key)
                metadata_data = await redis_client.hgetall(metadata_key)
                
                if vector_data and metadata_data:
                    embedding = pickle.loads(vector_data)
                    
                    # Calculate similarity
                    similarity = np.dot(query_embedding.flatten(), embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                    )
                    
                    if similarity >= min_score:
                        metadata = json.loads(metadata_data[b'metadata'].decode('utf-8'))
                        
                        # Apply metadata filter
                        if metadata_filter and not self._matches_filter(metadata, metadata_filter):
                            continue
                        
                        result = SearchResult(
                            chunk_id=chunk_id,
                            text=metadata_data[b'text'].decode('utf-8'),
                            metadata=metadata,
                            similarity_score=float(similarity),
                            distance=1.0 - float(similarity)
                        )
                        results.append(result)
            
            await redis_client.close()
            
            # Sort and return top results
            results.sort(key=lambda x: x.similarity_score, reverse=True)
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Failed to search shard {shard_id}: {e}")
            return []
    
    def _matches_filter(self, metadata: Dict[str, Any], filter_criteria: Dict[str, Any]) -> bool:
        """Check if metadata matches filter criteria"""
        for key, expected_value in filter_criteria.items():
            metadata_value = metadata.get(key)
            
            if isinstance(expected_value, list):
                if metadata_value not in expected_value:
                    return False
            elif isinstance(expected_value, dict):
                if not isinstance(metadata_value, dict):
                    return False
                if not self._matches_filter(metadata_value, expected_value):
                    return False
            else:
                if metadata_value != expected_value:
                    return False
        return True
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics from all shards"""
        total_docs = 0
        shard_stats = []
        
        for shard_id in range(self.config.shard_count):
            try:
                redis_client = await self._get_redis_client(shard_id)
                index_key = f"{self.config.redis_prefix}:index:shard:{shard_id}"
                shard_count = await redis_client.scard(index_key)
                total_docs += shard_count
                shard_stats.append({'shard_id': shard_id, 'document_count': shard_count})
                await redis_client.close()
            except Exception as e:
                logger.error(f"Failed to get stats for shard {shard_id}: {e}")
                shard_stats.append({'shard_id': shard_id, 'document_count': 0, 'error': str(e)})
        
        return {
            'backend': 'redis',
            'total_documents': total_docs,
            'shard_count': self.config.shard_count,
            'shard_stats': shard_stats
        }
    
    async def health_check(self) -> bool:
        """Check health of all shards"""
        try:
            tasks = []
            for shard_id in range(self.config.shard_count):
                task = self._check_shard_health(shard_id)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            healthy_shards = sum(1 for result in results if result is True)
            
            # Consider healthy if at least half the shards are working
            return healthy_shards >= (self.config.shard_count // 2)
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    async def _check_shard_health(self, shard_id: int) -> bool:
        """Check health of specific shard"""
        try:
            redis_client = await self._get_redis_client(shard_id)
            await redis_client.ping()
            await redis_client.close()
            return True
        except Exception:
            return False

class ChromaVectorBackend(VectorStoreBackend):
    """ChromaDB-based distributed vector storage"""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.client = None
        self.collection = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB client"""
        if not CHROMADB_AVAILABLE:
            raise ImportError("ChromaDB not available. Install with: pip install chromadb")
        
        try:
            # Use persistent client for production
            self.client = chromadb.PersistentClient(
                path=self.config.chroma_persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=False
                )
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(
                    name=self.config.collection_name
                )
            except Exception:
                self.collection = self.client.create_collection(
                    name=self.config.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
            
            logger.info(f"ChromaDB initialized with collection: {self.config.collection_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    async def add_embeddings(self, embedding_results: List[EmbeddingResult]) -> int:
        """Add embeddings to ChromaDB"""
        try:
            embeddings = []
            documents = []
            metadatas = []
            ids = []
            
            for result in embedding_results:
                if result.embedding is not None:
                    embeddings.append(result.embedding.tolist())
                    documents.append(result.text)
                    metadatas.append(result.metadata)
                    ids.append(result.chunk_id)
            
            if embeddings:
                # Add in batches to avoid memory issues
                batch_size = 100
                added_count = 0
                
                for i in range(0, len(embeddings), batch_size):
                    batch_embeddings = embeddings[i:i+batch_size]
                    batch_documents = documents[i:i+batch_size]
                    batch_metadatas = metadatas[i:i+batch_size]
                    batch_ids = ids[i:i+batch_size]
                    
                    self.collection.add(
                        embeddings=batch_embeddings,
                        documents=batch_documents,
                        metadatas=batch_metadatas,
                        ids=batch_ids
                    )
                    added_count += len(batch_embeddings)
                
                logger.info(f"Added {added_count} embeddings to ChromaDB")
                return added_count
            
            return 0
            
        except Exception as e:
            logger.error(f"Failed to add embeddings to ChromaDB: {e}")
            return 0
    
    async def search(self, query_embedding: np.ndarray, top_k: int = 10,
                    metadata_filter: Optional[Dict[str, Any]] = None,
                    min_score: float = 0.0) -> List[SearchResult]:
        """Search ChromaDB collection"""
        try:
            # Convert numpy array to list
            query_list = query_embedding.flatten().tolist()
            
            # Build where clause for metadata filtering
            where_clause = None
            if metadata_filter:
                where_clause = self._build_where_clause(metadata_filter)
            
            # Query ChromaDB
            results = self.collection.query(
                query_embeddings=[query_list],
                n_results=top_k,
                where=where_clause,
                include=['documents', 'metadatas', 'distances']
            )
            
            search_results = []
            if results['ids'] and results['ids'][0]:
                for i, chunk_id in enumerate(results['ids'][0]):
                    distance = results['distances'][0][i]
                    similarity_score = 1.0 - distance  # ChromaDB returns cosine distance
                    
                    if similarity_score >= min_score:
                        result = SearchResult(
                            chunk_id=chunk_id,
                            text=results['documents'][0][i],
                            metadata=results['metadatas'][0][i],
                            similarity_score=similarity_score,
                            distance=distance
                        )
                        search_results.append(result)
            
            return search_results
            
        except Exception as e:
            logger.error(f"ChromaDB search failed: {e}")
            return []
    
    def _build_where_clause(self, metadata_filter: Dict[str, Any]) -> Dict[str, Any]:
        """Build ChromaDB where clause from metadata filter"""
        where_clause = {}
        
        for key, value in metadata_filter.items():
            if isinstance(value, list):
                where_clause[key] = {"$in": value}
            elif isinstance(value, dict):
                # Handle nested filters
                for nested_key, nested_value in value.items():
                    full_key = f"{key}.{nested_key}"
                    where_clause[full_key] = nested_value
            else:
                where_clause[key] = value
        
        return where_clause
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get ChromaDB statistics"""
        try:
            count = self.collection.count()
            return {
                'backend': 'chromadb',
                'total_documents': count,
                'collection_name': self.config.collection_name
            }
        except Exception as e:
            logger.error(f"Failed to get ChromaDB stats: {e}")
            return {'backend': 'chromadb', 'error': str(e)}
    
    async def health_check(self) -> bool:
        """Check ChromaDB health"""
        try:
            self.collection.count()
            return True
        except Exception as e:
            logger.error(f"ChromaDB health check failed: {e}")
            return False

class DistributedVectorDatabase:
    """Main distributed vector database service with multiple backend support"""
    
    def __init__(self, config: VectorStoreConfig):
        self.config = config
        self.backend = None
        self.fallback_backend = None
        self._initialize_backends()
    
    async def initialize(self):
        """Async initialization method expected by startup manager"""
        # This method is called by the startup manager
        # The actual initialization is done in __init__ via _initialize_backends
        if self.backend is None:
            self._initialize_backends()
        
        # Perform any async initialization if needed
        try:
            # Test the backend connection
            await self.health_check()
            logger.info(f"Distributed vector database async initialization completed")
        except Exception as e:
            logger.warning(f"Health check failed during initialization: {e}")
            # Don't fail initialization for health check issues
    
    def _initialize_backends(self):
        """Initialize primary and fallback backends"""
        try:
            # Initialize primary backend
            if self.config.backend == "redis":
                self.backend = RedisVectorBackend(self.config)
            elif self.config.backend == "chroma":
                self.backend = ChromaVectorBackend(self.config)
            elif self.config.backend == "faiss":
                # Wrap FAISS in async interface
                self.backend = self._wrap_faiss_backend()
            else:
                raise ValueError(f"Unsupported backend: {self.config.backend}")
            
            # Always have FAISS as fallback
            if self.config.backend != "faiss":
                fallback_config = VectorStoreConfig(
                    backend="faiss",
                    dimension=self.config.dimension,
                    index_type=self.config.index_type,
                    n_clusters=self.config.n_clusters,
                    use_gpu=self.config.use_gpu
                )
                self.fallback_backend = self._wrap_faiss_backend(fallback_config)
            
            logger.info(f"Distributed vector database initialized with {self.config.backend} backend")
            
        except Exception as e:
            logger.error(f"Failed to initialize backends: {e}")
            # Fall back to FAISS if primary backend fails
            self.backend = self._wrap_faiss_backend()
            logger.info("Falling back to FAISS backend")
    
    def _wrap_faiss_backend(self, config: Optional[VectorStoreConfig] = None) -> VectorStoreBackend:
        """Wrap FAISS database in async interface"""
        if config is None:
            config = self.config
        
        class FAISSAsyncWrapper(VectorStoreBackend):
            def __init__(self, config):
                self.faiss_db = FAISSVectorDatabase(
                    dimension=config.dimension,
                    index_type=config.index_type,
                    n_clusters=config.n_clusters,
                    use_gpu=config.use_gpu
                )
            
            async def add_embeddings(self, embedding_results: List[EmbeddingResult]) -> int:
                return self.faiss_db.add_embeddings(embedding_results)
            
            async def search(self, query_embedding: np.ndarray, top_k: int = 10,
                           metadata_filter: Optional[Dict[str, Any]] = None,
                           min_score: float = 0.0) -> List[SearchResult]:
                return self.faiss_db.search(query_embedding, top_k, metadata_filter, min_score)
            
            async def get_stats(self) -> Dict[str, Any]:
                stats = self.faiss_db.get_stats()
                stats['backend'] = 'faiss'
                return stats
            
            async def health_check(self) -> bool:
                return True  # FAISS is always healthy if initialized
        
        return FAISSAsyncWrapper(config)
    
    async def add_embeddings(self, embedding_results: List[EmbeddingResult]) -> int:
        """Add embeddings with fallback support"""
        try:
            return await self.backend.add_embeddings(embedding_results)
        except Exception as e:
            logger.error(f"Primary backend failed, trying fallback: {e}")
            if self.fallback_backend:
                return await self.fallback_backend.add_embeddings(embedding_results)
            raise
    
    async def search(self, query_embedding: np.ndarray, top_k: int = 10,
                    metadata_filter: Optional[Dict[str, Any]] = None,
                    min_score: float = 0.0) -> List[SearchResult]:
        """Search with fallback support"""
        try:
            return await self.backend.search(query_embedding, top_k, metadata_filter, min_score)
        except Exception as e:
            logger.error(f"Primary backend search failed, trying fallback: {e}")
            if self.fallback_backend:
                return await self.fallback_backend.search(query_embedding, top_k, metadata_filter, min_score)
            return []
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        stats = {'primary_backend': None, 'fallback_backend': None}
        
        try:
            stats['primary_backend'] = await self.backend.get_stats()
        except Exception as e:
            stats['primary_backend'] = {'error': str(e)}
        
        if self.fallback_backend:
            try:
                stats['fallback_backend'] = await self.fallback_backend.get_stats()
            except Exception as e:
                stats['fallback_backend'] = {'error': str(e)}
        
        return stats
    
    async def health_check(self) -> Dict[str, bool]:
        """Check health of all backends"""
        health = {'primary': False, 'fallback': False}
        
        try:
            health['primary'] = await self.backend.health_check()
        except Exception:
            health['primary'] = False
        
        if self.fallback_backend:
            try:
                health['fallback'] = await self.fallback_backend.health_check()
            except Exception:
                health['fallback'] = False
        
        return health

# Factory function for easy initialization
def create_distributed_vector_database(backend: str = "faiss", **kwargs) -> DistributedVectorDatabase:
    """Factory function to create distributed vector database"""
    config = VectorStoreConfig(backend=backend, **kwargs)
    return DistributedVectorDatabase(config)