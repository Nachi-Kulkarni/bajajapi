"""
Embedding Service for RAG System
Uses Ollama with Qwen3-Embedding model to generate embeddings for document chunks
"""

import asyncio
import logging
import numpy as np
import requests
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import time
import hashlib
import pickle
import os
from pathlib import Path

# Ensure open function is available
open = open

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EmbeddingRequest:
    """Request structure for embedding generation"""
    text: str
    chunk_id: str
    metadata: Dict[str, Any]

@dataclass 
class EmbeddingResult:
    """Result structure for embedding generation"""
    chunk_id: str
    embedding: np.ndarray
    text: str
    metadata: Dict[str, Any]
    embedding_time: float

class OllamaEmbeddingService:
    """
    Embedding service using Ollama API with Qwen3-Embedding model
    Handles batch processing, caching, and error recovery
    """
    
    def __init__(
        self,
        model_name: str = None,
        ollama_url: str = None,
        cache_dir: str = None,
        batch_size: int = None,
        max_retries: int = None
    ):
        # Import here to avoid circular imports
        try:
            from src.core.config_manager import get_settings
            settings = get_settings()
            
            # Use configuration values from unified settings
            model_name = model_name or settings.embedding_model
            ollama_url = ollama_url or settings.ollama_base_url
            cache_dir = cache_dir or settings.embedding_cache_dir or "cache/embeddings"
            batch_size = batch_size or settings.embedding_batch_size or 10
            max_retries = max_retries or settings.embedding_max_retries or 3
        except ImportError:
            # Fallback to minimal defaults if unified config not available
            model_name = model_name or "dengcao/qwen3-embedding-0.6b:q8_0"
            ollama_url = ollama_url or "http://localhost:11434"
            cache_dir = cache_dir or "cache/embeddings"
            batch_size = batch_size or 10
            max_retries = max_retries or 3
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.embedding_endpoint = f"{ollama_url}/api/embeddings"
        self.batch_size = batch_size
        self.max_retries = max_retries
        
        # Setup caching
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "embedding_cache.pkl"
        self.cache = self._load_cache()
        
        # Track statistics
        self.stats = {
            "total_requests": 0,
            "cache_hits": 0,
            "successful_embeddings": 0,
            "failed_embeddings": 0,
            "total_time": 0.0
        }
        
        logger.info(f"Initialized Ollama Embedding Service with model: {model_name}")
        
    def _load_cache(self) -> Dict[str, np.ndarray]:
        """Load embedding cache from disk"""
        if not self.cache_file.exists():
            return {}
        
        try:
            with open(self.cache_file, 'rb') as f:
                cache = pickle.load(f)
            logger.info(f"Loaded {len(cache)} embeddings from cache")
            return cache
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return {}
    
    def _save_cache(self):
        """Save embedding cache to disk with validation"""
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Create a temporary file first to avoid corruption
            temp_file = self.cache_file.with_suffix('.tmp')
            
            with open(temp_file, 'wb') as f:
                pickle.dump(self.cache, f)
            
            # Verify the saved file can be loaded
            with open(temp_file, 'rb') as f:
                test_cache = pickle.load(f)
            
            # If verification passes, replace the original file
            temp_file.replace(self.cache_file)
            logger.debug(f"Cache saved successfully with {len(self.cache)} entries")
            
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
            # Clean up temporary file if it exists
            if 'temp_file' in locals() and temp_file.exists():
                temp_file.unlink()
    
    def _remove_corrupted_cache(self):
        """Remove corrupted cache file"""
        try:
            if self.cache_file.exists():
                self.cache_file.unlink()
                logger.info("Removed corrupted cache file")
        except Exception as e:
            logger.error(f"Failed to remove corrupted cache file: {e}")
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for embedding generation"""
        # Clean and normalize text
        text = text.strip()
        # Limit text length to avoid model limits
        try:
                from src.core.config_manager import get_settings
                settings = get_settings()
                max_text_length = settings.embedding_max_length * 200
        except ImportError:
            max_text_length = 102400  # Default fallback (512 * 200)
            
        if len(text) > max_text_length:
            original_length = len(text)
            # Smart truncation: try to preserve complete sentences
            truncated_text = text[:max_text_length]
            # Find the last complete sentence within the limit
            last_sentence_end = max(
                truncated_text.rfind('.'),
                truncated_text.rfind('!'),
                truncated_text.rfind('?')
            )
            if last_sentence_end > max_text_length * 0.8:  # If we can preserve 80% and get complete sentence
                text = truncated_text[:last_sentence_end + 1]
            else:
                text = truncated_text + "..."
            logger.warning(f"Text truncated for embedding generation from {original_length} to {len(text)} characters")
        return text
    
    def _make_embedding_request(self, text: str) -> Optional[np.ndarray]:
        """Make single embedding request to Ollama"""
        payload = {
            "model": self.model_name,
            "prompt": text
        }
        
        for attempt in range(self.max_retries):
            try:
                # Increase timeout and add connection timeout
                response = requests.post(
                    self.embedding_endpoint,
                    json=payload,
                    timeout=(30, 120)  # (connection_timeout, read_timeout)
                )
                
                if response.status_code == 200:
                    result = response.json()
                    embedding = np.array(result['embedding'], dtype=np.float32)
                    return embedding
                else:
                    logger.warning(f"Embedding request failed: {response.status_code} - {response.text}")
                    
            except requests.exceptions.RequestException as e:
                logger.warning(f"Request attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
        
        return None
    
    def get_single_embedding(self, text: str) -> Optional[np.ndarray]:
        """Get embedding for single text with caching"""
        processed_text = self._preprocess_text(text)
        cache_key = self._get_cache_key(processed_text)
        
        self.stats["total_requests"] += 1
        
        # Check cache first
        if cache_key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[cache_key]
        
        # Generate new embedding
        start_time = time.time()
        embedding = self._make_embedding_request(processed_text)
        embedding_time = time.time() - start_time
        
        self.stats["total_time"] += embedding_time
        
        if embedding is not None:
            self.cache[cache_key] = embedding
            self.stats["successful_embeddings"] += 1
            
            # Periodically save cache
            if len(self.cache) % 50 == 0:
                self._save_cache()
                
            return embedding
        else:
            self.stats["failed_embeddings"] += 1
            return None
    
    def get_batch_embeddings(self, requests: List[EmbeddingRequest]) -> List[EmbeddingResult]:
        """Get embeddings for batch of texts"""
        results = []
        
        logger.info(f"Processing {len(requests)} embedding requests in batches of {self.batch_size}")
        
        for i in range(0, len(requests), self.batch_size):
            batch = requests[i:i + self.batch_size]
            batch_results = []
            
            for req in batch:
                start_time = time.time()
                embedding = self.get_single_embedding(req.text)
                embedding_time = time.time() - start_time
                
                if embedding is not None:
                    result = EmbeddingResult(
                        chunk_id=req.chunk_id,
                        embedding=embedding,
                        text=req.text,
                        metadata=req.metadata,
                        embedding_time=embedding_time
                    )
                    batch_results.append(result)
                else:
                    logger.error(f"Failed to generate embedding for chunk: {req.chunk_id}")
            
            results.extend(batch_results)
            
            # Progress logging
            if len(batch_results) > 0:
                logger.info(f"Processed batch {i//self.batch_size + 1}: {len(batch_results)}/{len(batch)} successful")
            
            # Small delay between batches to avoid overwhelming the service
            if i + self.batch_size < len(requests):
                time.sleep(0.5)
        
        # Save cache after batch processing
        self._save_cache()
        
        logger.info(f"Batch processing complete: {len(results)}/{len(requests)} successful embeddings")
        return results
    
    def embed_document_chunks(self, chunks: List[Dict[str, Any]]) -> List[EmbeddingResult]:
        """
        Embed document chunks from document loader
        
        Args:
            chunks: List of document chunks with 'content', 'metadata', 'chunk_id'
            
        Returns:
            List of EmbeddingResult objects
        """
        requests = []
        
        for chunk in chunks:
            # Create embedding text by combining content with relevant metadata
            content = chunk.get('content', '')
            metadata = chunk.get('metadata', {})
            chunk_id = chunk.get('chunk_id', f"chunk_{len(requests)}")
            
            # Enhance text with metadata context for better embeddings
            enhanced_text = self._enhance_text_with_metadata(content, metadata)
            
            embedding_req = EmbeddingRequest(
                text=enhanced_text,
                chunk_id=chunk_id,
                metadata=metadata
            )
            requests.append(embedding_req)
        
        return self.get_batch_embeddings(requests)
    
    def _enhance_text_with_metadata(self, content: str, metadata: Dict[str, Any]) -> str:
        """Enhance text with relevant metadata for better embeddings"""
        enhancements = []
        
        # Add document type and policy info
        if metadata.get('policy_type'):
            enhancements.append(f"Policy Type: {metadata['policy_type']}")
        
        if metadata.get('document_name'):
            enhancements.append(f"Document: {metadata['document_name']}")
        
        # Add coverage information
        if metadata.get('coverage_info'):
            coverage = metadata['coverage_info']
            if isinstance(coverage, dict):
                for key, value in coverage.items():
                    if value:
                        enhancements.append(f"{key.title()}: {value}")
        
        # Add financial information
        if metadata.get('financial_info'):
            financial = metadata['financial_info']
            if isinstance(financial, dict):
                for key, value in financial.items():
                    if value:
                        enhancements.append(f"{key.title()}: {value}")
        
        # Combine enhancements with content
        if enhancements:
            enhancement_text = " | ".join(enhancements)
            return f"{enhancement_text}\n\n{content}"
        
        return content
    
    def get_stats(self) -> Dict[str, Any]:
        """Get embedding service statistics"""
        stats = self.stats.copy()
        stats["cache_size"] = len(self.cache)
        stats["cache_hit_rate"] = (
            self.stats["cache_hits"] / max(self.stats["total_requests"], 1) * 100
        )
        stats["average_time_per_embedding"] = (
            self.stats["total_time"] / max(self.stats["successful_embeddings"], 1)
        )
        return stats
    
    def clear_cache(self):
        """Clear embedding cache"""
        self.cache.clear()
        if self.cache_file.exists():
            self.cache_file.unlink()
        logger.info("Embedding cache cleared")
    
    def __del__(self):
        """Cleanup - save cache on destruction"""
        if hasattr(self, 'cache') and self.cache:
            self._save_cache()


# Example usage and testing
if __name__ == "__main__":
    # Test the embedding service
    service = OllamaEmbeddingService()
    
    # Test single embedding
    test_text = "This is a health insurance policy covering medical expenses up to ₹5 lakhs."
    embedding = service.get_single_embedding(test_text)
    
    if embedding is not None:
        print(f"✅ Single embedding successful: shape {embedding.shape}")
        print(f"Embedding preview: {embedding[:5]}")
    else:
        print("❌ Single embedding failed")
    
    # Print statistics
    stats = service.get_stats()
    print("\n📊 Service Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
