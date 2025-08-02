"""DSPy-based Cross-encoder Reranking System
Uses Ollama with nomic-embed-text for efficient local document reranking"""

import dspy
import numpy as np
import requests
import os
import re
import json
from typing import List, Dict, Tuple
from dataclasses import dataclass
import logging
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Data Structures ---
@dataclass
class RerankedResult:
    """Represents a reranked search result"""
    content: str
    metadata: Dict
    embedding_score: float = 0.0
    rerank_score: float = 0.0
    combined_score: float = 0.0
    rank: int = 0

# --- DSPy Components ---

class RerankRelevanceSignature(dspy.Signature):
    """Scores the relevance of an insurance document to a user's query.
    The score should be a single floating point number between 0.0 (not relevant) and 1.0 (highly relevant)."""
    
    query = dspy.InputField(desc="The user's query about their insurance policy.")
    document = dspy.InputField(desc="A chunk of an insurance policy document.")
    relevance_score = dspy.OutputField(
        desc="A single floating-point number between 0.0 and 1.0, representing the relevance."
    )

class DspyReranker(dspy.Module):
    """DSPy module to predict relevance scores for query-document pairs."""
    def __init__(self):
        super().__init__()
        # Use dspy.Predict, which is suitable for direct instruction-following tasks
        self.scorer = dspy.Predict(RerankRelevanceSignature)

    def forward(self, query, document):
        """Scores a single document for a given query."""
        return self.scorer(query=query, document=document)

# --- Main Reranker Class ---

class DspyCrossEncoderReranker:
    """Efficient reranking system using Ollama with nomic-embed-text or fallback to semantic similarity"""
    
    def __init__(self, 
                 use_ollama: bool = True,
                 ollama_model: str = "nomic-embed-text:latest",
                 ollama_base_url: str = None,
                 api_key: str = None,
                 batch_size: int = 1,  # Sequential processing for stability
                 embedding_weight: float = 0.4,
                 rerank_weight: float = 0.6,
                 fallback_to_similarity: bool = True,
                 rate_limit_delay: float = 0.1,  # Minimal delay for local
                 max_retries: int = 2):
        
        # Import here to avoid circular imports
        try:
            from src.core.config_manager import get_settings
            settings = get_settings()
            
            # Use configuration values with fallbacks
            ollama_base_url = ollama_base_url or settings.ollama_base_url
        except ImportError:
            # Fallback to defaults if unified config not available
            ollama_base_url = ollama_base_url or "http://localhost:11434"
        
        self.use_ollama = use_ollama
        self.ollama_model = ollama_model
        self.ollama_base_url = ollama_base_url
        self.api_key = api_key
        self.model_name = "deepseek/deepseek-chat-v3-0324:free3-0324:free"  # Default model for API fallback
        self.batch_size = batch_size
        self.embedding_weight = embedding_weight
        self.rerank_weight = rerank_weight
        self.fallback_to_similarity = fallback_to_similarity
        self.rate_limit_delay = rate_limit_delay
        self.max_retries = max_retries
        
        # Initialize reranker based on preference
        self.reranker_type = None
        self.dspy_reranker = None
        self.ollama_client = None
        
        if self.use_ollama:
            self._init_ollama_reranker()
        elif self.api_key:
            self._init_api_reranker()
        else:
            logger.info("✓ Using semantic similarity-based reranking (no Ollama or API configured)")
            self.reranker_type = "similarity"
    
    def _init_ollama_reranker(self):
        """Initialize Ollama-based reranker"""
        try:
            # Test Ollama connection
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model['name'] for model in models]
                
                if self.ollama_model in model_names:
                    logger.info(f"✓ Using Ollama with model: {self.ollama_model}")
                    self.reranker_type = "ollama"
                else:
                    logger.warning(f"Model {self.ollama_model} not found in Ollama. Available models: {model_names}")
                    logger.info("Attempting to pull the model...")
                    self._pull_ollama_model()
            else:
                raise Exception(f"Ollama server not responding: {response.status_code}")
                
        except Exception as e:
            logger.warning(f"Failed to initialize Ollama reranker: {e}")
            if self.api_key:
                logger.info("Falling back to API-based reranker")
                self._init_api_reranker()
            else:
                logger.info("Falling back to similarity-based reranking")
                self.reranker_type = "similarity"
    
    def _pull_ollama_model(self):
        """Pull the Ollama model if not available"""
        try:
            logger.info(f"Pulling Ollama model: {self.ollama_model}")
            response = requests.post(
                f"{self.ollama_base_url}/api/pull",
                json={"name": self.ollama_model},
                timeout=300  # 5 minutes timeout for model pull
            )
            if response.status_code == 200:
                logger.info(f"✓ Successfully pulled model: {self.ollama_model}")
                self.reranker_type = "ollama"
            else:
                raise Exception(f"Failed to pull model: {response.status_code}")
        except Exception as e:
            logger.error(f"Failed to pull Ollama model: {e}")
            raise
    
    def _init_api_reranker(self):
        """Initialize API-based reranker (OpenRouter fallback)"""
        try:
            logger.info(f"✓ Using OpenRouter API with model: {self.model_name}")
            # Configure DSPy for OpenRouter
            import litellm
            litellm.cache = None
            
            openrouter_lm = dspy.LM(model=f"openrouter/{self.model_name}", api_key=self.api_key, max_tokens=50)
            dspy.settings.configure(lm=openrouter_lm)
            self.dspy_reranker = DspyReranker()
            self.reranker_type = "api"
        except Exception as e:
            logger.warning(f"Failed to configure DSPy with OpenRouter: {e}")
            logger.info("Falling back to similarity-based reranking")
            self.reranker_type = "similarity"

    def _get_rerank_score_with_retry(self, query: str, document: str) -> float:
        """Get rerank score for a single pair with retry logic."""
        if self.reranker_type == "ollama":
            return self._get_ollama_score(query, document)
        else:
            # Fallback to similarity-based scoring
            return 0.5
    
    def _get_ollama_score(self, query: str, document: str) -> float:
        """Get similarity score using Ollama embedding model."""
        try:
            # Get embeddings for query and document
            query_embedding = self._get_embedding(query)
            doc_embedding = self._get_embedding(document[:1000])  # Truncate document
            
            if query_embedding is not None and doc_embedding is not None:
                # Calculate cosine similarity
                similarity = self._cosine_similarity(query_embedding, doc_embedding)
                return max(0.0, min(1.0, similarity))
            else:
                logger.warning("Failed to get embeddings, falling back to neutral score")
                return 0.5
                
        except Exception as e:
            logger.warning(f"Ollama embedding scoring failed: {e}")
            return 0.5
    
    def _get_embedding(self, text: str) -> list:
        """Get embedding for text using Ollama."""
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    f"{self.ollama_base_url}/api/embeddings",
                    json={
                        "model": self.ollama_model,
                        "prompt": text
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get('embedding')
                else:
                    raise Exception(f"Ollama embedding request failed: {response.status_code}")
                    
            except Exception as e:
                logger.warning(f"Embedding attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt == self.max_retries - 1:
                    return None
                time.sleep(self.rate_limit_delay * (attempt + 1))
        
        return None
    
    def _cosine_similarity(self, vec1: list, vec2: list) -> float:
        """Calculate cosine similarity between two vectors."""
        try:
            import numpy as np
            vec1 = np.array(vec1)
            vec2 = np.array(vec2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        except Exception as e:
            logger.warning(f"Cosine similarity calculation failed: {e}")
            return 0.0
    
    def _get_api_score(self, query: str, document: str) -> float:
        """Get rerank score using API (OpenRouter fallback)."""
        for attempt in range(self.max_retries):
            try:
                prediction = self.dspy_reranker.forward(query, document)
                
                # Handle different types of prediction results
                if hasattr(prediction, 'relevance_score'):
                    score_str = prediction.relevance_score
                elif hasattr(prediction, 'score'):
                    score_str = prediction.score
                elif isinstance(prediction, str):
                    score_str = prediction
                elif hasattr(prediction, '__dict__'):
                    attrs = prediction.__dict__
                    score_str = attrs.get('relevance_score') or attrs.get('score') or str(prediction)
                else:
                    score_str = str(prediction)
                
                # Extract score
                score_match = re.search(r'\b(?:0?\.\d+|[01](?:\.\d+)?|\d+(?:\.\d+)?)\b', str(score_str))
                if score_match:
                    score = float(score_match.group())
                    if score > 1.0:
                        score = score / 10.0 if score <= 10.0 else 1.0
                    return max(0.0, min(1.0, score))
                else:
                    logger.warning(f"Could not parse score from API output: '{score_str}'. Defaulting to 0.5.")
                    return 0.5
                    
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "rate limit" in error_msg:
                    logger.warning(f"API rate limit hit on attempt {attempt + 1}/{self.max_retries}: {e}")
                    if attempt == self.max_retries - 1:
                        return 0.5
                    delay = self.rate_limit_delay * (3 ** attempt) + random.uniform(1.0, 3.0)
                    time.sleep(delay)
                    continue
                else:
                    logger.error(f"Error during API-based reranking: {e}")
                    return 0.5
        
        return 0.5
    
    def _process_document_batch(self, query: str, batch: List[Tuple[int, Dict]]) -> List[Tuple[int, float]]:
        """Process a batch of documents with appropriate rate limiting."""
        results = []
        for i, (idx, result) in enumerate(batch):
            # Add minimal delay for Ollama, more for API
            if i > 0 and self.reranker_type == "api":
                time.sleep(self.rate_limit_delay)
            elif i > 0 and self.reranker_type == "ollama":
                time.sleep(0.05)  # Very minimal delay for local processing
            
            if self.reranker_type in ["ollama", "api"]:
                score = self._get_rerank_score_with_retry(query, result['content'])
            else:
                # Fallback to embedding score
                score = result.get('score', 0.5)
            results.append((idx, score))
        return results

    def rerank_results(self, query: str, search_results: List[Dict], top_k: int = 5) -> List[RerankedResult]:
        """Reranks a list of search results using the DSPy reranker with optimized parallel processing."""
        if not search_results:
            return []

        logger.info(f"Reranking {len(search_results)} results for query: '{query[:50]}...' (optimized parallel processing)")
        start_time = time.time()

        # Create batches for parallel processing
        batches = []
        for i in range(0, len(search_results), self.batch_size):
            batch = [(j, search_results[j]) for j in range(i, min(i + self.batch_size, len(search_results)))]
            batches.append(batch)

        # Process batches in parallel with ThreadPoolExecutor
        rerank_scores = [0.5] * len(search_results)  # Initialize with default scores
        
        try:
            # Use sequential processing for Ollama to avoid timeouts
            max_workers = 1
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit batch processing tasks
                future_to_batch = {}
                for batch_idx, batch in enumerate(batches):
                    future = executor.submit(self._process_document_batch, query, batch)
                    future_to_batch[future] = batch_idx
                
                # Collect results as they complete
                for future in as_completed(future_to_batch):
                    batch_idx = future_to_batch[future]
                    try:
                        batch_results = future.result()
                        for idx, score in batch_results:
                            rerank_scores[idx] = score
                        logger.info(f"✓ Completed batch {batch_idx + 1}/{len(batches)}")
                    except Exception as e:
                        logger.error(f"Batch {batch_idx + 1} failed: {e}")
                        # Keep default scores for failed batch
                        
        except Exception as e:
            logger.error(f"Parallel processing failed: {e}. Falling back to sequential processing.")
            # Fallback to sequential processing
            for i, result in enumerate(search_results):
                if self.reranker_type in ["ollama", "api"]:
                    if self.reranker_type == "api":
                        time.sleep(self.rate_limit_delay)  # Rate limiting for API
                    score = self._get_rerank_score_with_retry(query, result['content'])
                else:
                    score = result.get('score', 0.5)
                rerank_scores[i] = score

        # Combine scores and create final results
        reranked_results = []
        for i, (result, rerank_score) in enumerate(zip(search_results, rerank_scores)):
            embedding_score = result.get('score', 0.5)
            combined_score = (self.embedding_weight * embedding_score) + (self.rerank_weight * rerank_score)

            reranked_results.append(
                RerankedResult(
                    content=result['content'],
                    metadata=result.get('metadata', {}),
                    embedding_score=embedding_score,
                    rerank_score=rerank_score,
                    combined_score=combined_score,
                    rank=i + 1 # Initial rank, will be updated after sorting
                )
            )
        
        # Sort results by the new combined score
        reranked_results.sort(key=lambda x: x.combined_score, reverse=True)

        # Update ranks after sorting
        for i, result in enumerate(reranked_results):
            result.rank = i + 1
        
        logger.info(f"✓ {self.reranker_type.title()} reranking completed in {time.time() - start_time:.2f}s")
        return reranked_results[:top_k]

# --- Test Function ---

def test_dspy_reranker():
    """Test the Ollama-based cross-encoder reranker with sample data"""
    print("\n🧪 Testing Ollama-based Cross-Encoder Reranker...")
    
    try:
        # Try Ollama first, fallback to API if needed
        reranker = DspyCrossEncoderReranker(
            use_ollama=True,
            embedding_weight=0.4, 
            rerank_weight=0.6
        )
        print(f"✓ Initialized reranker with type: {reranker.reranker_type}")
    except Exception as e:
        print(f"❌ Failed to initialize reranker: {e}")
        return

    query = "What is covered for car accidents?"
    sample_results = [
        {'content': 'Vehicle insurance covers damage to your car from accidents, theft, and natural disasters.', 'metadata': {'policy_type': 'auto'}, 'score': 0.85},
        {'content': 'Health insurance policies provide coverage for medical expenses and hospitalization.', 'metadata': {'policy_type': 'health'}, 'score': 0.60},
        {'content': 'Motor vehicle policies include third-party liability and own damage cover.', 'metadata': {'policy_type': 'auto'}, 'score': 0.82},
        {'content': 'This document outlines the standard exclusions for our life insurance products.', 'metadata': {'policy_type': 'life'}, 'score': 0.30},
    ]

    reranked = reranker.rerank_results(query, sample_results, top_k=4)
    
    print(f"\n📊 Reranking Results for: '{query}'")
    print("=" * 80)
    for res in reranked:
        print(f"Rank: {res.rank} | Combined Score: {res.combined_score:.3f} (Emb: {res.embedding_score:.2f}, Rerank: {res.rerank_score:.2f})")
        print(f"Content: {res.content[:100]}...")
        print("---")
    
    print("✅ DSPy reranker test completed.")

if __name__ == "__main__":
    test_dspy_reranker()
