"""
Enhanced Retrieval Pipeline with DSPy Cross-Encoder Reranking
Integrates metadata-aware filtering with DSPy-based reranking for improved relevance
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src', 'rag_system'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'src', 'rag_system', 'reranking'))

from document_loader import DocumentLoader
from embedding_store import EmbeddingStore
from metadata_filtering import MetadataAwareFilter, QueryMetadataExtractor, FilteredRetrievalSystem
from src.rag_system.reranking.dspy_reranker import DspyCrossEncoderReranker, RerankedResult
from typing import List, Dict, Optional
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedRetrievalPipeline:
    """
    Complete retrieval pipeline combining:
    1. Vector similarity search
    2. Metadata-aware filtering
    3. DSPy cross-encoder reranking
    """
    
    def __init__(self, 
                 documents_dir: str = "data/parsed_documents",
                 embedding_model: str = "dengcao/Qwen3-Embedding-0.6B:Q8_0",
                 reranker_model: str = "deepseek/deepseek-chat-v3-0324:free",
                 top_k_retrieval: int = 20,
                 top_k_final: int = 5,
                 embedding_weight: float = 0.4,
                 rerank_weight: float = 0.6,
            relevance_threshold: float = 0.3,
            diversity_lambda: float = 0.5):
        """
        Initialize the enhanced retrieval pipeline
        
        Args:
            documents_dir: Directory containing parsed markdown documents
            embedding_model: Model for generating embeddings
            reranker_model: Model for cross-encoder reranking
            top_k_retrieval: Number of documents to retrieve before reranking
            top_k_final: Final number of documents to return
            embedding_weight: Weight for embedding scores in final combination
            rerank_weight: Weight for reranking scores in final combination
            relevance_threshold: Minimum score threshold to include results
            diversity_lambda: Balance between relevance and diversity (0=pure relevance, 1=pure diversity)
        """
        self.relevance_threshold = relevance_threshold
        self.diversity_lambda = diversity_lambda
        self.documents_dir = documents_dir
        self.top_k_retrieval = top_k_retrieval
        self.top_k_final = top_k_final
        
        logger.info("🚀 Initializing Enhanced Retrieval Pipeline...")
        
        # Initialize components
        self.document_loader = DocumentLoader()
        self.embedding_store = EmbeddingStore(model_name=embedding_model)
        self.metadata_extractor = QueryMetadataExtractor()
        self.metadata_filter = MetadataAwareFilter()
        self.filtered_retrieval = FilteredRetrievalSystem(
            embedding_store=self.embedding_store,
            metadata_extractor=self.metadata_extractor,
            metadata_filter=self.metadata_filter
        )
        
        # Initialize DSPy reranker
        try:
            self.reranker = DspyCrossEncoderReranker(
                model_name=reranker_model,
                embedding_weight=embedding_weight,
                rerank_weight=rerank_weight
            )
            logger.info("✓ DSPy cross-encoder reranker initialized")
        except Exception as e:
            logger.error(f"Failed to initialize reranker: {e}")
            self.reranker = None
        
        # Load and index documents
        self._load_documents()
    
    def _load_documents(self):
        """Load and index documents"""
        if not os.path.exists(self.documents_dir):
            logger.warning(f"Documents directory not found: {self.documents_dir}")
            return
            
        logger.info(f"📚 Loading documents from {self.documents_dir}...")
        insurance_docs = self.document_loader.load_all_documents()
        # Convert to format expected by embedding store
        documents = []
        for doc in insurance_docs:
            for chunk in doc.chunks:
                documents.append({
                    'content': chunk.content,
                    'metadata': chunk.metadata,
                    'chunk_id': chunk.chunk_id
                })
        
        if documents:
            logger.info(f"🔍 Indexing {len(documents)} documents...")
            self.embedding_store.add_documents(documents)
            logger.info("✓ Documents indexed successfully")
        else:
            logger.warning("No documents found to index")
    
    def retrieve(self, query: str, filters: Optional[Dict] = None) -> List[RerankedResult]:
        """
        Complete retrieval pipeline with metadata filtering and reranking
        
        Args:
            query: User query
            filters: Optional metadata filters to apply
            
        Returns:
            List of reranked results
        """
        logger.info(f"🔍 Processing query: '{query[:50]}...'")
        start_time = time.time()
        
        # Step 1: Metadata-aware retrieval
        try:
            retrieval_results = self.filtered_retrieval.retrieve_with_metadata(
                query=query,
                top_k=self.top_k_retrieval,
                filters=filters
            )
            
            if not retrieval_results:
                logger.warning("No results found from initial retrieval")
                return []
                
            logger.info(f"📊 Retrieved {len(retrieval_results)} candidates for reranking")
            
        except Exception as e:
            logger.error(f"Error in metadata-aware retrieval: {e}")
            return []
        
        # Step 2: Cross-encoder reranking (if available)
        if self.reranker:
            try:
                # Get more results than final to allow for filtering and diversity
                reranked_results = self.reranker.rerank_results(
                    query=query,
                    search_results=retrieval_results,
                    top_k=min(self.top_k_final * 2, len(retrieval_results))
                )
                
                # Step 3: Apply relevance threshold filtering
                filtered_results = self._apply_relevance_threshold(reranked_results)
                
                # Step 4: Apply diversity mechanism
                diverse_results = self._apply_diversity_selection(filtered_results, self.top_k_final)
                
                total_time = time.time() - start_time
                logger.info(f"✅ Pipeline completed in {total_time:.2f}s, returned {len(diverse_results)} results")
                logger.info(f"   Filtering: {len(reranked_results)} → {len(filtered_results)} → {len(diverse_results)}")
                
                return diverse_results
                
            except Exception as e:
                logger.error(f"Error in reranking: {e}")
                # Fall back to original results
                return self._convert_to_reranked_results(retrieval_results[:self.top_k_final])
        else:
            logger.warning("Reranker not available, returning filtered results")
            return self._convert_to_reranked_results(retrieval_results[:self.top_k_final])
    
    def _apply_relevance_threshold(self, results: List[RerankedResult]) -> List[RerankedResult]:
        """Filter results based on relevance threshold"""
        filtered_results = []
        for result in results:
            if result.combined_score >= self.relevance_threshold:
                filtered_results.append(result)
            else:
                logger.debug(f"Filtered out result with score {result.combined_score:.3f} (below threshold {self.relevance_threshold})")
        
        logger.info(f"🔍 Relevance filtering: {len(results)} → {len(filtered_results)} results")
        return filtered_results
    
    def _apply_diversity_selection(self, results: List[RerankedResult], k: int) -> List[RerankedResult]:
        """Apply Maximal Marginal Relevance (MMR) for diversity"""
        if not results or k <= 0:
            return []
        
        if len(results) <= k:
            return results
        
        # Simple diversity mechanism based on content similarity and metadata diversity
        selected = []
        remaining = results.copy()
        
        # Always select the highest scoring result first
        if remaining:
            selected.append(remaining.pop(0))
        
        # Select remaining results balancing relevance and diversity
        while len(selected) < k and remaining:
            best_idx = 0
            best_score = -1
            
            for i, candidate in enumerate(remaining):
                # Relevance score
                relevance = candidate.combined_score
                
                # Diversity score (lower similarity = higher diversity)
                diversity = self._calculate_diversity_score(candidate, selected)
                
                # Combined score using lambda parameter
                combined = (1 - self.diversity_lambda) * relevance + self.diversity_lambda * diversity
                
                if combined > best_score:
                    best_score = combined
                    best_idx = i
            
            selected.append(remaining.pop(best_idx))
        
        # Update ranks
        for i, result in enumerate(selected):
            result.rank = i + 1
        
        logger.info(f"🎯 Diversity selection: {len(results)} → {len(selected)} results")
        return selected
    
    def _calculate_diversity_score(self, candidate: RerankedResult, selected: List[RerankedResult]) -> float:
        """Calculate diversity score for a candidate against already selected results"""
        if not selected:
            return 1.0
        
        min_diversity = 1.0
        
        for selected_result in selected:
            # Content-based diversity (simple word overlap)
            content_similarity = self._calculate_content_similarity(candidate.content, selected_result.content)
            
            # Metadata-based diversity
            metadata_similarity = self._calculate_metadata_similarity(candidate.metadata, selected_result.metadata)
            
            # Overall similarity (lower is more diverse)
            overall_similarity = 0.7 * content_similarity + 0.3 * metadata_similarity
            diversity = 1.0 - overall_similarity
            
            min_diversity = min(min_diversity, diversity)
        
        return min_diversity
    
    def _calculate_content_similarity(self, content1: str, content2: str) -> float:
        """Calculate simple word-based content similarity"""
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_metadata_similarity(self, meta1: Dict, meta2: Dict) -> float:
        """Calculate metadata-based similarity"""
        if not meta1 or not meta2:
            return 0.0
        
        # Check policy type similarity
        policy1 = meta1.get('policy_type', '')
        policy2 = meta2.get('policy_type', '')
        
        if policy1 and policy2:
            return 1.0 if policy1 == policy2 else 0.0
        
        return 0.0
    
    def _convert_to_reranked_results(self, results: List[Dict]) -> List[RerankedResult]:
        """Convert standard results to RerankedResult format"""
        reranked_results = []
        for i, result in enumerate(results):
            reranked_results.append(
                RerankedResult(
                    content=result['content'],
                    metadata=result.get('metadata', {}),
                    embedding_score=result.get('score', 0.5),
                    rerank_score=0.0,  # No reranking applied
                    combined_score=result.get('score', 0.5),
                    rank=i + 1
                )
            )
        return reranked_results
    
    def get_pipeline_stats(self) -> Dict:
        """Get statistics about the pipeline components"""
        stats = {
            "documents_indexed": len(self.embedding_store.documents) if hasattr(self.embedding_store, 'documents') else 0,
            "embedding_model": self.embedding_store.model_name,
            "reranker_available": self.reranker is not None,
            "top_k_retrieval": self.top_k_retrieval,
            "top_k_final": self.top_k_final
        }
        
        if self.reranker:
            stats.update({
                "reranker_model": self.reranker.model_name,
                "embedding_weight": self.reranker.embedding_weight,
                "rerank_weight": self.reranker.rerank_weight
            })
        
        return stats

def test_enhanced_pipeline():
    """Test the complete enhanced retrieval pipeline"""
    print("🧪 Testing Enhanced Retrieval Pipeline...")
    
    # Initialize pipeline
    try:
        pipeline = EnhancedRetrievalPipeline(
            top_k_retrieval=10,
            top_k_final=3,
            embedding_weight=0.4,
            rerank_weight=0.6
        )
    except Exception as e:
        print(f"❌ Failed to initialize pipeline: {e}")
        return
    
    # Test queries
    test_queries = [
        "What does vehicle insurance cover for accidents?",
        "How do I file a health insurance claim?",
        "What are the exclusions in life insurance policies?",
        "Premium calculation for motor insurance"
    ]
    
    print(f"\n📊 Pipeline Statistics:")
    stats = pipeline.get_pipeline_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print(f"\n🔍 Testing with {len(test_queries)} queries...")
    print("=" * 80)
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-" * 40)
        
        try:
            results = pipeline.retrieve(query)
            
            if results:
                for i, result in enumerate(results, 1):
                    print(f"Rank {i}: Score {result.combined_score:.3f} "
                          f"(Emb: {result.embedding_score:.2f}, Rerank: {result.rerank_score:.2f})")
                    print(f"Content: {result.content[:100]}...")
                    print(f"Metadata: {result.metadata}")
                    print()
            else:
                print("No results found")
                
        except Exception as e:
            print(f"Error processing query: {e}")
        
        print("-" * 40)
    
    print("✅ Enhanced pipeline testing completed")

if __name__ == "__main__":
    test_enhanced_pipeline()
