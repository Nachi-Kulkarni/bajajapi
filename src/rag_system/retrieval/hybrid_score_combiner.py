"""
Hybrid Score Combiner for RAG System
Combines scores from multiple retrieval and ranking stages for a more robust result.
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridScoreCombiner:
    """
    Combines scores from dense retrieval, BM25, and a reranker to produce a final hybrid score.
    """
    
    def __init__(self, 
                 dense_weight: float = 0.4,
                 bm25_weight: float = 0.3,
                 rerank_weight: float = 0.3,
                 normalization_method: str = 'min-max'):
        """
        Initialize the combiner with weights for each score component.
        Args:
            dense_weight (float): Default weight for the dense retrieval score.
            bm25_weight (float): Default weight for the BM25 score.
            rerank_weight (float): Default weight for the reranker score.
            normalization_method (str): Method for score normalization ('min-max' or 'z-score').
        """
        if not np.isclose(dense_weight + bm25_weight + rerank_weight, 1.0):
            raise ValueError("The sum of weights must be 1.0")
            
        self.default_dense_weight = dense_weight
        self.default_bm25_weight = bm25_weight
        self.default_rerank_weight = rerank_weight
        self.normalization_method = normalization_method
        
        logger.info(f"HybridScoreCombiner initialized with default weights: "
                    f"Dense={dense_weight}, BM25={bm25_weight}, Rerank={rerank_weight}")

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to a common scale."""
        if not scores or len(scores) == 1:
            return scores

        scores_arr = np.array(scores)
        
        if self.normalization_method == 'min-max':
            min_score, max_score = scores_arr.min(), scores_arr.max()
            if min_score == max_score:
                return [0.5] * len(scores) # Avoid division by zero
            return ((scores_arr - min_score) / (max_score - min_score)).tolist()
        
        elif self.normalization_method == 'z-score':
            mean, std = scores_arr.mean(), scores_arr.std()
            if std == 0:
                return [0.0] * len(scores)
            return ((scores_arr - mean) / std).tolist()
        
        else:
            raise ValueError(f"Unknown normalization method: {self.normalization_method}")

    def calculate_dynamic_weights(self, query_analysis: Optional[Dict[str, Any]] = None) -> Tuple[float, float, float]:
        """
        Calculate dynamic weights based on query analysis.
        Args:
            query_analysis (Optional[Dict[str, Any]]): Query analysis results for dynamic weighting.
        Returns:
            Tuple[float, float, float]: The weights for dense, BM25, and rerank components.
        """
        if not query_analysis:
            return self.default_dense_weight, self.default_bm25_weight, self.default_rerank_weight
        
        # Start with default weights
        dense_weight = self.default_dense_weight
        bm25_weight = self.default_bm25_weight
        rerank_weight = self.default_rerank_weight
        
        # Extract detected entities from query analysis
        detected_entities = query_analysis.get('detected_entities', {})
        
        # Boost BM25 for technical/exact queries
        bm25_boost = 0.0
        
        # Policy numbers - high BM25 boost for exact matching
        policy_numbers = detected_entities.get('policy_numbers', [])
        if policy_numbers:
            bm25_boost += 0.3
        
        # Technical terms - moderate BM25 boost for keyword matching
        technical_terms = detected_entities.get('technical_terms', [])
        if technical_terms:
            bm25_boost += 0.2
        
        # Clauses - high BM25 boost for exact document matching
        clauses = detected_entities.get('clauses', [])
        if clauses:
            bm25_boost += 0.25
        
        # Dates and amounts - moderate BM25 boost for precision
        dates = detected_entities.get('dates', [])
        amounts = detected_entities.get('amounts', [])
        if dates or amounts:
            bm25_boost += 0.15
        
        # Apply BM25 boost if detected
        if bm25_boost > 0:
            bm25_weight = min(bm25_weight + bm25_boost, 0.7)  # Cap at 0.7
            # Reduce dense weight to compensate
            dense_weight = max(dense_weight - bm25_boost * 0.5, 0.2)  # Min 0.2
        
        # Boost dense for broad conceptual queries (no specific entities)
        query_type = query_analysis.get('query_type', '')
        has_specific_entities = any([
            policy_numbers, technical_terms, clauses, dates, amounts
        ])
        
        if not has_specific_entities or 'coverage_inquiry' in str(query_type) or 'general' in str(query_type):
            dense_weight = min(dense_weight + 0.2, 0.6)  # Cap at 0.6
            bm25_weight = max(bm25_weight - 0.1, 0.2)  # Min 0.2
        
        # Ensure weights sum to 1.0
        total = dense_weight + bm25_weight + rerank_weight
        if not np.isclose(total, 1.0):
            # Normalize while maintaining relative proportions
            dense_weight = dense_weight / total
            bm25_weight = bm25_weight / total
            rerank_weight = rerank_weight / total
        
        return dense_weight, bm25_weight, rerank_weight

    def combine_scores(self, 
                       dense_results: List[Dict],
                       bm25_results: List[Dict],
                       reranked_results: Optional[List[Dict]] = None,
                       query_analysis: Optional[Dict[str, Any]] = None) -> List[Dict]:
        """
        Combine scores from different sources and re-rank the results.

        Args:
            dense_results (List[Dict]): Results from dense retrieval. Expected keys: 'content', 'score'.
            bm25_results (List[Dict]): Results from BM25 retrieval. Expected keys: 'content', 'score'.
            reranked_results (Optional[List[Dict]]): Results from reranker. Expected keys: 'content', 'rerank_score'.
            query_analysis (Optional[Dict[str, Any]]): Query analysis results for dynamic weighting.

        Returns:
            List[Dict]: A list of documents sorted by the combined hybrid score.
        """
        if not dense_results and not bm25_results:
            return []

        # Get dynamic weights based on query analysis
        dense_weight, bm25_weight, rerank_weight = self.calculate_dynamic_weights(query_analysis)
        
        logger.info(f"Using dynamic weights: Dense={dense_weight:.3f}, BM25={bm25_weight:.3f}, Rerank={rerank_weight:.3f}")

        # Create a unified dictionary of documents
        doc_map = {}

        # Process dense results
        for res in dense_results:
            content = res['content']
            if content not in doc_map:
                doc_map[content] = {'dense_score': 0, 'bm25_score': 0, 'rerank_score': 0}
            doc_map[content]['dense_score'] = res.get('score', 0)
            doc_map[content]['metadata'] = res.get('metadata', {})

        # Process BM25 results
        for res in bm25_results:
            content = res['content']
            if content not in doc_map:
                doc_map[content] = {'dense_score': 0, 'bm25_score': 0, 'rerank_score': 0}
            doc_map[content]['bm25_score'] = res.get('score', 0)
        
        # Process reranked results
        if reranked_results:
            for res in reranked_results:
                content = res['content']
                if content in doc_map:
                    doc_map[content]['rerank_score'] = res.get('rerank_score', 0)
        
        # Normalize scores for each component
        dense_scores = self._normalize_scores([d['dense_score'] for d in doc_map.values()])
        bm25_scores = self._normalize_scores([d['bm25_score'] for d in doc_map.values()])
        rerank_scores = self._normalize_scores([d['rerank_score'] for d in doc_map.values()])
        
        # Calculate hybrid score and store results
        combined_results = []
        for i, (content, data) in enumerate(doc_map.items()):
            hybrid_score = (
                dense_weight * dense_scores[i] +
                bm25_weight * bm25_scores[i] +
                rerank_weight * rerank_scores[i]
            )
            
            combined_results.append({
                'content': content,
                'metadata': data.get('metadata', {}),
                'hybrid_score': hybrid_score,
                'weights': {
                    'dense': dense_weight,
                    'bm25': bm25_weight,
                    'rerank': rerank_weight
                },
                'original_scores': {
                    'dense': data['dense_score'],
                    'bm25': data['bm25_score'],
                    'rerank': data['rerank_score']
                }
            })
        
        # Sort by hybrid score in descending order
        combined_results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        return combined_results

# --- Test Function ---

def test_hybrid_score_combiner():
    """Test the HybridScoreCombiner with sample data."""
    print("\n🧪 Testing Hybrid Score Combiner...")

    # Sample data from different retrieval stages
    dense_results = [
        {'content': 'Doc A', 'score': 0.9, 'metadata': {'source': 's1'}},
        {'content': 'Doc B', 'score': 0.8, 'metadata': {'source': 's2'}},
        {'content': 'Doc C', 'score': 0.7, 'metadata': {'source': 's3'}}
    ]
    
    bm25_results = [
        {'content': 'Doc B', 'score': 15.5, 'metadata': {'source': 's2'}},
        {'content': 'Doc A', 'score': 12.0, 'metadata': {'source': 's1'}},
        {'content': 'Doc D', 'score': 10.0, 'metadata': {'source': 's4'}}
    ]
    
    reranked_results = [
        {'content': 'Doc A', 'rerank_score': 0.95, 'metadata': {'source': 's1'}},
        {'content': 'Doc C', 'rerank_score': 0.85, 'metadata': {'source': 's3'}}
    ]
    
    # Initialize combiner with custom weights
    combiner = HybridScoreCombiner(dense_weight=0.5, bm25_weight=0.2, rerank_weight=0.3)
    
    # Combine scores
    final_results = combiner.combine_scores(dense_results, bm25_results, reranked_results)
    
    # Print results
    print("\n📊 Final Hybrid Score Results:")
    print("=" * 70)
    
    for i, res in enumerate(final_results, 1):
        print(f"Rank {i} | Hybrid Score: {res['hybrid_score']:.4f}")
        print(f"  Content: {res['content']} | Metadata: {res['metadata']}")
        print(f"  Original Scores: {res['original_scores']}")
        print()
    
    print("✅ Hybrid score combination test completed.")

if __name__ == "__main__":
    test_hybrid_score_combiner()
