"""
Insurance-specific BM25 Scoring System
Implements specialized scoring for insurance documents with exact matching and domain optimization
"""

import re
import logging
from rank_bm25 import BM25Okapi
from typing import List, Dict, Set, Tuple
import math

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class InsuranceBM25Scorer:
    """
    Specialized BM25 scorer for insurance documents with exact match boosting
    """
    
    def __init__(self, 
                 documents: List[Dict] = None,
                 k1: float = 1.2,
                 b: float = 0.75,
                 exact_match_boost: float = 2.0):
        
        self.documents = documents or []
        self.k1 = k1
        self.b = b
        self.exact_match_boost = exact_match_boost
        
        # Insurance-specific terms and patterns
        self.insurance_terms = self._get_insurance_terms()
        self.exact_match_patterns = self._get_exact_match_patterns()
        
        # Build indexes
        self.bm25 = None
        self.exact_match_index = {}
        
        if self.documents:
            self._build_indexes()
    
    def _get_insurance_terms(self) -> Dict[str, List[str]]:
        """Get insurance-specific term mappings"""
        return {
            'policy_types': ['vehicle', 'auto', 'motor', 'health', 'life', 'home', 'travel'],
            'coverage_terms': ['coverage', 'covered', 'protection', 'benefit', 'liability'],
            'claim_terms': ['claim', 'settlement', 'compensation', 'payout'],
            'premium_terms': ['premium', 'payment', 'cost', 'price', 'amount'],
            'damage_terms': ['damage', 'loss', 'theft', 'accident', 'collision']
        }
    
    def _get_exact_match_patterns(self) -> Dict[str, str]:
        """Get patterns for exact matching important terms"""
        return {
            'policy_number': r'policy\s*(?:number|no\.?|#)\s*:?\s*([A-Z0-9\-\/]+)',
            'amount': r'(?:rs\.?|rupees?|inr)\s*([0-9,]+(?:\.[0-9]{2})?)',
            'percentage': r'([0-9]+(?:\.[0-9]+)?)\s*%',
            'date': r'([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
            'phone': r'([0-9]{10}|[0-9]{3}\-[0-9]{3}\-[0-9]{4})'
        }
    
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for BM25 indexing"""
        # Convert to lowercase and remove punctuation
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Tokenize and filter
        tokens = text.split()
        
        # Remove common stopwords but keep insurance-specific terms
        stopwords = {'the', 'is', 'are', 'was', 'were', 'be', 'of', 'in', 'on', 'at', 'to', 'for'}
        tokens = [token for token in tokens if token not in stopwords or len(token) > 2]
        
        return tokens
    
    def _build_exact_match_index(self):
        """Build index for exact pattern matching"""
        logger.info("Building exact match index...")
        
        for doc_idx, doc in enumerate(self.documents):
            content = doc.get('content', '')
            self.exact_match_index[doc_idx] = {}
            
            # Extract exact match patterns
            for pattern_name, pattern in self.exact_match_patterns.items():
                matches = re.findall(pattern, content, re.IGNORECASE)
                if matches:
                    self.exact_match_index[doc_idx][pattern_name] = matches
        
        logger.info("✓ Exact match index built")
    
    def _build_indexes(self):
        """Build both BM25 and exact match indexes"""
        logger.info(f"Building insurance BM25 indexes for {len(self.documents)} documents...")
        
        # Build BM25 index
        corpus = [self._preprocess_text(doc.get('content', '')) for doc in self.documents]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)
        
        # Build exact match index
        self._build_exact_match_index()
        
        logger.info("✓ All indexes built successfully")
    
    def add_documents(self, documents: List[Dict]):
        """Add documents and rebuild indexes"""
        self.documents.extend(documents)
        self._build_indexes()
    
    def _calculate_exact_match_boost(self, query: str, doc_idx: int) -> float:
        """Calculate boost score for exact matches"""
        boost_score = 0.0
        doc_exact_matches = self.exact_match_index.get(doc_idx, {})
        
        # Check for exact pattern matches in query
        for pattern_name, pattern in self.exact_match_patterns.items():
            query_matches = re.findall(pattern, query, re.IGNORECASE)
            if query_matches and pattern_name in doc_exact_matches:
                # Boost if query pattern matches document pattern
                boost_score += self.exact_match_boost
        
        # Check for insurance term matches
        query_lower = query.lower()
        doc_content = self.documents[doc_idx].get('content', '').lower()
        
        for term_type, terms in self.insurance_terms.items():
            for term in terms:
                if term in query_lower and term in doc_content:
                    boost_score += 0.5  # Smaller boost for term matches
        
        return boost_score
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search with BM25 and exact match boosting"""
        if not self.bm25:
            logger.warning("Indexes not built. Call add_documents() first.")
            return []
        
        # Get BM25 scores
        tokenized_query = self._preprocess_text(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Calculate final scores with exact match boosting
        final_scores = []
        for doc_idx, bm25_score in enumerate(bm25_scores):
            exact_boost = self._calculate_exact_match_boost(query, doc_idx)
            final_score = bm25_score + exact_boost
            final_scores.append((doc_idx, final_score, bm25_score, exact_boost))
        
        # Sort by final score
        final_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k results
        results = []
        for doc_idx, final_score, bm25_score, exact_boost in final_scores[:top_k]:
            if final_score > 0:
                results.append({
                    'content': self.documents[doc_idx].get('content', ''),
                    'metadata': self.documents[doc_idx].get('metadata', {}),
                    'score': final_score,
                    'bm25_score': bm25_score,
                    'exact_boost': exact_boost
                })
        
        return results

# --- Test Function ---

def test_insurance_bm25_scorer():
    """Test the insurance BM25 scoring system"""
    print("\n🧪 Testing Insurance BM25 Scoring System...")
    
    # Sample documents with insurance-specific content
    documents = [
        {
            'content': 'Vehicle insurance policy covers damage to your car from accidents, theft, and natural disasters. Premium: Rs. 15,000 annually.',
            'metadata': {'policy_type': 'vehicle', 'premium': 15000}
        },
        {
            'content': 'Health insurance policies provide coverage for medical expenses, hospitalization costs up to Rs. 5,00,000. Premium varies by age.',
            'metadata': {'policy_type': 'health', 'coverage_amount': 500000}
        },
        {
            'content': 'Motor vehicle third-party liability coverage is mandatory. Own damage coverage protects against theft and collision damage.',
            'metadata': {'policy_type': 'vehicle', 'coverage': 'comprehensive'}
        },
        {
            'content': 'Life insurance provides death benefit to beneficiaries. Policy number: LI-2024-001234. Sum assured: Rs. 10,00,000.',
            'metadata': {'policy_type': 'life', 'policy_number': 'LI-2024-001234'}
        }
    ]
    
    # Initialize scorer
    scorer = InsuranceBM25Scorer(documents, exact_match_boost=3.0)
    
    # Test queries
    test_queries = [
        "vehicle theft coverage",
        "Rs. 15,000 premium",
        "policy number LI-2024-001234",
        "health insurance medical expenses"
    ]
    
    for query in test_queries:
        print(f"\n📊 Insurance BM25 Results for: '{query}'")
        print("=" * 70)
        
        results = scorer.search(query, top_k=3)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"Rank {i} | Final Score: {result['score']:.3f} "
                      f"(BM25: {result['bm25_score']:.3f}, Boost: {result['exact_boost']:.3f})")
                print(f"Content: {result['content'][:80]}...")
                print(f"Metadata: {result['metadata']}")
                print()
        else:
            print("No results found")
    
    print("✅ Insurance BM25 scoring test completed.")

if __name__ == "__main__":
    test_insurance_bm25_scorer()
