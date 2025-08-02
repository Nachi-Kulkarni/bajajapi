"""
Enhanced BM25 Retrieval with Insurance-specific Terminology Optimization
"""

import re
import logging
from rank_bm25 import BM25Okapi
from typing import List, Dict, Set

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedBM25Retrieval:
    """
    Enhanced BM25 retrieval with stopword filtering and terminology expansion for insurance
    """
    
    def __init__(self, 
                 documents: List[Dict] = None,
                 k1: float = 1.5,
                 b: float = 0.75):
        
        self.documents = documents or []
        self.k1 = k1
        self.b = b
        
        # Insurance-specific stopwords and synonyms
        self.stopwords = self._get_insurance_stopwords()
        self.synonyms = self._get_insurance_synonyms()
        
        # Build index if documents are provided
        self.bm25 = None
        if self.documents:
            self._build_index()
    
    def _get_insurance_stopwords(self) -> Set[str]:
        """Get a set of common insurance stopwords"""
        return {
            'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'of', 'in', 'on', 'at',
            'policy', 'insurance', 'coverage', 'claim', 'premium', 'benefit', 'sum',
            'assured', 'insured', 'insurer', 'company', 'terms', 'conditions'
        }
    
    def _get_insurance_synonyms(self) -> Dict[str, List[str]]:
        """Get a dictionary of common insurance synonyms"""
        return {
            'car': ['vehicle', 'auto', 'motor', 'automobile'],
            'accident': ['collision', 'mishap', 'incident'],
            'stolen': ['theft', 'robbery', 'burglary'],
            'doctor': ['physician', 'medical', 'practitioner'],
            'hospital': ['clinic', 'medical center', 'healthcare'],
            'death': ['demise', 'passing', 'mortality']
        }
    
    def _expand_query(self, query: str) -> str:
        """Expand query with insurance-specific synonyms"""
        expanded_query = query
        for word, synonyms in self.synonyms.items():
            if word in expanded_query.lower():
                expanded_query += " " + " ".join(synonyms)
        return expanded_query
    
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for BM25 with stopword removal"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return [word for word in text.split() if word not in self.stopwords]
    
    def _build_index(self):
        """Build the BM25 index from documents"""
        logger.info(f"Building enhanced BM25 index for {len(self.documents)} documents...")
        corpus = [self._preprocess_text(doc.get('content', '')) for doc in self.documents]
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)
        logger.info("✓ Enhanced BM25 index built successfully")
    
    def add_documents(self, documents: List[Dict]):
        """Add documents to the BM25 index"""
        self.documents.extend(documents)
        self._build_index()
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search with query expansion and BM25"""
        if not self.bm25:
            logger.warning("BM25 index not built. Call add_documents() first.")
            return []
        
        # Expand and preprocess query
        expanded_query = self._expand_query(query)
        tokenized_query = self._preprocess_text(expanded_query)
        
        logger.info(f"Original query: '{query}'")
        logger.info(f"Expanded query: '{expanded_query}'")
        
        # Get BM25 scores
        doc_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top results
        top_n_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_n_indices:
            if doc_scores[idx] > 0:
                results.append({
                    'content': self.documents[idx].get('content', ''),
                    'metadata': self.documents[idx].get('metadata', {}),
                    'score': doc_scores[idx]
                })
        
        return results

# --- Test Function ---

def test_enhanced_bm25_retrieval():
    """Test the enhanced BM25 retrieval system"""
    print("\n🧪 Testing Enhanced BM25 Retrieval System...")
    
    # Sample documents
    documents = [
        {'content': 'Vehicle insurance covers damage to your car from accidents, theft, and natural disasters.', 'metadata': {'policy_type': 'vehicle'}},
        {'content': 'Health insurance policies provide coverage for medical expenses, hospitalization, and treatment costs.', 'metadata': {'policy_type': 'health'}},
        {'content': 'Motor vehicle policies include third-party liability, own damage coverage, and add-on covers like zero depreciation.', 'metadata': {'policy_type': 'vehicle'}},
        {'content': 'Life insurance provides financial protection to your family in case of your death.', 'metadata': {'policy_type': 'life'}},
    ]
    
    # Initialize enhanced BM25
    bm25 = EnhancedBM25Retrieval(documents)
    
    # Test queries
    queries = ["car accident", "hospital expenses", "stolen vehicle"]
    
    for query in queries:
        print(f"\n📊 BM25 Search Results for: '{query}'")
        print("=" * 60)
        
        results = bm25.search(query, top_k=2)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"Rank {i} | Score: {result['score']:.2f}")
                print(f"Content: {result['content'][:80]}...")
        else:
            print("No results found")
        print()
    
    print("✅ Enhanced BM25 retrieval test completed.")

if __name__ == "__main__":
    test_enhanced_bm25_retrieval()
