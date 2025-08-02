"""
BM25 Retrieval System for Hybrid Search
Implements BM25 indexing and keyword-based retrieval for exact matching
"""

import os
import json
from rank_bm25 import BM25Okapi
from typing import List, Dict
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BM25Retrieval:
    """
    BM25-based retrieval system for keyword matching
    """
    
    def __init__(self, documents: List[Dict] = None):
        self.documents = documents or []
        self.corpus = []
        self.bm25 = None
        
        if self.documents:
            self._build_index()
    
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for BM25: lowercase, tokenize, remove punctuation"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text.split()
    
    def _build_index(self):
        """Build the BM25 index from the documents"""
        logger.info(f"Building BM25 index for {len(self.documents)} documents...")
        
        self.corpus = [
            self._preprocess_text(doc.get('content', '')) for doc in self.documents
        ]
        
        self.bm25 = BM25Okapi(self.corpus)
        logger.info("✓ BM25 index built successfully")
    
    def add_documents(self, documents: List[Dict]):
        """Add documents to the BM25 index"""
        self.documents.extend(documents)
        self._build_index()
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for documents using BM25"""
        if not self.bm25:
            logger.warning("BM25 index not built. Call add_documents() first.")
            return []
        
        tokenized_query = self._preprocess_text(query)
        doc_scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k results
        top_n_indices = sorted(range(len(doc_scores)), key=lambda i: doc_scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_n_indices:
            results.append({
                'content': self.documents[idx].get('content', ''),
                'metadata': self.documents[idx].get('metadata', {}),
                'score': doc_scores[idx]
            })
        
        return results

# --- Test Function ---

def test_bm25_retrieval():
    """Test the BM25 retrieval system"""
    print("🧪 Testing BM25 Retrieval System...")
    
    # Sample documents
    documents = [
        {'content': 'Vehicle insurance covers damage to your car from accidents, theft, and natural disasters.', 'metadata': {'policy_type': 'vehicle'}},
        {'content': 'Health insurance policies provide coverage for medical expenses, hospitalization, and treatment costs.', 'metadata': {'policy_type': 'health'}},
        {'content': 'Motor vehicle policies include third-party liability, own damage coverage, and add-on covers like zero depreciation.', 'metadata': {'policy_type': 'vehicle'}},
        {'content': 'Life insurance provides financial protection to your family in case of your death.', 'metadata': {'policy_type': 'life'}},
    ]
    
    # Initialize BM25 retrieval
    bm25 = BM25Retrieval(documents)
    
    # Test query
    query = "vehicle insurance coverage"
    results = bm25.search(query, top_k=2)
    
    print(f"\n📊 BM25 Search Results for: '{query}'")
    print("=" * 60)
    
    for i, result in enumerate(results, 1):
        print(f"Rank {i} | Score: {result['score']:.2f}")
        print(f"Content: {result['content'][:80]}...")
        print()
    
    print("✅ BM25 retrieval test completed.")

if __name__ == "__main__":
    test_bm25_retrieval()
