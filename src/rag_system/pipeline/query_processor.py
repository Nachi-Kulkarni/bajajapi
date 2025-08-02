"""
Query Preprocessing and Filtered Retrieval System
Preprocesses user queries, extracts metadata, and combines retrieval with filtering.
"""

from typing import List, Dict, Any
from rag_system.pipeline.metadata_extractor import InsuranceMetadataExtractor
from rag_system.pipeline.metadata_aware_filtering import MetadataAwareFiltering
from rag_system.embeddings.embedding_service import OllamaEmbeddingService, EmbeddingRequest, EmbeddingResult
from rag_system.embeddings.vector_database import FAISSVectorDatabase, SearchResult

class QueryPreprocessor:
    """
    Prepares queries by extracting potential metadata and formatting query text.
    """
    
    def __init__(self):
        self.extractor = InsuranceMetadataExtractor()

    def preprocess_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze and extract metadata from query
        
        Args:
            query: The search query entered by the user.
            
        Returns:
            Extracted metadata and processed query text.
        """
        metadata = self.extractor.extract_metadata(query)
        return metadata
    
    def preprocess(self, query: str) -> str:
        """
        Simple preprocessing method that cleans and normalizes the query
        
        Args:
            query: The search query entered by the user.
            
        Returns:
            Cleaned and normalized query string.
        """
        # Basic query cleaning
        cleaned_query = query.strip().lower()
        # Remove extra whitespace
        cleaned_query = ' '.join(cleaned_query.split())
        return cleaned_query

class FilteredRetrievalSystem:
    """
    Combines document retrieval with metadata filtering to improve search relevance.
    """
    
    def __init__(self, vector_db: FAISSVectorDatabase, embedding_service: OllamaEmbeddingService):
        self.vector_db = vector_db
        self.embedding_service = embedding_service
        self.metadata_filter = MetadataAwareFiltering(vector_db)

    def retrieve_with_filtering(self, query: str, filter_query: Dict[str, Any], top_k: int = 10) -> List[SearchResult]:
        """
        Retrieve documents matching the query and metadata filter.
        
        Args:
            query: The search query entered by the user.
            filter_query: Metadata filter criteria.
            top_k: Number of top results to return.
            
        Returns:
            Filtered and reranked list of top search results.
        """
        # Generate embedding for query
        query_embedding = self.embedding_service.get_single_embedding(query)
        if not query_embedding:
            print("Failed to generate query embedding.")
            return []

        # Retrieve top results based on vector similarity
        search_results = self.vector_db.search(query_embedding, top_k=top_k)

        # Apply metadata-aware filtering
        filtered_results = self.metadata_filter.filter_results(search_results, filter_query)

        return filtered_results

# Example Usage
if __name__ == "__main__":
    vector_db = FAISSVectorDatabase()
    embedding_service = OllamaEmbeddingService()
    retrieval_system = FilteredRetrievalSystem(vector_db, embedding_service)
    preprocessor = QueryPreprocessor()

    user_query = "Show me health insurance policies covering over ₹500,000 in India."
    print(f"User Query: {user_query}")

    # Extract metadata from query
    extracted_metadata = preprocessor.preprocess_query(user_query)
    print(f"Extracted Metadata: {extracted_metadata}")

    # Retrieve and filter results
    results = retrieval_system.retrieve_with_filtering(user_query, extracted_metadata, top_k=5)
    for result in results:
        print(f"Document: {result.metadata['document_name']}, Score: {result.similarity_score}")
