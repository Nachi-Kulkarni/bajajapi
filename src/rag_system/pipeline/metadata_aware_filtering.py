"""
Metadata-Aware Filtering Logic
Combines vector embeddings with metadata to filter and rerank results.
"""

from typing import List, Dict, Any, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from ..metadata.metadata_schema import InsuranceMetadataSchema, MetadataFilter, PolicyType, Region
from ..embeddings.vector_database import FAISSVectorDatabase, SearchResult
from ..embeddings.embedding_service import EmbeddingResult, OllamaEmbeddingService

class MetadataAwareFiltering:
    """
    Metadata filtering and reranking system.
    """
    
    def __init__(self, vector_db: FAISSVectorDatabase):
        self.vector_db = vector_db
        self.filter = MetadataFilter()

    def filter_results(self,
                       search_results: List[SearchResult],
                       filter_query: Dict[str, Any]) -> List[SearchResult]:
        """
        Filter and rerank search results based on metadata.
        
        Args:
            search_results: List of SearchResult objects from vector search.
            filter_query: Dictionary of metadata filter criteria.
            
        Returns:
            Filtered and reranked list of SearchResult objects.
        """
        filtered_results = []
        
        for result in search_results:
            # Validate and convert metadata for filter compatibility
            metadata_dict = result.metadata
            
            try:
                validated_metadata = InsuranceMetadataSchema(
                    document_id=metadata_dict.get("document_id", result.chunk_id),
                    filename=metadata_dict.get("document_name", "unknown"),
                    policy_type=metadata_dict.get("policy_type", "unknown"),
                    max_coverage=metadata_dict.get("max_coverage"),
                    region=metadata_dict.get("region", "unknown")
                )
            except Exception as e:
                print(f"Metadata validation failed for {metadata_dict}: {e}")
                continue
            
            # Apply the filter
            if self.filter.match_metadata(validated_metadata, filter_query):
                # Calculate enhanced relevance score
                enhanced_score = self.calculate_relevance_score(result, validated_metadata, filter_query)
                
                # Create new result with enhanced score
                enhanced_result = SearchResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    metadata=result.metadata,
                    similarity_score=enhanced_score,
                    distance=result.distance
                )
                filtered_results.append(enhanced_result)

        # Sort based on enhanced relevance score
        filtered_results.sort(key=lambda x: x.similarity_score, reverse=True)
        return filtered_results

    def calculate_relevance_score(self, result: SearchResult, 
                                validated_metadata: InsuranceMetadataSchema,
                                filter_query: Dict[str, Any]) -> float:
        """
        Calculate enhanced relevance score based on metadata match.
        
        Args:
            result: Original search result.
            validated_metadata: Validated metadata schema.
            filter_query: Dictionary of metadata filter criteria.
            
        Returns:
            Enhanced relevance score as a float.
        """
        base_score = result.similarity_score
        boost = 0.0

        # Policy type boost
        if 'policy_type' in filter_query:
            target_types = filter_query['policy_type']
            policy_type_value = validated_metadata.policy_type.value if hasattr(validated_metadata.policy_type, 'value') else str(validated_metadata.policy_type)
            if isinstance(target_types, list) and policy_type_value in target_types:
                boost += 0.1
            elif policy_type_value == target_types:
                boost += 0.1

        # Coverage amount boost
        if 'coverage_range' in filter_query and validated_metadata.max_coverage:
            coverage_range = filter_query['coverage_range']
            min_coverage = coverage_range.get('min', 0)
            max_coverage = coverage_range.get('max', float('inf'))
            
            if min_coverage <= validated_metadata.max_coverage <= max_coverage:
                # Boost based on how well the coverage fits the range
                boost += 0.15

        # Region boost
        if 'region' in filter_query:
            target_regions = filter_query['region']
            region_value = validated_metadata.region.value if hasattr(validated_metadata.region, 'value') else str(validated_metadata.region)
            if isinstance(target_regions, list) and region_value in target_regions:
                boost += 0.05
            elif region_value == target_regions:
                boost += 0.05

        return min(base_score + boost, 1.0)  # Cap at 1.0

# Example usage
if __name__ == "__main__":
    # Assume vector_db and embeddings are available
    vector_db = FAISSVectorDatabase()
    filter_system = MetadataAwareFiltering(vector_db)
    filter_query = {"policy_type": "health", "max_coverage": 50000}
    
    # Assume embeddings is the list of EmbeddingResult
    filtered = filter_system.filter_results(embeddings, filter_query)
    for result in filtered:
        print(f"Document: {result.metadata['document_name']}, Score: {result.similarity_score}")
