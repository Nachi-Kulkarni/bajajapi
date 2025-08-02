"""
Unified Retrieval Orchestrator
Coordinates all sophisticated retrieval components into a cohesive, intelligent system
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import time

# Import all retrieval components
from .bm25_retrieval import BM25Retrieval
from .enhanced_bm25_retrieval import EnhancedBM25Retrieval
from .insurance_bm25_scorer import InsuranceBM25Scorer
from .special_case_handlers import SpecialCaseHandler
from .hybrid_score_combiner import HybridScoreCombiner
from ..pipeline.metadata_aware_filtering import MetadataAwareFiltering
from ..embeddings.vector_database import FAISSVectorDatabase, SearchResult
from ..embeddings.embedding_service import OllamaEmbeddingService
from ..reranking.dspy_reranker import DspyCrossEncoderReranker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryType(Enum):
    """Query classification for routing decisions"""
    POLICY_LOOKUP = "policy_lookup"
    TECHNICAL_TERM = "technical_term"
    DATE_AMOUNT = "date_amount"
    CLAUSE_REFERENCE = "clause_reference"
    COVERAGE_INQUIRY = "coverage_inquiry"
    CLAIMS_PROCESS = "claims_process"
    GENERAL_INQUIRY = "general_inquiry"

class RetrievalStrategy(Enum):
    """Retrieval strategy based on query analysis"""
    SPECIAL_CASE_ONLY = "special_case_only"
    HYBRID_SPECIAL = "hybrid_special"
    HYBRID_DENSE_BM25 = "hybrid_dense_bm25"
    INSURANCE_FOCUSED = "insurance_focused"
    COMPREHENSIVE = "comprehensive"
    METADATA_FILTERED = "metadata_filtered"

@dataclass
class OrchestrationResult:
    """Result from the unified orchestrator"""
    content: str
    metadata: Dict[str, Any]
    final_score: float
    component_scores: Dict[str, float]
    retrieval_path: List[str]
    confidence: float
    source_components: List[str]
    processing_time: float

@dataclass
class QueryAnalysisResult:
    """Result of query analysis with confidence scores"""
    query_type: QueryType
    strategy: RetrievalStrategy
    metadata_hints: Dict[str, Any]
    special_case_confidence: float
    detected_entities: Dict[str, List[str]]
    should_boost_special_cases: bool

@dataclass
class RetrievalResult:
    """Simple result structure for boosting"""
    content: str
    score: float
    metadata: Dict[str, Any]
    source: str

class SpecialCaseBooster:
    """Boosts retrieval results that contain detected special entities"""
    
    def __init__(self):
        self.boost_factors = {
            'policy_numbers': 2.0,
            'clauses': 1.8,
            'dates': 1.5,
            'amounts': 1.5,
            'technical_terms': 1.3
        }
    
    def boost_results(self, results: List[RetrievalResult], detected_entities: Dict[str, List[str]]) -> List[RetrievalResult]:
        """Apply boosting to results based on detected entities"""
        if not any(detected_entities.values()):
            return results
        
        boosted_results = []
        for result in results:
            content_lower = result.content.lower()
            boost_factor = 1.0
            
            # Check for entity matches in content
            for entity_type, entities in detected_entities.items():
                if entities and entity_type in self.boost_factors:
                    for entity in entities:
                        if isinstance(entity, str) and entity.lower() in content_lower:
                            boost_factor *= self.boost_factors[entity_type]
                            break  # Only boost once per entity type
            
            # Apply boost to score
            boosted_score = result.score * boost_factor
            boosted_result = RetrievalResult(
                content=result.content,
                score=boosted_score,
                metadata=result.metadata,
                source=result.source
            )
            boosted_results.append(boosted_result)
        
        # Re-sort by boosted scores
        return sorted(boosted_results, key=lambda x: x.score, reverse=True)

class QueryAnalyzer:
    """Enhanced analyzer with flexible pattern matching and confidence scoring"""
    
    def __init__(self):
        # More flexible policy patterns
        self.policy_patterns = [
            r'[A-Z]{2,4}-[A-Z0-9]{2,4}-[0-9]{4}-[0-9]{2,}',  # Enhanced pattern
            r'[A-Z]{2,3}-[0-9]{6,}',  # Simplified pattern
            r'policy\s+(?:number|id|no\.?)\s*:?\s*([A-Z0-9-]+)',
            r'pol\s*[#:]?\s*([A-Z0-9-]+)'
        ]
        
        self.technical_terms = [
            'deductible', 'underwriting', 'actuarial', 'subrogation',
            'reinsurance', 'endorsement', 'exclusion', 'indemnity',
            'premium', 'coverage', 'claim', 'settlement', 'liability'
        ]
        
        # Enhanced date and amount patterns
        self.date_amount_patterns = [
            r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',
            r'(?:rs\.?|inr|rupees?)\s*([,\d]+\.?\d*)',
            r'\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)',
            r'amount\s*:?\s*(?:rs\.?|inr)?\s*([,\d]+)'
        ]
        
        self.clause_patterns = [
            r'(clause|section|part|article)\s+([A-Z0-9\.]+)',
            r'(para|paragraph)\s+([0-9\.]+)',
            r'section\s+([IVX0-9\.]+)'
        ]
    
    def analyze_query(self, query: str) -> QueryAnalysisResult:
        """Enhanced query analysis with confidence scoring and entity detection"""
        import re
        
        query_lower = query.lower()
        metadata_hints = {}
        detected_entities = {
            'policy_numbers': [],
            'dates': [],
            'amounts': [],
            'clauses': [],
            'technical_terms': []
        }
        
        # Policy number detection with confidence
        policy_confidence = 0.0
        for pattern in self.policy_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            if matches:
                detected_entities['policy_numbers'].extend(matches)
                policy_confidence = max(policy_confidence, 0.9 if len(matches[0]) > 8 else 0.7)
        
        # Clause reference detection
        clause_confidence = 0.0
        for pattern in self.clause_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            if matches:
                detected_entities['clauses'].extend([f"{m[0]} {m[1]}" for m in matches])
                clause_confidence = 0.8
        
        # Date and amount detection
        date_amount_confidence = 0.0
        for pattern in self.date_amount_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            if matches:
                if 'rs' in pattern or 'inr' in pattern or 'amount' in pattern:
                    detected_entities['amounts'].extend(matches)
                else:
                    detected_entities['dates'].extend(matches)
                date_amount_confidence = max(date_amount_confidence, 0.7)
        
        # Technical terminology detection
        tech_confidence = 0.0
        for term in self.technical_terms:
            if term in query_lower:
                detected_entities['technical_terms'].append(term)
                tech_confidence = max(tech_confidence, 0.6)
        
        # Extract metadata hints for filtering
        if 'health' in query_lower:
            metadata_hints['policy_type'] = 'health'
        elif 'vehicle' in query_lower or 'motor' in query_lower:
            metadata_hints['policy_type'] = 'vehicle'
        elif 'life' in query_lower:
            metadata_hints['policy_type'] = 'life'
        
        # Determine primary strategy based on highest confidence
        max_confidence = max(policy_confidence, clause_confidence, date_amount_confidence)
        
        if policy_confidence == max_confidence and policy_confidence > 0.5:
            query_type = QueryType.POLICY_LOOKUP
            strategy = RetrievalStrategy.HYBRID_SPECIAL if tech_confidence > 0.3 else RetrievalStrategy.SPECIAL_CASE_ONLY
        elif clause_confidence == max_confidence and clause_confidence > 0.5:
            query_type = QueryType.CLAUSE_REFERENCE
            strategy = RetrievalStrategy.HYBRID_SPECIAL if tech_confidence > 0.3 else RetrievalStrategy.SPECIAL_CASE_ONLY
        elif date_amount_confidence == max_confidence and date_amount_confidence > 0.5:
            query_type = QueryType.DATE_AMOUNT
            strategy = RetrievalStrategy.HYBRID_SPECIAL if tech_confidence > 0.3 else RetrievalStrategy.SPECIAL_CASE_ONLY
        elif tech_confidence > 0.4:
            query_type = QueryType.TECHNICAL_TERM
            strategy = RetrievalStrategy.INSURANCE_FOCUSED
        else:
            # Coverage and claims detection
            coverage_keywords = ['coverage', 'cover', 'benefit', 'protection']
            claims_keywords = ['claim', 'claims', 'settlement']
            
            if any(keyword in query_lower for keyword in coverage_keywords):
                query_type = QueryType.COVERAGE_INQUIRY
                strategy = RetrievalStrategy.METADATA_FILTERED if metadata_hints else RetrievalStrategy.COMPREHENSIVE
            elif any(keyword in query_lower for keyword in claims_keywords):
                query_type = QueryType.CLAIMS_PROCESS
                strategy = RetrievalStrategy.INSURANCE_FOCUSED
            else:
                query_type = QueryType.GENERAL_INQUIRY
                strategy = RetrievalStrategy.METADATA_FILTERED if metadata_hints else RetrievalStrategy.COMPREHENSIVE
        
        # Always boost if we detected special entities
        should_boost = any(detected_entities.values())
        
        return QueryAnalysisResult(
            query_type=query_type,
            strategy=strategy,
            metadata_hints=metadata_hints,
            special_case_confidence=max_confidence,
            detected_entities=detected_entities,
            should_boost_special_cases=should_boost
        )

class UnifiedRetrievalOrchestrator:
    """
    Unified orchestrator that intelligently coordinates all retrieval components
    based on query analysis and retrieval strategy
    """
    
    def __init__(self, 
                 documents: List[Dict[str, Any]],
                 vector_db: FAISSVectorDatabase,
                 embedding_service: OllamaEmbeddingService,
                 top_k_retrieval: int = 20,
                 top_k_final: int = 5):
        
        self.documents = documents
        self.vector_db = vector_db
        self.embedding_service = embedding_service
        self.top_k_retrieval = top_k_retrieval
        self.top_k_final = top_k_final
        
        # Initialize all retrieval components
        logger.info("Initializing Unified Retrieval Orchestrator...")
        
        # Core retrieval components
        self.bm25_retrieval = BM25Retrieval(documents)
        self.enhanced_bm25 = EnhancedBM25Retrieval(documents)
        self.insurance_bm25 = InsuranceBM25Scorer(documents)
        self.special_handlers = SpecialCaseHandler(documents)
        self.special_booster = SpecialCaseBooster()
        
        # Scoring and filtering components
        self.hybrid_combiner = HybridScoreCombiner(
            dense_weight=0.4,
            bm25_weight=0.3,
            rerank_weight=0.3
        )
        self.metadata_filter = MetadataAwareFiltering(vector_db)
        self.reranker = DspyCrossEncoderReranker()
        
        # Analysis component
        self.query_analyzer = QueryAnalyzer()
        
        logger.info("✅ Unified Retrieval Orchestrator initialized successfully")
    
    def orchestrate_retrieval(self, query: str, 
                            user_filters: Optional[Dict[str, Any]] = None) -> List[OrchestrationResult]:
        """
        Main orchestration method that coordinates all components
        
        Args:
            query: User query string
            user_filters: Optional user-specified metadata filters
            
        Returns:
            List of OrchestrationResult objects
        """
        start_time = time.time()
        
        # Step 1: Analyze query to determine strategy
        query_analysis = self.query_analyzer.analyze_query(query)
        
        logger.info(f"Query Analysis - Type: {query_analysis.query_type.value}, Strategy: {query_analysis.strategy.value}")
        
        # Combine user filters with metadata hints
        combined_filters = {**(user_filters or {}), **query_analysis.metadata_hints}
        
        # Step 2: Route to appropriate retrieval strategy
        if query_analysis.strategy == RetrievalStrategy.SPECIAL_CASE_ONLY:
            results = self._handle_special_case(query)
        elif query_analysis.strategy == RetrievalStrategy.INSURANCE_FOCUSED:
            results = self._handle_insurance_focused(query, combined_filters)
        elif query_analysis.strategy == RetrievalStrategy.METADATA_FILTERED:
            results = self._handle_metadata_filtered(query, combined_filters)
        elif query_analysis.strategy == RetrievalStrategy.HYBRID_SPECIAL:
             results = self._handle_hybrid_special(query, combined_filters, query_analysis)
        elif query_analysis.strategy == RetrievalStrategy.COMPREHENSIVE:
            results = self._handle_comprehensive(query, combined_filters, query_analysis)
        else:
            results = self._handle_hybrid_dense_bm25(query, combined_filters, query_analysis)
        
        # Step 2.5: Apply special case boosting if detected
        if query_analysis.should_boost_special_cases and results:
             # Convert results to RetrievalResult format for boosting
             retrieval_results = [RetrievalResult(
                 content=r['content'],
                 score=r['score'],
                 metadata=r['metadata'],
                 source=r.get('source_component', 'unknown')
             ) for r in results]
             
             boosted_results = self.special_booster.boost_results(retrieval_results, query_analysis.detected_entities)
             
             # Convert back to dict format
             results = [{
                 'content': r.content,
                 'metadata': r.metadata,
                 'score': r.score,
                 'source_component': r.source,
                 'component_scores': {'boosted_score': r.score}
             } for r in boosted_results]
        
        # Step 3: Post-process and finalize results
        final_results = self._post_process_results(results, query, query_analysis.strategy)
        
        processing_time = time.time() - start_time
        
        # Update processing time in results
        for result in final_results:
            result.processing_time = processing_time
        
        logger.info(f"Orchestration completed in {processing_time:.3f}s, returned {len(final_results)} results")
        
        return final_results[:self.top_k_final]
    
    def _handle_special_case(self, query: str) -> List[Dict[str, Any]]:
        """Handle special case queries using SpecialCaseHandler"""
        logger.info("Routing to Special Case Handler")
        
        special_results = self.special_handlers.delegate(query)
        if special_results:
            return [{
                'content': r['content'],
                'metadata': r['metadata'],
                'score': r['score'],
                'source_component': 'SpecialCaseHandler',
                'match_type': r.get('match_type', 'special'),
                'component_scores': {'special_case': r['score']}
            } for r in special_results]
        
        # Fallback to comprehensive if no special case match
        logger.info("No special case match, falling back to comprehensive search")
        return self._handle_comprehensive(query, {})
    
    def _handle_insurance_focused(self, query: str, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Handle insurance-focused queries using InsuranceBM25Scorer"""
        logger.info("Routing to Insurance-Focused Retrieval")
        
        # Primary: Insurance BM25
        insurance_results = self.insurance_bm25.search(query, top_k=self.top_k_retrieval)
        
        # Secondary: Enhanced BM25 for broader coverage
        enhanced_results = self.enhanced_bm25.search(query, top_k=self.top_k_retrieval // 2)
        
        # Combine and score
        combined_results = []
        
        for r in insurance_results:
            combined_results.append({
                'content': r['content'],
                'metadata': r['metadata'],
                'score': r['score'],
                'source_component': 'InsuranceBM25Scorer',
                'component_scores': {'insurance_bm25': r['score']}
            })
        
        for r in enhanced_results:
            combined_results.append({
                'content': r['content'],
                'metadata': r['metadata'],
                'score': r['score'] * 0.8,  # Slight penalty for secondary source
                'source_component': 'EnhancedBM25Retrieval',
                'component_scores': {'enhanced_bm25': r['score']}
            })
        
        return self._deduplicate_results(combined_results)
    
    def _handle_metadata_filtered(self, query: str, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Handle metadata-filtered queries"""
        logger.info(f"Routing to Metadata-Filtered Retrieval with filters: {filters}")
        
        # Step 1: Get dense retrieval results
        try:
            embedding = self.embedding_service.get_single_embedding(query)
            if embedding is not None:
                dense_results = self.vector_db.search(embedding, top_k=self.top_k_retrieval * 2)
            else:
                dense_results = []
        except Exception as e:
            logger.error(f"Dense retrieval error: {e}")
            dense_results = []
        
        # Step 2: Apply metadata filtering
        if dense_results and filters:
            filtered_results = self.metadata_filter.filter_results(dense_results, filters)
        else:
            filtered_results = dense_results
        
        # Step 3: Enhance with BM25 for keyword matching
        bm25_results = self.enhanced_bm25.search(query, top_k=self.top_k_retrieval // 2)
        
        # Step 4: Combine results
        combined_results = []
        
        for r in filtered_results:
            combined_results.append({
                'content': r.text,
                'metadata': r.metadata,
                'score': r.similarity_score,
                'source_component': 'MetadataAwareFiltering',
                'component_scores': {'dense_filtered': r.similarity_score}
            })
        
        for r in bm25_results:
            combined_results.append({
                'content': r['content'],
                'metadata': r['metadata'],
                'score': r['score'] * 0.7,  # Lower weight for BM25 in filtered context
                'source_component': 'EnhancedBM25Retrieval',
                'component_scores': {'enhanced_bm25': r['score']}
            })
        
        return self._deduplicate_results(combined_results)
    
    def _handle_hybrid_special(self, query: str, filters: Dict[str, Any], query_analysis: QueryAnalysisResult) -> List[Dict[str, Any]]:
        """Handle queries that need both special case and semantic search"""
        logger.info("Routing to Hybrid Special Retrieval")
        
        all_results = []
        
        # Step 1: Get special case results with high priority
        special_results = self.special_handlers.delegate(query)
        if special_results:
            for result in special_results:
                all_results.append({
                    'content': result['content'],
                    'metadata': result['metadata'],
                    'score': result['score'] * 1.5,  # Boost special case results
                    'source_component': 'SpecialCaseHandler',
                    'component_scores': {'special_case': result['score']}
                })
        
        # Step 2: Get semantic search results
        try:
            embedding = self.embedding_service.get_single_embedding(query)
            if embedding is not None:
                semantic_results = self.vector_db.search(embedding, top_k=self.top_k_retrieval)
                
                for result in semantic_results:
                    # Avoid duplicates with special case results
                    content_exists = any(r['content'] == result.text for r in all_results)
                    if not content_exists:
                        all_results.append({
                            'content': result.text,
                            'metadata': result.metadata,
                            'score': result.similarity_score,
                            'source_component': 'SemanticSearch',
                            'component_scores': {'semantic': result.similarity_score}
                        })
        except Exception as e:
            logger.warning(f"Semantic search failed in hybrid special: {e}")
        
        # Step 3: Get BM25 results for additional coverage
        try:
            bm25_results = self.enhanced_bm25.search(query, top_k=self.top_k_retrieval)
            for result in bm25_results:
                content_exists = any(r['content'] == result['content'] for r in all_results)
                if not content_exists:
                    all_results.append({
                        'content': result['content'],
                        'metadata': result['metadata'],
                        'score': result['score'] * 0.8,  # Slightly lower weight
                        'source_component': 'EnhancedBM25Retrieval',
                        'component_scores': {'bm25': result['score']}
                    })
        except Exception as e:
            logger.warning(f"BM25 search failed in hybrid special: {e}")
        
        # Apply metadata filtering if specified
        if filters and all_results:
            # Simple metadata filtering based on filters
            filtered_results = []
            for result in all_results:
                metadata = result.get('metadata', {})
                matches_filter = True
                for key, value in filters.items():
                    if key in metadata and metadata[key] != value:
                        matches_filter = False
                        break
                if matches_filter:
                    filtered_results.append(result)
            all_results = filtered_results if filtered_results else all_results
        
        # Sort by score and return
        all_results.sort(key=lambda x: x['score'], reverse=True)
        return all_results
    
    def _handle_comprehensive(self, query: str, filters: Dict[str, Any], query_analysis: QueryAnalysisResult) -> List[Dict[str, Any]]:
        """Handle comprehensive queries using all components"""
        logger.info("Routing to Comprehensive Retrieval")
        
        # Step 1: Dense retrieval
        try:
            embedding = self.embedding_service.get_single_embedding(query)
            if embedding is not None:
                dense_results = self.vector_db.search(embedding, top_k=self.top_k_retrieval)
            else:
                dense_results = []
        except Exception as e:
            logger.error(f"Dense retrieval error: {e}")
            dense_results = []
        
        # Step 2: Multiple BM25 approaches
        bm25_results = self.bm25_retrieval.search(query, top_k=self.top_k_retrieval)
        enhanced_bm25_results = self.enhanced_bm25.search(query, top_k=self.top_k_retrieval)
        insurance_bm25_results = self.insurance_bm25.search(query, top_k=self.top_k_retrieval)
        
        # Step 3: Use HybridScoreCombiner for optimal combination
        dense_dict = [{'content': r.text, 'score': r.similarity_score, 'metadata': r.metadata} 
                     for r in dense_results]
        
        # Combine all BM25 results with weights
        all_bm25_results = []
        
        # Standard BM25
        for r in bm25_results:
            all_bm25_results.append({
                'content': r['content'],
                'score': r['score'],
                'metadata': r['metadata']
            })
        
        # Enhanced BM25 (higher weight)
        for r in enhanced_bm25_results:
            all_bm25_results.append({
                'content': r['content'],
                'score': r['score'] * 1.1,  # Slight boost
                'metadata': r['metadata']
            })
        
        # Insurance BM25 (highest weight)
        for r in insurance_bm25_results:
            all_bm25_results.append({
                'content': r['content'],
                'score': r['score'] * 1.2,  # Higher boost
                'metadata': r['metadata']
            })
        
        # Step 4: Hybrid combination with dynamic weights
        query_analysis_dict = {
            'query_type': query_analysis.query_type.value if hasattr(query_analysis, 'query_type') else None,
            'detected_entities': query_analysis.detected_entities if hasattr(query_analysis, 'detected_entities') else {}
        }
        hybrid_results = self.hybrid_combiner.combine_scores(
            dense_results=dense_dict,
            bm25_results=all_bm25_results,
            query_analysis=query_analysis_dict
        )
        
        # Step 5: Apply metadata filtering if filters provided
        if filters and dense_results:
            filtered_dense = self.metadata_filter.filter_results(dense_results, filters)
            # Boost filtered results
            for result in hybrid_results:
                for filtered in filtered_dense:
                    if result['content'] == filtered.text:
                        result['score'] *= 1.15  # Boost for metadata match
                        break
        
        return [{
            'content': r['content'],
            'metadata': r['metadata'],
            'score': r['hybrid_score'],
            'source_component': 'HybridScoreCombiner',
            'component_scores': {
                'dense': r.get('dense_score', 0),
                'bm25': r.get('bm25_score', 0),
                'hybrid': r['hybrid_score']
            }
        } for r in hybrid_results]
    
    def _handle_hybrid_dense_bm25(self, query: str, filters: Dict[str, Any], query_analysis: QueryAnalysisResult) -> List[Dict[str, Any]]:
        """Handle hybrid dense + BM25 queries"""
        logger.info("Routing to Hybrid Dense + BM25 Retrieval")
        
        # Dense retrieval
        try:
            embedding = self.embedding_service.get_single_embedding(query)
            if embedding is not None:
                dense_results = self.vector_db.search(embedding, top_k=self.top_k_retrieval)
            else:
                dense_results = []
        except Exception as e:
            logger.error(f"Dense retrieval error: {e}")
            dense_results = []
        
        # Enhanced BM25 retrieval
        bm25_results = self.enhanced_bm25.search(query, top_k=self.top_k_retrieval)
        
        # Hybrid combination with dynamic weights
        dense_dict = [{'content': r.text, 'score': r.similarity_score, 'metadata': r.metadata} 
                     for r in dense_results]
        
        query_analysis_dict = {
            'query_type': query_analysis.query_type.value if hasattr(query_analysis, 'query_type') else None,
            'detected_entities': query_analysis.detected_entities if hasattr(query_analysis, 'detected_entities') else {}
        }
        hybrid_results = self.hybrid_combiner.combine_scores(
            dense_results=dense_dict,
            bm25_results=bm25_results,
            query_analysis=query_analysis_dict
        )
        
        return [{
            'content': r['content'],
            'metadata': r['metadata'],
            'score': r['hybrid_score'],
            'source_component': 'HybridDenseBM25',
            'component_scores': {
                'dense': r.get('dense_score', 0),
                'bm25': r.get('bm25_score', 0),
                'hybrid': r['hybrid_score']
            }
        } for r in hybrid_results]
    
    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate results based on content similarity"""
        if not results:
            return results
        
        deduplicated = []
        seen_content = set()
        
        # Sort by score first
        sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
        
        for result in sorted_results:
            content = result['content']
            # Simple deduplication based on exact content match
            if content not in seen_content:
                seen_content.add(content)
                deduplicated.append(result)
        
        return deduplicated
    
    def _post_process_results(self, results: List[Dict[str, Any]], 
                            query: str, strategy: RetrievalStrategy) -> List[OrchestrationResult]:
        """Post-process results with reranking and confidence scoring"""
        if not results:
            return []
        
        # Step 1: Rerank top results
        top_results = results[:self.top_k_retrieval]
        
        try:
            rerank_input = [{
                'content': r['content'],
                'metadata': r['metadata'],
                'score': r['score']
            } for r in top_results]
            
            reranked = self.reranker.rerank_results(query, rerank_input)
            
            # Update scores with reranking
            for i, result in enumerate(top_results[:len(reranked)]):
                result['rerank_score'] = reranked[i].rerank_score
                # Combine original score with rerank score
                result['final_score'] = (result['score'] * 0.6 + reranked[i].rerank_score * 0.4)
                
        except Exception as e:
            logger.error(f"Reranking error: {e}")
            # Fallback: use original scores
            for result in top_results:
                result['rerank_score'] = result['score']
                result['final_score'] = result['score']
        
        # Ensure all results have final_score (safety check)
        for result in top_results:
            if 'final_score' not in result:
                result['final_score'] = result.get('score', 0.0)
        
        # Step 2: Calculate confidence scores
        final_orchestration_results = []
        
        for result in top_results:
            try:
                # Calculate confidence based on score distribution and source reliability
                confidence = self._calculate_confidence(
                    result['final_score'], 
                    result.get('source_component', 'Unknown'),
                    strategy
                )
                
                # Create retrieval path
                retrieval_path = [strategy.value, result.get('source_component', 'Unknown')]
                if 'match_type' in result:
                    retrieval_path.append(result['match_type'])
                
                # Extract source components
                source_components = [result.get('source_component', 'Unknown')]
                if 'component_scores' in result:
                    source_components.extend(result['component_scores'].keys())
                
                orchestration_result = OrchestrationResult(
                    content=result.get('content', ''),
                    metadata=result.get('metadata', {}),
                    final_score=result['final_score'],
                    component_scores=result.get('component_scores', {}),
                    retrieval_path=retrieval_path,
                    confidence=confidence,
                    source_components=list(set(source_components)),
                    processing_time=0.0  # Will be updated in main method
                )
                
                final_orchestration_results.append(orchestration_result)
                
            except Exception as e:
                logger.error(f"Error creating OrchestrationResult for result: {e}")
                # Create a minimal result to avoid complete failure
                try:
                    minimal_result = OrchestrationResult(
                        content=result.get('content', 'Error processing result'),
                        metadata=result.get('metadata', {}),
                        final_score=result.get('final_score', result.get('score', 0.0)),
                        component_scores={},
                        retrieval_path=[strategy.value, 'Error'],
                        confidence=0.1,
                        source_components=['Error'],
                        processing_time=0.0
                    )
                    final_orchestration_results.append(minimal_result)
                except Exception as inner_e:
                    logger.error(f"Failed to create minimal result: {inner_e}")
                    continue
        
        # Step 3: Sort by final score
        final_orchestration_results.sort(key=lambda x: x.final_score, reverse=True)
        
        return final_orchestration_results
    
    def _calculate_confidence(self, score: float, source_component: str, strategy: RetrievalStrategy) -> float:
        """Calculate confidence score based on various factors"""
        base_confidence = min(score, 1.0)  # Normalize to [0, 1]
        
        # Component reliability weights
        component_weights = {
            'SpecialCaseHandler': 0.95,
            'InsuranceBM25Scorer': 0.90,
            'HybridScoreCombiner': 0.85,
            'MetadataAwareFiltering': 0.80,
            'EnhancedBM25Retrieval': 0.75,
            'HybridDenseBM25': 0.80
        }
        
        # Strategy confidence modifiers
        strategy_modifiers = {
            RetrievalStrategy.SPECIAL_CASE_ONLY: 1.1,
            RetrievalStrategy.INSURANCE_FOCUSED: 1.05,
            RetrievalStrategy.METADATA_FILTERED: 1.0,
            RetrievalStrategy.COMPREHENSIVE: 0.95,
            RetrievalStrategy.HYBRID_DENSE_BM25: 1.0
        }
        
        component_weight = component_weights.get(source_component, 0.70)
        strategy_modifier = strategy_modifiers.get(strategy, 1.0)
        
        confidence = base_confidence * component_weight * strategy_modifier
        
        return min(confidence, 1.0)  # Cap at 1.0
    
    def get_orchestration_stats(self) -> Dict[str, Any]:
        """Get statistics about the orchestrator components"""
        return {
            'components': {
                'bm25_retrieval': 'BM25Retrieval',
                'enhanced_bm25': 'EnhancedBM25Retrieval',
                'insurance_bm25': 'InsuranceBM25Scorer',
                'special_handlers': 'SpecialCaseHandler',
                'hybrid_combiner': 'HybridScoreCombiner',
                'metadata_filter': 'MetadataAwareFiltering',
                'reranker': 'DspyCrossEncoderReranker'
            },
            'query_types': [qt.value for qt in QueryType],
            'strategies': [rs.value for rs in RetrievalStrategy],
            'configuration': {
                'top_k_retrieval': self.top_k_retrieval,
                'top_k_final': self.top_k_final
            }
        }