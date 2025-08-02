"""Complete RAG Pipeline Implementation (Phase 4.2)
Integrates retrieval with generation using DSPy, implements context filtering, citation tracking, and confidence scoring.
"""

import sys
import os
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import re
import hashlib

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import all required components
from rag_system.embeddings.embedding_service import OllamaEmbeddingService
from ..embeddings.vector_database import FAISSVectorDatabase
from rag_system.retrieval.enhanced_bm25_retrieval import EnhancedBM25Retrieval
from rag_system.retrieval.insurance_bm25_scorer import InsuranceBM25Scorer
from rag_system.retrieval.hybrid_score_combiner import HybridScoreCombiner
from rag_system.retrieval.special_case_handlers import SpecialCaseHandler
from rag_system.reranking.dspy_reranker import DspyCrossEncoderReranker
from rag_system.llm.dspy_llm_service import GeminiLLMService
from rag_system.pipeline.document_loader import MarkdownDocumentLoader
from rag_system.pipeline.metadata_extractor import InsuranceMetadataExtractor
from rag_system.pipeline.query_processor import QueryPreprocessor
from rag_system.query_understanding.pipeline import QueryUnderstandingPipeline, QueryUnderstandingResult
from rag_system.query_understanding.config import QueryUnderstandingConfig
from rag_system.query_understanding.intent_classifier import InsuranceIntent, IntentResult

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Data Structures ---

@dataclass
class RetrievalResult:
    """Represents a single retrieval result with all scores and metadata"""
    content: str
    metadata: Dict[str, Any]
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
    hybrid_score: float = 0.0
    relevance_score: float = 0.0
    source_document: str = ""
    page_number: Optional[int] = None
    section_reference: str = ""
    rank: int = 0

@dataclass
class RAGResponse:
    """Complete RAG response with answer, confidence, and citations"""
    answer: str
    confidence: float
    retrieval_confidence: float
    llm_confidence: float
    citations: List[Dict[str, Any]]
    context_used: List[RetrievalResult]
    query_intent: str  # Will store the string value of the intent
    processing_time: float
    metadata: Dict[str, Any]
    # NEW: Query Understanding Integration
    query_understanding: Optional[Dict[str, Any]] = None
    detected_language: Optional[str] = None
    extracted_entities: Optional[List[Dict[str, Any]]] = None
    expanded_query_terms: Optional[List[str]] = None

# --- Context Processing Components ---

class ContextRelevanceFilter:
    """Filters and ranks context based on relevance thresholds"""
    
    def __init__(self, relevance_threshold: float = 0.7, max_context_length: int = 4000):
        self.relevance_threshold = relevance_threshold
        self.max_context_length = max_context_length
        
    def filter_by_relevance(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Filter results by relevance threshold"""
        filtered = [r for r in results if r.hybrid_score >= self.relevance_threshold]
        logger.info(f"Filtered {len(results)} results to {len(filtered)} above threshold {self.relevance_threshold}")
        return filtered
    
    def deduplicate_context(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Remove duplicate or highly similar content"""
        seen_hashes = set()
        deduplicated = []
        
        for result in results:
            # Create content hash for deduplication
            content_hash = hashlib.md5(result.content.encode()).hexdigest()
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                deduplicated.append(result)
        
        logger.info(f"Deduplicated {len(results)} results to {len(deduplicated)} unique items")
        return deduplicated
    
    def rank_and_select_context(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Rank results and select best context within length limits"""
        # Sort by hybrid score
        ranked = sorted(results, key=lambda x: x.hybrid_score, reverse=True)
        
        # Select context within length limits
        selected = []
        total_length = 0
        
        for result in ranked:
            if total_length + len(result.content) <= self.max_context_length:
                selected.append(result)
                total_length += len(result.content)
            else:
                break
        
        # Update ranks
        for i, result in enumerate(selected):
            result.rank = i + 1
        
        logger.info(f"Selected {len(selected)} results with total length {total_length}")
        return selected

class CitationTracker:
    """Tracks sources and creates citations for retrieved documents"""
    
    def __init__(self):
        self.source_map = {}
        
    def track_sources(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Add source tracking information to results"""
        for result in results:
            # Extract source document from metadata
            source_doc = result.metadata.get('document_name', 'unknown')
            result.source_document = source_doc
            
            # Extract page number if available
            page_info = result.metadata.get('page_number')
            if page_info:
                result.page_number = int(page_info)
            
            # Create section reference
            chunk_type = result.metadata.get('chunk_type', '')
            if chunk_type == 'table':
                result.section_reference = f"Table in {source_doc}"
            elif chunk_type == 'heading':
                result.section_reference = f"Section in {source_doc}"
            else:
                result.section_reference = f"Content from {source_doc}"
        
        return results
    
    def create_citations(self, results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        """Create formatted citations from results"""
        citations = []
        
        for i, result in enumerate(results, 1):
            citation = {
                'id': i,
                'source_document': result.source_document,
                'page_number': result.page_number,
                'section_reference': result.section_reference,
                'relevance_score': result.hybrid_score,
                'content_preview': result.content[:100] + '...' if len(result.content) > 100 else result.content
            }
            citations.append(citation)
        
        return citations

class ConfidenceScorer:
    """Calculates confidence scores for retrieval and generation"""
    
    def calculate_retrieval_confidence(self, results: List[RetrievalResult]) -> float:
        """Calculate confidence based on retrieval quality"""
        if not results:
            return 0.0
        
        # Factors for retrieval confidence
        avg_score = sum(r.hybrid_score for r in results) / len(results)
        score_variance = sum((r.hybrid_score - avg_score) ** 2 for r in results) / len(results)
        num_results_factor = min(len(results) / 5.0, 1.0)  # Normalize to max 5 results
        
        # Combine factors
        confidence = (avg_score * 0.6) + (num_results_factor * 0.2) + ((1 - score_variance) * 0.2)
        return max(0.0, min(1.0, confidence))
    
    def estimate_llm_confidence(self, llm_response: Dict[str, Any]) -> float:
        """Estimate LLM response confidence"""
        # Extract confidence from LLM response if available
        llm_confidence = llm_response.get('confidence', 'medium')
        
        # Convert to numeric
        confidence_map = {
            'high': 0.9,
            'medium': 0.7,
            'low': 0.4,
            'very_low': 0.2
        }
        
        if isinstance(llm_confidence, str):
            return confidence_map.get(llm_confidence.lower(), 0.7)
        elif isinstance(llm_confidence, (int, float)):
            return max(0.0, min(1.0, float(llm_confidence)))
        else:
            return 0.7
    
    def calculate_overall_confidence(self, retrieval_conf: float, llm_conf: float) -> float:
        """Calculate overall confidence score"""
        # Weighted combination
        overall = (retrieval_conf * 0.4) + (llm_conf * 0.6)
        return max(0.0, min(1.0, overall))

# --- Main RAG Pipeline ---

class CompleteRAGPipeline:
    """Complete RAG Pipeline integrating all Phase 4.2 requirements"""
    
    def __init__(self, 
                 documents_path: str = "parsed_outputs",
                 vector_db_path: str = "storage/vector_db",
                 relevance_threshold: float = 0.2,
                 max_context_length: int = 4000,
                 top_k_retrieval: int = 10,
                 top_k_final: int = 5,
                 enable_query_understanding: bool = True,
                 query_understanding_config: Optional[QueryUnderstandingConfig] = None):
        
        self.documents_path = documents_path
        self.vector_db_path = vector_db_path
        self.top_k_retrieval = top_k_retrieval
        self.top_k_final = top_k_final
        self.enable_query_understanding = enable_query_understanding
        
        # Initialize components
        logger.info("Initializing Complete RAG Pipeline...")
        
        # Core services
        self.embedding_service = OllamaEmbeddingService()
        self.vector_db = FAISSVectorDatabase(storage_path=self.vector_db_path)
        self.llm_service = GeminiLLMService()
        
        # Load documents for BM25
        self.documents = self._load_documents()
        
        # Unified Retrieval Orchestrator (replaces disconnected components)
        from rag_system.retrieval.unified_retrieval_orchestrator import UnifiedRetrievalOrchestrator
        self.unified_orchestrator = UnifiedRetrievalOrchestrator(
            documents=self.documents,
            vector_db=self.vector_db,
            embedding_service=self.embedding_service,
            top_k_retrieval=self.top_k_retrieval,
            top_k_final=self.top_k_final
        )
        
        # Keep reranker for backward compatibility
        self.reranker = DspyCrossEncoderReranker()
        
        # Pipeline components
        self.query_processor = QueryPreprocessor()
        self.context_filter = ContextRelevanceFilter(relevance_threshold, max_context_length)
        self.citation_tracker = CitationTracker()
        self.confidence_scorer = ConfidenceScorer()
        
        # Query Understanding Pipeline (ENHANCED INTEGRATION)
        if self.enable_query_understanding:
            try:
                # Use provided config or create default
                if query_understanding_config is None:
                    qu_config = QueryUnderstandingConfig()
                else:
                    qu_config = query_understanding_config
                
                self.query_understanding = QueryUnderstandingPipeline(config=qu_config.to_dict())
                self.qu_config = qu_config
                logger.info("✅ Query Understanding Pipeline integrated successfully with full configuration")
                logger.info(f"   - Intent Classification: {qu_config.enable_intent_classification}")
                logger.info(f"   - Entity Extraction: {qu_config.enable_entity_extraction}")
                logger.info(f"   - Query Expansion: {qu_config.enable_query_expansion}")
                logger.info(f"   - Multilingual Support: {qu_config.enable_multilingual}")
            except Exception as e:
                logger.warning(f"Failed to initialize Query Understanding Pipeline: {e}")
                self.enable_query_understanding = False
                self.query_understanding = None
                self.qu_config = None
        else:
            self.query_understanding = None
            self.qu_config = None
        
        logger.info("✅ Complete RAG Pipeline initialized successfully")
    
    def _load_documents(self) -> List[Dict[str, Any]]:
        """Load documents for BM25 indexing"""
        try:
            loader = MarkdownDocumentLoader(self.documents_path)
            insurance_docs = loader.load_all_documents()
            # Convert to format expected by BM25
            documents = []
            for doc in insurance_docs:
                for chunk in doc.chunks:
                    documents.append({
                        'content': chunk.content,
                        'metadata': chunk.metadata,
                        'chunk_id': chunk.chunk_id
                    })
            logger.info(f"Loaded {len(documents)} document chunks for BM25 indexing")
            return documents
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            return []
    
    def _detect_query_intent(self, query: str) -> IntentResult:
        """Detect the intent of the user query using QueryUnderstandingPipeline
        
        This method now uses the sophisticated QueryUnderstandingPipeline instead of 
        basic keyword matching for intent detection.
        """
        try:
            if self.query_understanding and self.enable_query_understanding:
                # Use the QueryUnderstandingPipeline for sophisticated intent detection
                understanding_result = self.query_understanding.process_query(query)
                if understanding_result and understanding_result.intent:
                    logger.info(f"✅ Using QueryUnderstandingPipeline for intent detection: {understanding_result.intent.intent.value}")
                    return understanding_result.intent
            
            # Fallback to basic intent detection if pipeline is unavailable
            logger.warning("⚠️ Using fallback intent detection (QueryUnderstandingPipeline unavailable)")
            query_lower = query.lower()
            
            # Map basic string intents to IntentResult objects
            intent_mapping = {
                'policy_lookup': InsuranceIntent.POLICY_INFO,
                'claims_info': InsuranceIntent.CLAIMS,
                'pricing_info': InsuranceIntent.PRICING,
                'coverage_info': InsuranceIntent.COVERAGE,
                'renewal_info': InsuranceIntent.CUSTOMER_SERVICE,  # Map to closest intent
                'general_inquiry': InsuranceIntent.GENERAL
            }
            
            # Basic keyword matching for fallback
            if any(word in query_lower for word in ['policy number', 'policy id', 'ba-', 'pol-']):
                return IntentResult(
                    intent=InsuranceIntent.POLICY_INFO,
                    confidence=0.6,
                    reasoning="Basic keyword matching for policy information",
                    keywords_matched=['policy'],
                    patterns_matched=['policy_lookup']
                )
            elif any(word in query_lower for word in ['claim', 'claims', 'settlement']):
                return IntentResult(
                    intent=InsuranceIntent.CLAIMS,
                    confidence=0.6,
                    reasoning="Basic keyword matching for claims information",
                    keywords_matched=['claim'],
                    patterns_matched=['claims_info']
                )
            elif any(word in query_lower for word in ['premium', 'cost', 'price', 'rs.', 'rupees']):
                return IntentResult(
                    intent=InsuranceIntent.PRICING,
                    confidence=0.6,
                    reasoning="Basic keyword matching for pricing information",
                    keywords_matched=['premium', 'cost', 'price'],
                    patterns_matched=['pricing_info']
                )
            elif any(word in query_lower for word in ['coverage', 'cover', 'benefit', 'protection']):
                return IntentResult(
                    intent=InsuranceIntent.COVERAGE,
                    confidence=0.6,
                    reasoning="Basic keyword matching for coverage information",
                    keywords_matched=['coverage', 'benefit'],
                    patterns_matched=['coverage_info']
                )
            elif any(word in query_lower for word in ['renew', 'renewal', 'expire', 'expiry']):
                return IntentResult(
                    intent=InsuranceIntent.CUSTOMER_SERVICE,
                    confidence=0.6,
                    reasoning="Basic keyword matching for renewal information",
                    keywords_matched=['renew', 'renewal'],
                    patterns_matched=['renewal_info']
                )
            else:
                return IntentResult(
                    intent=InsuranceIntent.GENERAL,
                    confidence=0.5,
                    reasoning="General inquiry - no specific keywords matched",
                    keywords_matched=[],
                    patterns_matched=['general_inquiry']
                )
                
        except Exception as e:
            logger.error(f"❌ Error in intent detection: {e}")
            return IntentResult(
                intent=InsuranceIntent.GENERAL,
                confidence=0.3,
                reasoning=f"Error in intent detection: {str(e)}",
                keywords_matched=[],
                patterns_matched=[]
            )
    
    def retrieve_context(self, query: str, understanding_result: Optional[QueryUnderstandingResult] = None) -> List[RetrievalResult]:
        """Retrieve and rank context using unified orchestrator with comprehensive query understanding"""
        start_time = time.time()
        
        # Initialize retrieval parameters
        search_query = query
        user_filters = None
        boost_fields = None
        search_strategies = []
        
        if understanding_result:
            logger.info(f"🔍 Enhanced Retrieval with Query Understanding")
            
            # 1. Use normalized query as primary search query
            search_query = understanding_result.normalized_query
            logger.info(f"   📝 Primary Query: {search_query}")
            
            # 2. Get comprehensive retrieval strategy
            retrieval_strategy = self.query_understanding.get_retrieval_strategy(understanding_result)
            user_filters = retrieval_strategy.get('metadata_filters', {})
            boost_fields = retrieval_strategy.get('boost_fields', [])
            search_type = retrieval_strategy.get('search_type', 'hybrid')
            
            logger.info(f"   🎯 Search Type: {search_type}")
            logger.info(f"   🏷️ Metadata Filters: {user_filters}")
            logger.info(f"   📈 Boost Fields: {boost_fields}")
            
            # 3. Add intent-based retrieval enhancements
            intent_type = understanding_result.intent.intent if understanding_result.intent else InsuranceIntent.GENERAL
            intent_confidence = understanding_result.intent.confidence if understanding_result.intent else 0.0
            
            # Intent-specific retrieval strategies
            if intent_type == InsuranceIntent.POLICY_INFO and intent_confidence > 0.6:
                # Boost policy-related fields
                boost_fields.extend(['policy_number', 'policy_type', 'policy_details', 'terms_conditions'])
                user_filters.update({'document_type': 'policy', 'section_type': 'policy_info'})
                search_strategies.append('policy_lookup')
                logger.info(f"   🏛️ Policy-focused retrieval strategy activated")
                
            elif intent_type == InsuranceIntent.CLAIMS and intent_confidence > 0.6:
                # Boost claims-related fields
                boost_fields.extend(['claim_process', 'settlement', 'reimbursement', 'claim_forms'])
                user_filters.update({'document_type': 'claims', 'section_type': 'claims_info'})
                search_strategies.append('claims_lookup')
                logger.info(f"   💰 Claims-focused retrieval strategy activated")
                
            elif intent_type == InsuranceIntent.COVERAGE and intent_confidence > 0.6:
                # Boost coverage-related fields
                boost_fields.extend(['coverage_details', 'benefits', 'protection', 'inclusions', 'exclusions'])
                user_filters.update({'section_type': 'coverage_info'})
                search_strategies.append('coverage_lookup')
                logger.info(f"   🛡️ Coverage-focused retrieval strategy activated")
                
            elif intent_type == InsuranceIntent.PRICING and intent_confidence > 0.6:
                # Boost pricing-related fields
                boost_fields.extend(['premium', 'cost', 'price', 'payment', 'discount'])
                user_filters.update({'section_type': 'pricing_info'})
                search_strategies.append('pricing_lookup')
                logger.info(f"   💵 Pricing-focused retrieval strategy activated")
            
            # 4. Enhance query with expanded terms
            if understanding_result.expanded_query and understanding_result.expanded_query.expanded_terms:
                expanded_terms = understanding_result.expanded_query.expanded_terms[:5]  # Limit to top 5
                enhanced_query = f"{search_query} {' '.join(expanded_terms)}"
                logger.info(f"   🔍 Query expanded with: {', '.join(expanded_terms)}")
                search_query = enhanced_query
            
            # 5. Add entity-based filtering
            if understanding_result.entities:
                entity_filters = {}
                for entity in understanding_result.entities:
                    if entity.entity_type.value == 'policy_number':
                        entity_filters['policy_number'] = entity.normalized_value
                    elif entity.entity_type.value == 'amount':
                        entity_filters['amount_range'] = entity.normalized_value
                    elif entity.entity_type.value == 'date':
                        entity_filters['date_range'] = entity.normalized_value
                
                if entity_filters:
                    user_filters.update(entity_filters)
                    logger.info(f"   🏷️ Entity-based filters added: {entity_filters}")
            
            # 6. Multilingual considerations
            if understanding_result.language_detection and understanding_result.language_detection.detected_language.value != 'english':
                # Add language-specific boost or translation handling
                user_filters['language'] = understanding_result.language_detection.detected_language.value
                logger.info(f"   🌍 Multilingual retrieval for: {understanding_result.language_detection.detected_language.value}")
        
        else:
            logger.info(f"⚠️ Basic Retrieval (no query understanding)")
            search_strategies.append('general_search')
        
        # Use unified orchestrator for intelligent retrieval
        try:
            logger.info(f"🚀 Executing retrieval with strategies: {search_strategies}")
            
            # Enhanced orchestration with query understanding parameters
            orchestration_params = {
                'query': search_query,
                'user_filters': user_filters
            }
            
            orchestration_results = self.unified_orchestrator.orchestrate_retrieval(**orchestration_params)
            
            # Convert OrchestrationResult to RetrievalResult format
            results = []
            for orch_result in orchestration_results:
                result = RetrievalResult(
                    content=orch_result.content,
                    metadata=orch_result.metadata,
                    hybrid_score=orch_result.final_score,
                    dense_score=orch_result.component_scores.get('dense', 0.0),
                    bm25_score=orch_result.component_scores.get('bm25', 0.0),
                    rerank_score=orch_result.component_scores.get('rerank', 0.0),
                    relevance_score=orch_result.confidence,
                    source_document=orch_result.metadata.get('document_name', 'unknown')
                )
                results.append(result)
            
            retrieval_time = time.time() - start_time
            logger.info(f"✅ Context retrieval completed in {retrieval_time:.2f}s with {len(results)} results")
            
            # Log retrieval quality metrics if query understanding was used
            if understanding_result:
                logger.info(f"📊 Enhanced Retrieval Metrics:")
                logger.info(f"   🎯 Intent: {understanding_result.intent.intent.value if understanding_result.intent else 'unknown'}")
                logger.info(f"   🔍 Query Enhancement: {'Yes' if understanding_result.expanded_query else 'No'}")
                logger.info(f"   🏷️ Entity Extraction: {len(understanding_result.entities) if understanding_result.entities else 0} entities")
                logger.info(f"   🌍 Language: {understanding_result.language_detection.detected_language.value if understanding_result.language_detection else 'unknown'}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error in enhanced context retrieval: {str(e)}")
            logger.warning(f"🔄 Falling back to basic retrieval for query: {query}")
            
            # Comprehensive fallback strategy
            try:
                # Try with original query and no filters
                fallback_results = self._fallback_retrieval(search_query)
                logger.info(f"✅ Fallback retrieval successful with {len(fallback_results)} results")
                return fallback_results
                
            except Exception as fallback_error:
                logger.error(f"❌ Fallback retrieval also failed: {str(fallback_error)}")
                # Return empty results as last resort
                logger.warning(f"⚠️ Returning empty results due to complete retrieval failure")
                return []
        
    def _fallback_retrieval(self, query: str) -> List[RetrievalResult]:
        """Fallback retrieval method using basic vector search"""
        logger.info("Using fallback retrieval method")
        
        try:
            embedding = self.embedding_service.get_single_embedding(query)
            if embedding is not None:
                dense_results = self.vector_db.search(embedding, top_k=self.top_k_final)
                
                results = []
                for r in dense_results:
                    result = RetrievalResult(
                        content=r.text,
                        metadata=r.metadata,
                        dense_score=r.similarity_score,
                        hybrid_score=r.similarity_score,
                        source_document=r.metadata.get('document_name', 'unknown')
                    )
                    results.append(result)
                
                return results
            else:
                logger.warning("Fallback retrieval failed - no embedding generated")
                return []
                
        except Exception as e:
            logger.error(f"Fallback retrieval error: {e}")
            return []
        
        # This method now uses the unified orchestrator above
        # The old disconnected retrieval logic has been replaced
        pass
    
    def process_context(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Process and filter retrieved context"""
        if not results:
            return []
        
        # Filter by relevance
        filtered = self.context_filter.filter_by_relevance(results)
        
        # Deduplicate
        deduplicated = self.context_filter.deduplicate_context(filtered)
        
        # Rank and select within context length
        selected = self.context_filter.rank_and_select_context(deduplicated)
        
        # Track sources
        tracked = self.citation_tracker.track_sources(selected)
        
        return tracked
    
    def generate_response(self, query: str, context: List[RetrievalResult], 
                         chat_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """Generate response using LLM with context"""
        if not context:
            # Intelligent fallback response based on query analysis
            fallback_response = self._generate_intelligent_fallback(query)
            return {
                'answer': fallback_response,
                'confidence': 'low',
                'citations': [],
                'error_type': 'no_relevant_context'
            }
        
        # Format context for LLM
        context_text = "\n\n".join([
            f"[{i+1}] {result.content}" 
            for i, result in enumerate(context)
        ])
        
        # Prepare chat history
        if chat_history is None:
            chat_history = []
        
        try:
            # Generate response using DSPy LLM service
            response = self.llm_service.generate_response(
                question=query,
                context=context_text,
                chat_history=chat_history
            )
            
            return response
            
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            error_details = self._categorize_llm_error(e)
            return {
                'answer': f"I encountered a {error_details['category']} while processing your question: {error_details['message']}. Please try rephrasing your question or contact support if the issue persists.",
                'confidence': 'very_low',
                'citations': [],
                'error_type': error_details['category'],
                'error_details': str(e)
            }
    
    def _generate_intelligent_fallback(self, query: str) -> str:
        """Generate intelligent fallback response when no context is found"""
        query_lower = query.lower()
        
        # Analyze query type and provide specific guidance
        if any(word in query_lower for word in ['premium', 'cost', 'price', 'fee', 'payment']):
            return "I couldn't find specific premium information in the available documents. For accurate premium details, please check your policy documents directly, contact your insurance agent, or call customer service. Premium amounts typically depend on coverage type, age, location, and other personal factors."
        
        elif any(word in query_lower for word in ['claim', 'file', 'submit', 'process']):
            return "I couldn't locate specific claim filing procedures in the current documents. For claim assistance, please: 1) Contact your insurance company's claims department directly, 2) Check your policy documents for claim forms, 3) Visit the company's website for online claim submission, or 4) Call the customer service number on your insurance card."
        
        elif any(word in query_lower for word in ['coverage', 'benefit', 'covered', 'include']):
            return "I couldn't find specific coverage details in the available documents. Coverage varies by policy type and individual plans. Please review your policy schedule or summary of benefits document, or contact your insurance provider for detailed coverage information specific to your policy."
        
        elif any(word in query_lower for word in ['policy', 'number', 'id', 'account']):
            return "I couldn't locate policy-specific information in the current documents. Your policy number and account details are typically found on your insurance card, policy documents, or online account. For policy-specific inquiries, please contact customer service with your policy number."
        
        elif any(word in query_lower for word in ['contact', 'phone', 'email', 'address', 'customer service']):
            return "I couldn't find contact information in the available documents. For customer service, please check your insurance card, policy documents, or the company's official website. Most insurance companies have 24/7 customer service lines and online chat support."
        
        else:
            return "I couldn't find relevant information in the available documents to answer your question. This might be because: 1) The information isn't included in the current document set, 2) Your question requires policy-specific details, or 3) The question might benefit from rephrasing. For comprehensive assistance, please contact your insurance provider directly or consult your complete policy documentation."
    
    def query(self, query: str, chat_history: List[Dict[str, str]] = None) -> RAGResponse:
        """Main query method - complete RAG pipeline with integrated query understanding"""
        start_time = time.time()
        
        logger.info(f"Processing query: {query[:100]}...")
        
        # ENHANCED: Process query through QueryUnderstandingPipeline if available
        understanding_result = None
        if self.query_understanding:
            try:
                understanding_result = self.query_understanding.process_query(query)
                
                # Enhanced logging of query understanding results
                if understanding_result:
                    intent_info = understanding_result.intent.intent.value if understanding_result.intent else 'unknown'
                    intent_confidence = understanding_result.intent.confidence if understanding_result.intent else 0.0
                    language_info = understanding_result.language_detection.detected_language.value if understanding_result.language_detection else 'unknown'
                    language_confidence = understanding_result.language_detection.confidence if understanding_result.language_detection else 0.0
                    entities_count = len(understanding_result.entities) if understanding_result.entities else 0
                    expansion_score = understanding_result.expanded_query.expansion_score if understanding_result.expanded_query else 0.0
                    
                    logger.info(f"🧠 Query Understanding Results:")
                    logger.info(f"   📝 Original: {query[:100]}...")
                    logger.info(f"   🔄 Normalized: {understanding_result.normalized_query[:100]}...")
                    logger.info(f"   🎯 Intent: {intent_info} (confidence: {intent_confidence:.2f})")
                    logger.info(f"   🌍 Language: {language_info} (confidence: {language_confidence:.2f})")
                    logger.info(f"   🏷️ Entities: {entities_count} extracted")
                    logger.info(f"   📈 Expansion Score: {expansion_score:.2f}")
                    
                    # Log entities if any
                    if understanding_result.entities:
                        for entity in understanding_result.entities[:3]:  # Log first 3 entities
                            logger.info(f"      - {entity.text} ({entity.entity_type.value}): {entity.normalized_value}")
                        if len(understanding_result.entities) > 3:
                            logger.info(f"      ... and {len(understanding_result.entities) - 3} more entities")
                    
                    # Log expanded terms if any
                    if understanding_result.expanded_query and understanding_result.expanded_query.expanded_terms:
                        expanded_terms = understanding_result.expanded_query.expanded_terms[:5]  # First 5 terms
                        logger.info(f"   🔍 Expanded Terms: {', '.join(expanded_terms)}")
                        
            except Exception as e:
                logger.warning(f"❌ Query understanding failed: {e}")
                understanding_result = None
        
        # Preprocess query (fallback processing)
        processed_query = self.query_processor.preprocess(query)
        
        # Detect intent (use understanding result if available, otherwise use enhanced detection)
        if understanding_result and understanding_result.intent:
            intent = understanding_result.intent
            logger.info(f"✅ Using sophisticated intent classification: {intent.intent.value}")
        else:
            # Use the enhanced _detect_query_intent method which now uses QueryUnderstandingPipeline
            intent = self._detect_query_intent(processed_query)
            logger.info(f"✅ Using enhanced intent detection: {intent.intent.value} (confidence: {intent.confidence:.2f})")
        
        # Retrieve context with understanding result
        raw_results = self.retrieve_context(processed_query, understanding_result)
        
        # Process context
        processed_context = self.process_context(raw_results)
        
        # Generate response
        llm_response = self.generate_response(processed_query, processed_context, chat_history)
        
        # Calculate confidence scores
        retrieval_confidence = self.confidence_scorer.calculate_retrieval_confidence(processed_context)
        llm_confidence = self.confidence_scorer.estimate_llm_confidence(llm_response)
        overall_confidence = self.confidence_scorer.calculate_overall_confidence(
            retrieval_confidence, llm_confidence
        )
        
        # Create citations
        citations = self.citation_tracker.create_citations(processed_context)
        
        # Processing time
        processing_time = time.time() - start_time
        
        # Create response
        response = RAGResponse(
            answer=llm_response.get('answer', 'No answer generated'),
            confidence=overall_confidence,
            retrieval_confidence=retrieval_confidence,
            llm_confidence=llm_confidence,
            citations=citations,
            context_used=processed_context,
            query_intent=intent.intent.value if hasattr(intent, 'intent') else str(intent),
            processing_time=processing_time,
            metadata={
                'processed_query': processed_query,
                'original_query': query,
                'num_results_retrieved': len(raw_results),
                'num_results_used': len(processed_context),
                'llm_response_metadata': llm_response
            },
            # NEW: Include query understanding metadata
            query_understanding=understanding_result.__dict__ if understanding_result else None,
            detected_language=understanding_result.language_detection.detected_language if understanding_result and understanding_result.language_detection else None,
            extracted_entities=understanding_result.entities if understanding_result else None,
            expanded_query_terms=understanding_result.expanded_query.expanded_terms if understanding_result and understanding_result.expanded_query else None
        )
        
        logger.info(f"Query processed in {processing_time:.2f}s with confidence {overall_confidence:.2f}")
        return response
    
    def _categorize_llm_error(self, error: Exception) -> Dict[str, str]:
        """Categorize LLM errors to provide specific user feedback"""
        error_str = str(error).lower()
        
        if 'timeout' in error_str or 'connection' in error_str:
            return {
                'category': 'connection_error',
                'message': 'connection timeout or network issue with the AI service'
            }
        elif 'rate limit' in error_str or 'quota' in error_str:
            return {
                'category': 'rate_limit_error', 
                'message': 'AI service rate limit exceeded, please try again in a moment'
            }
        elif 'authentication' in error_str or 'api key' in error_str:
            return {
                'category': 'authentication_error',
                'message': 'AI service authentication issue'
            }
        elif 'memory' in error_str or 'oom' in error_str:
            return {
                'category': 'memory_error',
                'message': 'insufficient memory to process this request, try with a shorter question or document'
            }
        else:
            return {
                'category': 'processing_error',
                'message': 'unexpected error during AI processing'
            }

# --- Testing Functions ---

def test_complete_rag_pipeline():
    """Test the complete RAG pipeline"""
    print("\n=== Testing Complete RAG Pipeline ===")
    
    try:
        # Initialize pipeline
        pipeline = CompleteRAGPipeline(
            documents_path="parsed_outputs",
            vector_db_path="storage/vector_db",
            relevance_threshold=0.2,
            max_context_length=3000
        )
        
        # Test queries
        test_queries = [
            "What is the premium for health insurance?",
            "How do I file a claim?",
            "What are the coverage benefits?",
            "Policy number BA-123456789"
        ]
        
        for query in test_queries:
            print(f"\n--- Query: {query} ---")
            
            response = pipeline.query(query)
            
            print(f"Intent: {response.query_intent}")
            print(f"Answer: {response.answer[:200]}...")
            print(f"Confidence: {response.confidence:.2f}")
            print(f"Citations: {len(response.citations)}")
            print(f"Processing time: {response.processing_time:.2f}s")
            
            if response.citations:
                print("Top citation:")
                print(f"  - {response.citations[0]['source_document']}")
                print(f"  - Score: {response.citations[0]['relevance_score']:.2f}")
        
        print("\n✅ Complete RAG Pipeline test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_complete_rag_pipeline()