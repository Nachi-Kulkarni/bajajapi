"""Query Understanding Pipeline"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import logging
from datetime import datetime

from .intent_classifier import IntentClassifier, InsuranceIntent, IntentResult
from .entity_extractor import EntityExtractor, ExtractedEntity
from .query_expander import QueryExpander, ExpandedQuery
from .multilingual_support import MultilingualSupport, Language, LanguageDetectionResult

@dataclass
class QueryUnderstandingResult:
    """Complete result of query understanding pipeline"""
    original_query: str
    normalized_query: str
    language_detection: LanguageDetectionResult
    intent: IntentResult
    entities: List[ExtractedEntity]
    expanded_query: ExpandedQuery
    processing_metadata: Dict[str, Any]
    timestamp: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'original_query': self.original_query,
            'normalized_query': self.normalized_query,
            'language_detection': {
                'detected_language': self.language_detection.detected_language.value,
                'confidence': self.language_detection.confidence,
                'script_analysis': self.language_detection.script_analysis
            },
            'intent': {
                'intent': self.intent.intent.value,
                'confidence': self.intent.confidence,
                'routing_strategy': self.intent.routing_strategy
            },
            'entities': [{
                'text': entity.text,
                'entity_type': entity.entity_type.value,
                'normalized_value': entity.normalized_value,
                'confidence': entity.confidence,
                'start_pos': entity.start_pos,
                'end_pos': entity.end_pos
            } for entity in self.entities],
            'expanded_query': {
                'original_query': self.expanded_query.original_query,
                'expanded_terms': self.expanded_query.expanded_terms,
                'synonyms': self.expanded_query.synonyms,
                'related_terms': self.expanded_query.related_terms,
                'reformulated_queries': self.expanded_query.reformulated_queries,
                'boolean_query': self.expanded_query.boolean_query,
                'expansion_score': self.expanded_query.expansion_score
            },
            'processing_metadata': self.processing_metadata,
            'timestamp': self.timestamp.isoformat()
        }

class QueryUnderstandingPipeline:
    """Main pipeline for query understanding"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the query understanding pipeline"""
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.multilingual_support = MultilingualSupport()
        self.intent_classifier = IntentClassifier()
        self.entity_extractor = EntityExtractor()
        self.query_expander = QueryExpander()
        
        # Pipeline configuration
        self.enable_multilingual = self.config.get('enable_multilingual', True)
        self.enable_intent_classification = self.config.get('enable_intent_classification', True)
        self.enable_entity_extraction = self.config.get('enable_entity_extraction', True)
        self.enable_query_expansion = self.config.get('enable_query_expansion', True)
        
        # Thresholds
        self.min_confidence_threshold = self.config.get('min_confidence_threshold', 0.3)
        self.language_detection_threshold = self.config.get('language_detection_threshold', 0.6)
        
        self.logger.info("Query Understanding Pipeline initialized")
    
    def process_query(self, query: str, context: Optional[Dict[str, Any]] = None) -> QueryUnderstandingResult:
        """Process a query through the complete understanding pipeline"""
        start_time = datetime.now()
        processing_metadata = {
            'pipeline_version': '1.0',
            'components_used': [],
            'processing_time_ms': 0,
            'warnings': [],
            'debug_info': {}
        }
        
        try:
            self.logger.info(f"Processing query: {query[:100]}...")
            
            # Step 1: Language Detection and Multilingual Processing
            if self.enable_multilingual:
                processing_metadata['components_used'].append('multilingual_support')
                multilingual_result = self.multilingual_support.process_multilingual_query(query)
                language_detection = multilingual_result['language_detection']
                normalized_query = multilingual_result['normalized_query']
                
                # Store multilingual debug info
                processing_metadata['debug_info']['multilingual'] = {
                    'original_language': language_detection.detected_language.value,
                    'confidence': language_detection.confidence,
                    'translations_available': list(multilingual_result['translations'].keys())
                }
                
                # Warn if language detection confidence is low
                if language_detection.confidence < self.language_detection_threshold:
                    processing_metadata['warnings'].append(
                        f"Low language detection confidence: {language_detection.confidence:.2f}"
                    )
            else:
                # Create dummy language detection result
                language_detection = LanguageDetectionResult(
                    text=query,
                    detected_language=Language.ENGLISH,
                    confidence=1.0,
                    script_analysis={'latin': 1.0}
                )
                normalized_query = query
            
            # Step 2: Intent Classification
            if self.enable_intent_classification:
                processing_metadata['components_used'].append('intent_classifier')
                intent_result = self.intent_classifier.classify_intent(normalized_query)
                
                processing_metadata['debug_info']['intent'] = {
                    'classified_intent': intent_result.intent.value,
                    'confidence': intent_result.confidence,
                    'reasoning': intent_result.reasoning
                }
                
                # Warn if intent confidence is low
                if intent_result.confidence < self.min_confidence_threshold:
                    processing_metadata['warnings'].append(
                        f"Low intent classification confidence: {intent_result.confidence:.2f}"
                    )
            else:
                # Create dummy intent result
                intent_result = IntentResult(
                    intent=InsuranceIntent.GENERAL,
                    confidence=0.5,
                    reasoning="default classification"
                )
            
            # Step 3: Entity Extraction
            if self.enable_entity_extraction:
                processing_metadata['components_used'].append('entity_extractor')
                entities = self.entity_extractor.extract_entities(normalized_query)
                
                processing_metadata['debug_info']['entities'] = {
                    'total_entities': len(entities),
                    'entity_types': list(set(e.entity_type.value for e in entities)),
                    'high_confidence_entities': len([e for e in entities if e.confidence > 0.8])
                }
            else:
                entities = []
            
            # Step 4: Query Expansion
            if self.enable_query_expansion:
                processing_metadata['components_used'].append('query_expander')
                
                # Use intent and entities to inform expansion
                expansion_context = {
                    'intent': intent_result.intent.value,
                    'entities': [e.normalized_value for e in entities if e.normalized_value],
                    'entity_types': [e.entity_type.value for e in entities]
                }
                
                expanded_query = self.query_expander.expand_query(normalized_query)
                
                processing_metadata['debug_info']['expansion'] = {
                    'expansion_score': expanded_query.expansion_score,
                    'synonyms_found': len(expanded_query.synonyms),
                    'related_terms_found': len(expanded_query.related_terms),
                    'reformulations_generated': len(expanded_query.reformulated_queries)
                }
            else:
                # Create dummy expansion result
                expanded_query = ExpandedQuery(
                    original_query=normalized_query,
                    expanded_terms=[normalized_query],
                    synonyms={},
                    related_terms=[],
                    reformulated_queries=[normalized_query],
                    boolean_query=normalized_query,
                    expansion_score=0.0
                )
            
            # Calculate processing time
            end_time = datetime.now()
            processing_time = (end_time - start_time).total_seconds() * 1000
            processing_metadata['processing_time_ms'] = processing_time
            
            # Create final result
            result = QueryUnderstandingResult(
                original_query=query,
                normalized_query=normalized_query,
                language_detection=language_detection,
                intent=intent_result,
                entities=entities,
                expanded_query=expanded_query,
                processing_metadata=processing_metadata,
                timestamp=end_time
            )
            
            self.logger.info(
                f"Query processing completed in {processing_time:.2f}ms. "
                f"Intent: {intent_result.intent.value}, "
                f"Entities: {len(entities)}, "
                f"Language: {language_detection.detected_language.value}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing query: {str(e)}", exc_info=True)
            processing_metadata['error'] = str(e)
            processing_metadata['processing_time_ms'] = (datetime.now() - start_time).total_seconds() * 1000
            
            # Return minimal result on error
            return QueryUnderstandingResult(
                original_query=query,
                normalized_query=query,
                language_detection=LanguageDetectionResult(
                    text=query,
                    detected_language=Language.UNKNOWN,
                    confidence=0.0,
                    script_analysis={}
                ),
                intent=IntentResult(
                    intent=InsuranceIntent.GENERAL,
                    confidence=0.0,
                    reasoning="error fallback"
                ),
                entities=[],
                expanded_query=ExpandedQuery(
                    original_query=query,
                    expanded_terms=[query],
                    synonyms={},
                    related_terms=[],
                    reformulated_queries=[query],
                    boolean_query=query,
                    expansion_score=0.0
                ),
                processing_metadata=processing_metadata,
                timestamp=datetime.now()
            )
    
    def get_retrieval_strategy(self, understanding_result: QueryUnderstandingResult) -> Dict[str, Any]:
        """Get retrieval strategy based on query understanding"""
        strategy = {
            'primary_query': understanding_result.normalized_query,
            'alternative_queries': understanding_result.expanded_query.reformulated_queries,
            'filters': {},
            'boost_terms': [],
            'search_type': 'semantic',
            'reranking_hints': []
        }
        
        # Intent-based routing
        intent = understanding_result.intent.intent
        if intent == InsuranceIntent.POLICY_INFO:
            strategy['filters']['document_type'] = ['policy', 'terms', 'conditions']
            strategy['boost_terms'].extend(['policy', 'coverage', 'benefits'])
        elif intent == InsuranceIntent.CLAIMS:
            strategy['filters']['document_type'] = ['claims', 'procedures', 'forms']
            strategy['boost_terms'].extend(['claim', 'settlement', 'process'])
        elif intent == InsuranceIntent.PRICING:
            strategy['filters']['document_type'] = ['pricing', 'premium', 'rates']
            strategy['boost_terms'].extend(['premium', 'cost', 'price', 'rate'])
        elif intent == InsuranceIntent.COVERAGE:
            strategy['filters']['document_type'] = ['coverage', 'benefits', 'limits']
            strategy['boost_terms'].extend(['coverage', 'benefit', 'limit', 'exclusion'])
        
        # Entity-based filters
        for entity in understanding_result.entities:
            if entity.entity_type.value == 'policy_number':
                strategy['filters']['policy_number'] = entity.normalized_value
            elif entity.entity_type.value == 'coverage_type':
                strategy['boost_terms'].append(entity.normalized_value)
            elif entity.entity_type.value == 'amount':
                strategy['reranking_hints'].append(f"amount:{entity.normalized_value}")
        
        # Language-based adjustments
        if understanding_result.language_detection.detected_language == Language.HINDI:
            strategy['multilingual_variants'] = self.multilingual_support.get_multilingual_embeddings_text(
                understanding_result.original_query
            )
        
        # Expansion-based enhancements
        if understanding_result.expanded_query.expansion_score > 0.5:
            strategy['search_type'] = 'hybrid'  # Use both semantic and keyword search
            strategy['boolean_query'] = understanding_result.expanded_query.boolean_query
        
        return strategy
    
    def batch_process_queries(self, queries: List[str], context: Optional[Dict[str, Any]] = None) -> List[QueryUnderstandingResult]:
        """Process multiple queries in batch"""
        results = []
        
        for i, query in enumerate(queries):
            try:
                result = self.process_query(query, context)
                results.append(result)
                
                if (i + 1) % 10 == 0:
                    self.logger.info(f"Processed {i + 1}/{len(queries)} queries")
                    
            except Exception as e:
                self.logger.error(f"Error processing query {i}: {query[:50]}... - {str(e)}")
                # Add error result
                results.append(None)
        
        return results
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics and health info"""
        return {
            'pipeline_version': '1.0',
            'components': {
                'multilingual_support': self.enable_multilingual,
                'intent_classifier': self.enable_intent_classification,
                'entity_extractor': self.enable_entity_extraction,
                'query_expander': self.enable_query_expansion
            },
            'configuration': {
                'min_confidence_threshold': self.min_confidence_threshold,
                'language_detection_threshold': self.language_detection_threshold
            },
            'supported_languages': [lang.value for lang in Language],
            'supported_intents': [intent.value for intent in InsuranceIntent]
        }

# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = QueryUnderstandingPipeline()
    
    # Test queries
    test_queries = [
        "मुझे अपनी कार का बीमा करवाना है",
        "What is the premium for health insurance?",
        "How to file a claim for policy number LIC123456?",
        "मेरी life insurance policy का maturity amount कितना होगा?",
        "I want to know about coverage limits for my home insurance"
    ]
    
    print("=" * 80)
    print("QUERY UNDERSTANDING PIPELINE DEMO")
    print("=" * 80)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. Query: {query}")
        print("-" * 60)
        
        # Process query
        result = pipeline.process_query(query)
        
        # Display results
        print(f"Language: {result.language_detection.detected_language.value} (confidence: {result.language_detection.confidence:.2f})")
        print(f"Normalized: {result.normalized_query}")
        print(f"Intent: {result.intent.intent.value} (confidence: {result.intent.confidence:.2f})")
        print(f"Entities: {len(result.entities)}")
        
        for entity in result.entities:
            print(f"  - {entity.text} ({entity.entity_type.value}): {entity.normalized_value}")
        
        print(f"Expansion Score: {result.expanded_query.expansion_score:.2f}")
        print(f"Processing Time: {result.processing_metadata['processing_time_ms']:.2f}ms")
        
        # Get retrieval strategy
        strategy = pipeline.get_retrieval_strategy(result)
        print(f"Retrieval Strategy: {strategy['search_type']}")
        
        if result.processing_metadata.get('warnings'):
            print(f"Warnings: {', '.join(result.processing_metadata['warnings'])}")
    
    print("\n" + "=" * 80)
    print("PIPELINE STATISTICS")
    print("=" * 80)
    stats = pipeline.get_pipeline_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")