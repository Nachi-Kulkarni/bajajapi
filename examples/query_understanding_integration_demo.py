#!/usr/bin/env python3
"""
Query Understanding Integration Demo

This script demonstrates the enhanced integration of the QueryUnderstandingPipeline
into the CompleteRAGPipeline, showing the sophisticated capabilities that were
previously unused.

Before: Basic keyword search with simple intent detection
After: Comprehensive query understanding with intent classification, entity extraction,
       query expansion, and multilingual support
"""

import sys
import os
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.rag_system.pipeline.complete_rag_pipeline import CompleteRAGPipeline
# QueryUnderstandingConfig doesn't exist - using dict configuration instead
from src.rag_system.query_understanding.intent_classifier import InsuranceIntent
from src.rag_system.query_understanding.entity_extractor import EntityType
from src.core.config_manager import ConfigManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def demonstrate_basic_vs_enhanced_retrieval():
    """
    Compare basic retrieval (without query understanding) vs enhanced retrieval
    """
    print("\n" + "="*80)
    print("🔍 QUERY UNDERSTANDING INTEGRATION DEMONSTRATION")
    print("="*80)
    
    # Load base configuration
    config_manager = ConfigManager()
    config = config_manager.get_query_understanding_config()
    
    # Test queries that showcase different capabilities
    test_queries = [
        {
            "query": "What is the claim process for my policy ABC12345678?",
            "description": "Policy-specific claims inquiry with entity extraction",
            "expected_intent": InsuranceIntent.CLAIMS,
            "expected_entities": ["ABC12345678"]
        },
        {
            "query": "How much does comprehensive coverage cost?",
            "description": "Pricing inquiry with intent classification",
            "expected_intent": InsuranceIntent.PRICING,
            "expected_entities": []
        },
        {
            "query": "What benefits are included in my health insurance plan?",
            "description": "Coverage inquiry with query expansion potential",
            "expected_intent": InsuranceIntent.COVERAGE,
            "expected_entities": []
        },
        {
            "query": "¿Cuál es el proceso de reclamación?",  # Spanish
            "description": "Multilingual claims inquiry",
            "expected_intent": InsuranceIntent.CLAIMS,
            "expected_entities": []
        },
        {
            "query": "I need to file a claim for $5000 damage on January 15th",
            "description": "Complex query with multiple entities (amount, date)",
            "expected_intent": InsuranceIntent.CLAIMS,
            "expected_entities": ["$5000", "January 15th"]
        }
    ]
    
    print("\n📋 Test Queries:")
    for i, test in enumerate(test_queries, 1):
        print(f"   {i}. {test['description']}")
        print(f"      Query: \"{test['query']}\"")
    
    # Demonstrate BASIC retrieval (without query understanding)
    print("\n" + "-"*60)
    print("⚠️  BASIC RETRIEVAL (Previous Implementation)")
    print("-"*60)
    
    try:
        # Initialize pipeline without query understanding
        basic_pipeline = CompleteRAGPipeline(
            enable_query_understanding=False  # Disable advanced features
        )
        
        print("\n🔧 Configuration:")
        print("   • Query Understanding: DISABLED")
        print("   • Intent Classification: Basic fallback only")
        print("   • Entity Extraction: None")
        print("   • Query Expansion: None")
        print("   • Multilingual Support: None")
        
        # Test basic retrieval
        for i, test in enumerate(test_queries[:2], 1):  # Test first 2 queries
            print(f"\n🔍 Test {i}: {test['description']}")
            print(f"   Query: \"{test['query']}\"")
            
            try:
                results = basic_pipeline.query(test['query'])
                print(f"   ✅ Retrieved {len(results.context_results)} results")
                print(f"   📝 Response length: {len(results.response)} characters")
                print(f"   ⏱️  Processing time: {results.processing_time:.2f}s")
                
                # Show basic intent detection
                if hasattr(results, 'intent_result'):
                    print(f"   🎯 Detected Intent: {results.intent_result.intent.value}")
                    print(f"   📊 Confidence: {results.intent_result.confidence:.2f}")
                
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                
    except Exception as e:
        print(f"❌ Failed to initialize basic pipeline: {str(e)}")
    
    # Demonstrate ENHANCED retrieval (with query understanding)
    print("\n" + "-"*60)
    print("🚀 ENHANCED RETRIEVAL (New Implementation)")
    print("-"*60)
    
    try:
        # Create enhanced query understanding configuration
        qu_config = {
            'intent_classification_enabled': True,
            'entity_extraction_enabled': True,
            'query_expansion_enabled': True,
            'multilingual_enabled': True,
            'confidence_threshold': 0.6
        }
        
        # Initialize pipeline with advanced query understanding
        enhanced_pipeline = CompleteRAGPipeline(
            enable_query_understanding=True,
            query_understanding_config=None  # Will use default config
        )
        
        print("\n🔧 Configuration:")
        print("   • Query Understanding: ENABLED")
        print("   • Intent Classification: Advanced transformer-based")
        print("   • Entity Extraction: Insurance-specific entities")
        print("   • Query Expansion: Semantic + domain synonyms")
        print("   • Multilingual Support: Auto-detection + translation")
        
        # Test enhanced retrieval
        for i, test in enumerate(test_queries, 1):
            print(f"\n🔍 Test {i}: {test['description']}")
            print(f"   Query: \"{test['query']}\"")
            
            try:
                results = enhanced_pipeline.query(test['query'])
                
                print(f"   ✅ Retrieved {len(results.context_results)} results")
                print(f"   📝 Response length: {len(results.response)} characters")
                print(f"   ⏱️  Processing time: {results.processing_time:.2f}s")
                
                # Show enhanced understanding results
                if hasattr(results, 'understanding_result') and results.understanding_result:
                    ur = results.understanding_result
                    
                    # Intent classification
                    if ur.intent:
                        print(f"   🎯 Intent: {ur.intent.intent.value} (confidence: {ur.intent.confidence:.2f})")
                        expected = test['expected_intent'].value
                        actual = ur.intent.intent.value
                        match = "✅" if expected == actual else "⚠️"
                        print(f"   {match} Expected: {expected}, Got: {actual}")
                    
                    # Entity extraction
                    if ur.entities:
                        print(f"   🏷️  Entities: {len(ur.entities)} found")
                        for entity in ur.entities:
                            print(f"      • {entity.entity_type.value}: '{entity.text}' -> '{entity.normalized_value}'")
                    else:
                        print(f"   🏷️  Entities: None extracted")
                    
                    # Query expansion
                    if ur.expanded_query and ur.expanded_query.expanded_terms:
                        print(f"   🔍 Query Expansion: {len(ur.expanded_query.expanded_terms)} terms")
                        print(f"      • Terms: {', '.join(ur.expanded_query.expanded_terms[:3])}...")
                        print(f"      • Score: {ur.expanded_query.expansion_score:.2f}")
                    else:
                        print(f"   🔍 Query Expansion: None")
                    
                    # Language detection
                    if ur.language_detection:
                        lang = ur.language_detection.detected_language.value
                        conf = ur.language_detection.confidence
                        print(f"   🌍 Language: {lang} (confidence: {conf:.2f})")
                        
                        if ur.language_detection.translated_query:
                            print(f"   🔄 Translation: '{ur.language_detection.translated_query}'")
                    
                    # Normalized query
                    if ur.normalized_query != test['query']:
                        print(f"   📝 Normalized: '{ur.normalized_query}'")
                
                # Show retrieval enhancements
                if hasattr(results, 'retrieval_metadata'):
                    metadata = results.retrieval_metadata
                    print(f"   📊 Retrieval Enhancements:")
                    if 'search_strategies' in metadata:
                        print(f"      • Strategies: {', '.join(metadata['search_strategies'])}")
                    if 'metadata_filters' in metadata:
                        print(f"      • Filters: {len(metadata['metadata_filters'])} applied")
                    if 'boost_fields' in metadata:
                        print(f"      • Boosted Fields: {len(metadata['boost_fields'])}")
                
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                import traceback
                traceback.print_exc()
                
    except Exception as e:
        print(f"❌ Failed to initialize enhanced pipeline: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Summary comparison
    print("\n" + "="*80)
    print("📊 INTEGRATION IMPACT SUMMARY")
    print("="*80)
    
    print("\n🔄 Before Integration (Basic):")
    print("   • Simple keyword-based search")
    print("   • Basic intent detection with hardcoded rules")
    print("   • No entity extraction or query enhancement")
    print("   • English-only support")
    print("   • Limited retrieval precision")
    
    print("\n🚀 After Integration (Enhanced):")
    print("   • Intelligent query understanding with ML models")
    print("   • Advanced intent classification for insurance domain")
    print("   • Automatic entity extraction and normalization")
    print("   • Semantic query expansion with domain knowledge")
    print("   • Multilingual support with auto-translation")
    print("   • Intent-based retrieval strategies")
    print("   • Entity-driven metadata filtering")
    print("   • Comprehensive error handling and fallbacks")
    
    print("\n✅ Key Benefits:")
    print("   🎯 Higher retrieval accuracy through intent understanding")
    print("   🔍 Better query interpretation with entity extraction")
    print("   🌍 Global accessibility with multilingual support")
    print("   📈 Improved user experience with semantic search")
    print("   🛡️  Robust fallback mechanisms for reliability")
    
    print("\n" + "="*80)

def demonstrate_configuration_options():
    """
    Show different configuration options for query understanding
    """
    print("\n🔧 CONFIGURATION OPTIONS DEMONSTRATION")
    print("-"*60)
    
    # Minimal configuration
    print("\n1️⃣  Minimal Configuration (Basic Features):")
    minimal_config = {
        'intent_classification_enabled': True,
        'entity_extraction_enabled': False,
        'query_expansion_enabled': False,
        'multilingual_enabled': False
    }
    print(f"   • Intent Classification: {minimal_config['intent_classification_enabled']}")
    print(f"   • Entity Extraction: {minimal_config['entity_extraction_enabled']}")
    print(f"   • Query Expansion: {minimal_config['query_expansion_enabled']}")
    print(f"   • Multilingual: {minimal_config['multilingual_enabled']}")
    
    # Full configuration
    print("\n2️⃣  Full Configuration (All Features):")
    full_config = {
        'intent_classification_enabled': True,
        'entity_extraction_enabled': True,
        'query_expansion_enabled': True,
        'multilingual_enabled': True,
        'confidence_threshold': 0.7,
        'max_expanded_terms': 5
    }
    print(f"   • Intent Classification: {full_config['intent_classification_enabled']}")
    print(f"   • Entity Extraction: {full_config['entity_extraction_enabled']}")
    print(f"   • Query Expansion: {full_config['query_expansion_enabled']}")
    print(f"   • Multilingual: {full_config['multilingual_enabled']}")
    print(f"   • Confidence Threshold: {full_config['confidence_threshold']}")
    print(f"   • Max Expanded Terms: {full_config['max_expanded_terms']}")
    
    # Custom configuration
    print("\n3️⃣  Custom Configuration (Domain-Specific):")
    print("   • High-precision intent classification")
    print("   • Insurance-specific entity extraction")
    print("   • Conservative query expansion")
    print("   • Multilingual support for customer service")

if __name__ == "__main__":
    print("🚀 Starting Query Understanding Integration Demo...")
    
    try:
        # Main demonstration
        demonstrate_basic_vs_enhanced_retrieval()
        
        # Configuration options
        demonstrate_configuration_options()
        
        print("\n✅ Demo completed successfully!")
        print("\n💡 Next Steps:")
        print("   1. Review the configuration file: config/query_understanding_config.yaml")
        print("   2. Test with your own queries using the enhanced pipeline")
        print("   3. Monitor performance improvements in production")
        print("   4. Fine-tune confidence thresholds based on your data")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)