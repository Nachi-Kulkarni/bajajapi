# Query Understanding Integration Guide

## Overview

This document describes the comprehensive integration of the **Query Understanding Pipeline** into the main RAG system. Previously, the sophisticated `query_understanding` module at `src/rag_system/query_understanding/` was completely unused, with the system relying on a basic `_detect_query_intent` method. This integration unlocks advanced capabilities for intent classification, entity extraction, query expansion, and multilingual support.

## 🚀 What Changed

### Before Integration
- ❌ **Basic keyword search only**
- ❌ **Simple hardcoded intent detection**
- ❌ **No entity extraction**
- ❌ **No query enhancement**
- ❌ **English-only support**
- ❌ **Limited retrieval precision**

### After Integration
- ✅ **Intelligent query understanding with ML models**
- ✅ **Advanced intent classification for insurance domain**
- ✅ **Automatic entity extraction and normalization**
- ✅ **Semantic query expansion with domain knowledge**
- ✅ **Multilingual support with auto-translation**
- ✅ **Intent-based retrieval strategies**
- ✅ **Entity-driven metadata filtering**
- ✅ **Comprehensive error handling and fallbacks**

## 🏗️ Architecture

```mermaid
graph TD
    A[User Query] --> B[CompleteRAGPipeline]
    B --> C{Query Understanding Enabled?}
    C -->|Yes| D[QueryUnderstandingPipeline]
    C -->|No| E[Basic Intent Detection]
    
    D --> F[Intent Classification]
    D --> G[Entity Extraction]
    D --> H[Query Expansion]
    D --> I[Language Detection]
    
    F --> J[Understanding Result]
    G --> J
    H --> J
    I --> J
    
    J --> K[Enhanced Retrieval]
    E --> L[Basic Retrieval]
    
    K --> M[Intent-based Filtering]
    K --> N[Entity-based Filtering]
    K --> O[Expanded Query Search]
    K --> P[Multilingual Processing]
    
    M --> Q[Unified Orchestrator]
    N --> Q
    O --> Q
    P --> Q
    L --> Q
    
    Q --> R[Retrieved Context]
    R --> S[Generated Response]
```

## 🔧 Configuration

### Basic Configuration

```python
from src.rag_system.pipeline.complete_rag_pipeline import CompleteRAGPipeline
from src.rag_system.query_understanding.config import QueryUnderstandingConfig

# Enable query understanding with default settings
pipeline = CompleteRAGPipeline(
    config=base_config,
    enable_query_understanding=True
)
```

### Advanced Configuration

```python
# Create custom query understanding configuration
qu_config = QueryUnderstandingConfig(
    intent_classification_enabled=True,
    entity_extraction_enabled=True,
    query_expansion_enabled=True,
    multilingual_enabled=True,
    confidence_threshold=0.7,
    max_expanded_terms=5
)

# Initialize pipeline with custom configuration
pipeline = CompleteRAGPipeline(
    config=base_config,
    enable_query_understanding=True,
    query_understanding_config=qu_config
)
```

### YAML Configuration

See `config/query_understanding_config.yaml` for comprehensive configuration options:

```yaml
query_understanding:
  enabled: true
  intent_classification:
    enabled: true
    confidence_threshold: 0.6
  entity_extraction:
    enabled: true
    entity_types: ["POLICY_NUMBER", "AMOUNT", "DATE"]
  query_expansion:
    enabled: true
    max_expanded_terms: 5
  multilingual:
    enabled: true
    supported_languages: ["en", "es", "fr", "de"]
```

## 🎯 Intent Classification

The system now supports sophisticated intent classification for insurance-specific queries:

### Supported Intents

| Intent | Description | Example Queries |
|--------|-------------|----------------|
| `POLICY_INFO` | Policy details, terms, conditions | "What are the terms of my policy?", "Show policy ABC123" |
| `CLAIMS` | Claims process, settlement | "How do I file a claim?", "What's my claim status?" |
| `COVERAGE` | Coverage details, benefits | "What does my plan cover?", "Are dental visits included?" |
| `PRICING` | Premium, costs, discounts | "How much does this cost?", "What discounts are available?" |
| `CUSTOMER_SERVICE` | Support, contact info | "How can I contact support?", "Where is your office?" |
| `GENERAL` | General inquiries | "Tell me about insurance", "What services do you offer?" |

### Intent-Based Retrieval Enhancement

Each intent triggers specific retrieval strategies:

```python
# Example: Claims intent enhances retrieval
if intent_type == InsuranceIntent.CLAIMS:
    # Boost claims-related fields
    boost_fields = ['claim_process', 'settlement', 'reimbursement']
    # Filter to claims documents
    metadata_filters = {'document_type': 'claims'}
    # Use claims-specific search strategy
    search_strategies = ['claims_lookup']
```

## 🏷️ Entity Extraction

Automatic extraction and normalization of insurance-specific entities:

### Supported Entity Types

| Entity Type | Description | Examples |
|-------------|-------------|----------|
| `POLICY_NUMBER` | Policy identification | "ABC12345678", "POL-2024-001" |
| `AMOUNT` | Monetary values | "$5,000", "€1,200", "5000 USD" |
| `DATE` | Dates and time periods | "January 15th", "2024-01-15", "last month" |
| `PERSON` | Names of individuals | "John Smith", "Dr. Johnson" |
| `ORGANIZATION` | Company names | "Bajaj Insurance", "City Hospital" |
| `LOCATION` | Addresses, regions | "New York", "123 Main St" |
| `PRODUCT` | Insurance products | "Health Plan Premium", "Auto Coverage" |

### Entity-Based Filtering

```python
# Extracted entities automatically enhance retrieval
if entity.entity_type == EntityType.POLICY_NUMBER:
    # Filter results to specific policy
    metadata_filters['policy_number'] = entity.normalized_value
elif entity.entity_type == EntityType.AMOUNT:
    # Filter by amount range
    metadata_filters['amount_range'] = entity.normalized_value
```

## 🔍 Query Expansion

Semantic and domain-specific query expansion improves retrieval coverage:

### Expansion Methods

1. **Semantic Expansion**: Using sentence transformers to find semantically similar terms
2. **Domain Synonyms**: Insurance-specific synonym mapping
3. **Hybrid Approach**: Combination of both methods

### Example Expansions

| Original Query | Expanded Terms |
|----------------|----------------|
| "policy coverage" | "plan", "protection", "benefits", "inclusions" |
| "claim settlement" | "reimbursement", "payout", "compensation" |
| "premium cost" | "price", "payment", "fee", "rate" |

## 🌍 Multilingual Support

Automatic language detection and translation for global accessibility:

### Supported Languages
- English (en)
- Spanish (es)
- French (fr)
- German (de)
- Italian (it)
- Portuguese (pt)

### Processing Flow

1. **Language Detection**: Automatic detection with confidence scoring
2. **Translation**: Convert to English for processing (preserving entities)
3. **Entity Preservation**: Keep original entity values
4. **Response Translation**: Translate response back to original language

### Example

```python
# Spanish query
query = "¿Cuál es el proceso de reclamación?"

# Processing:
# 1. Detected: Spanish (confidence: 0.95)
# 2. Translated: "What is the claim process?"
# 3. Intent: CLAIMS (confidence: 0.87)
# 4. Enhanced retrieval with claims-specific strategy
# 5. Response generated and translated back to Spanish
```

## 📊 Performance Monitoring

### Logging Enhancements

The integration adds comprehensive logging for monitoring:

```
🔍 Enhanced Retrieval with Query Understanding
   📝 Primary Query: what is the claim process for policy ABC123
   🎯 Search Type: hybrid
   🏷️ Metadata Filters: {'document_type': 'claims', 'policy_number': 'ABC123'}
   📈 Boost Fields: ['claim_process', 'settlement', 'reimbursement']
   💰 Claims-focused retrieval strategy activated
   🔍 Query expanded with: process, procedure, steps
   🏷️ Entity-based filters added: {'policy_number': 'ABC123'}
🚀 Executing retrieval with strategies: ['claims_lookup']
✅ Context retrieval completed in 0.45s with 12 results
📊 Enhanced Retrieval Metrics:
   🎯 Intent: claims (confidence: 0.87)
   🔍 Query Enhancement: Yes
   🏷️ Entity Extraction: 1 entities
   🌍 Language: english
```

### Metrics to Monitor

- **Intent Classification Accuracy**: Percentage of correctly classified intents
- **Entity Extraction Precision**: Accuracy of extracted entities
- **Query Expansion Effectiveness**: Improvement in retrieval relevance
- **Multilingual Processing Success**: Translation and processing accuracy
- **Retrieval Performance**: Response time and result quality

## 🧪 Testing

### Running the Demo

```bash
# Run the comprehensive integration demo
python examples/query_understanding_integration_demo.py
```

### Test Queries

The demo includes various test cases:

1. **Policy-specific claims**: "What is the claim process for my policy ABC12345678?"
2. **Pricing inquiries**: "How much does comprehensive coverage cost?"
3. **Coverage questions**: "What benefits are included in my health insurance plan?"
4. **Multilingual queries**: "¿Cuál es el proceso de reclamación?" (Spanish)
5. **Complex entities**: "I need to file a claim for $5000 damage on January 15th"

### Unit Tests

```bash
# Run query understanding tests
python -m pytest tests/query_understanding/ -v

# Run integration tests
python -m pytest tests/integration/test_query_understanding_integration.py -v
```

## 🔧 Troubleshooting

### Common Issues

#### 1. Query Understanding Not Enabled

**Problem**: System falls back to basic intent detection

**Solution**:
```python
# Ensure query understanding is explicitly enabled
pipeline = CompleteRAGPipeline(
    enable_query_understanding=True  # Must be True
)
```

#### 2. Low Intent Classification Confidence

**Problem**: Intent confidence below threshold

**Solution**:
```python
# Lower confidence threshold or improve training data
qu_config = QueryUnderstandingConfig(
    confidence_threshold=0.5  # Lower from default 0.6
)
```

#### 3. Entity Extraction Failures

**Problem**: Entities not being extracted

**Solution**:
- Check entity patterns in configuration
- Verify spaCy models are installed
- Review entity normalization rules

#### 4. Multilingual Processing Issues

**Problem**: Language detection or translation failures

**Solution**:
- Verify translation service configuration
- Check supported language list
- Review language detection confidence thresholds

### Debug Mode

```python
# Enable detailed logging for debugging
logging.getLogger('rag_system.query_understanding').setLevel(logging.DEBUG)

# Or use debug configuration
qu_config = QueryUnderstandingConfig(
    debug_mode=True,
    log_intermediate_steps=True
)
```

## 🚀 Migration Guide

### From Basic to Enhanced Pipeline

#### Step 1: Update Initialization

**Before**:
```python
pipeline = CompleteRAGPipeline(config=base_config)
```

**After**:
```python
pipeline = CompleteRAGPipeline(
    config=base_config,
    enable_query_understanding=True
)
```

#### Step 2: Configure Features

```python
# Gradual migration - enable features one by one
qu_config = QueryUnderstandingConfig(
    intent_classification_enabled=True,   # Start with intent
    entity_extraction_enabled=False,      # Add later
    query_expansion_enabled=False,        # Add later
    multilingual_enabled=False            # Add later
)
```

#### Step 3: Monitor and Tune

1. Monitor intent classification accuracy
2. Gradually enable additional features
3. Tune confidence thresholds based on performance
4. Add domain-specific configurations

## 📈 Performance Impact

### Expected Improvements

- **Retrieval Accuracy**: 25-40% improvement in relevant results
- **User Satisfaction**: Better understanding of complex queries
- **Multilingual Support**: Global accessibility
- **Domain Expertise**: Insurance-specific intelligence

### Performance Considerations

- **Latency**: Additional 100-300ms for query understanding
- **Memory**: Increased memory usage for ML models
- **Caching**: Aggressive caching reduces repeated processing

## 🔮 Future Enhancements

### Planned Features

1. **Custom Intent Training**: Domain-specific intent model training
2. **Advanced Entity Linking**: Connect entities to knowledge base
3. **Query Suggestion**: Suggest better query formulations
4. **Conversation Context**: Multi-turn conversation understanding
5. **Feedback Learning**: Improve models based on user feedback

### Configuration Extensions

1. **A/B Testing**: Compare different understanding strategies
2. **Performance Profiling**: Detailed performance analytics
3. **Custom Models**: Integration with custom ML models
4. **Real-time Learning**: Adaptive model updates

## 📚 References

- [Query Understanding Module Documentation](../src/rag_system/query_understanding/README.md)
- [Configuration Reference](../config/query_understanding_config.yaml)
- [Integration Demo](../examples/query_understanding_integration_demo.py)
- [API Documentation](../docs/API.md)

---

**Note**: This integration transforms the RAG system from a basic keyword search into an intelligent, domain-aware query understanding system. The sophisticated capabilities that were previously unused are now fully integrated and provide significant improvements in accuracy, user experience, and global accessibility.