# Bajaj Finserv Insurance RAG Chatbot Implementation Plan

## Overview
Implementing a hybrid approach combining Dense Embeddings + BM25 + Cross-encoder reranking + Metadata filtering using parsed insurance documents.

## Input Documents Available
- `dataset1_parsed.md` (187KB) - 49 pages, 21 tables, 49 images
- `dataset2_parsed.md` (224KB) - 101 pages, 5 tables, 101 images  
- `dataset3_parsed.md` (4.7KB) - 2 pages, 0 tables, 2 images
- `dataset4_parsed.md` (257KB) - 39 pages, 21 tables, 39 images
- `dataset5_parsed.md` (41KB) - 31 pages, 0 tables, 0 images

## Phase 1: Core Infrastructure (Dense Embeddings + Metadata Filtering)

### 1.1 Environment Setup
- [x] Install required dependencies (ollama, sentence-transformers, faiss, etc.)
- [x] Setup Ollama with dengcao/Qwen3-Embedding-0.6B:Q8_0 model (using available model)
- [x] Setup Ollama with Qwen3-Reranker-0.6B model
- [x] Configure environment variables and API keys

### 1.2 Document Processing Pipeline
- [x] Create document loader for markdown files
- [x] Extract metadata from parsed documents (policy type, coverage, dates, etc.)
- [x] Implement text chunking strategy (semantic chunking for insurance docs)
- [x] Create document structure parser for tables and structured content

### 1.3 Metadata Extraction System
- [x] Build insurance-specific metadata extractor
  - [x] Policy type detection (health, auto, life, home, travel)
  - [x] Coverage amount extraction
  - [x] Date range extraction (effective/expiration dates)
  - [x] Geographic applicability
  - [x] Customer segment identification
- [x] Create metadata schema for filtering
- [x] Implement metadata validation and normalization

### 1.4 Dense Embedding System
- [x] Implement Qwen3 embedding service with Ollama
- [x] Create embedding pipeline for document chunks
- [x] Build vector database using FAISS
- [x] Implement semantic search functionality
- [x] Add embedding caching for performance

### 1.5 Metadata-Aware Filtering
- [x] Implement metadata filtering logic
- [x] Create query preprocessing for metadata extraction
- [x] Build filtered retrieval system
- [x] Add relevance scoring based on metadata match

## Phase 2: Enhancement (Cross-encoder Reranking)

### 2.1 Cross-encoder Integration
- [x] Setup OpenRouter API service with moonshotai/kimi-k2:free
- [x] Implement DSPy-based reranking pipeline
- [x] Create scoring combination logic (embedding + reranking)
- [x] Optimize reranking batch size and performance

### 2.2 Retrieval Pipeline Enhancement
- [x] Implement two-stage retrieval (dense → rerank)
- [x] Add configurable top-k parameters
- [x] Create relevance threshold filtering
- [x] Implement result diversity mechanisms

## Phase 3: Optimization (BM25 Hybrid Scoring)

### 3.1 BM25 Implementation
**Status**: ✅ Complete
- [x] Setup BM25 indexing for exact matches
- [x] Implement keyword-based retrieval (standard BM25)
- [x] Create enhanced BM25 scoring system with insurance-specific features
- [x] Add insurance terminology optimization with synonym expansion
- [x] Implement exact match pattern recognition and boosting

### 3.2 Hybrid Scoring System  
**Status**: ✅ Complete
- [x] Implement score combination algorithms with configurable weights
- [x] Create score normalization (min-max and z-score methods)
- [x] Build hybrid score combiner for dense, BM25, and rerank scores
- [x] Add comprehensive scoring system for improved ranking

### 3.3 Special Case Handlers
**Status**: ✅ Complete
- [x] Policy number exact lookup with dedicated handler (BA-MOT-2024-1234 format)
- [x] Dedicated date and amount query handlers (12/05/2023, Rs. 15,000)
- [x] Technical terminology search with advanced matching (deductible, underwriting, etc.)
- [x] Clause reference system with section lookup (Section 4.1, Clause B.2)
- [x] Specialized handlers for complex insurance queries with priority routing

## Phase 4: RAG Integration & LLM

### 4.1 LLM Integration
**Status**: ✅ Complete
- [x] Setup OpenRouter API with deepseek/deepseek-chat-v3-0324:free
- [x] Create context window management (handled by DSPy)
- [x] Implement prompt engineering for insurance domain (via DSPy signatures)
- [x] Add response formatting and citation (handled by DSPy)
- [x] **Fixed Python 3.12 compatibility issues with LiteLLM (`__annotations__` error)**

### 4.2 RAG Pipeline
**Status**: ✅ Complete
- [x] Integrate retrieval with generation using DSPy
  - [x] Create RAG signature for insurance Q&A
  - [x] Implement context window optimization
  - [x] Add retrieved document formatting for LLM
- [x] Implement context relevance filtering
  - [x] Add relevance threshold filtering (>0.7 score)
  - [x] Create context deduplication logic
  - [x] Implement context ranking and selection
- [x] Add citation and source tracking
  - [x] Implement source document tracking
  - [x] Add page number and section references
  - [x] Create citation formatting system
- [x] Create response confidence scoring
  - [x] Implement retrieval confidence metrics
  - [x] Add LLM response confidence estimation
  - [x] Create overall confidence scoring
test_complete_rag_new.py is not implemented correcly needs to be done, 

### 4.3 Query Understanding
**Status**: ⏳ Planned
- [X] Implement intent classification
  - [X] Define insurance query intents (policy_info, claims, coverage, pricing)
  - [X] Train/use lightweight classifier for intent detection
  - [X] Route queries based on detected intent
- [ X Add entity extraction for insurance terms
  - [X] Extract policy numbers, dates, amounts, names
  - [X] Identify insurance-specific entities (coverage types, limits)
  - [X] Create entity normalization pipeline
- [X]Create query expansion for better retrieval
  - [X] Implement synonym expansion for insurance terms
  - [X] Add related term suggestions
  - [X] Create domain-specific query reformulation
- [X] Add multilingual query support
  - [X] Implement Hindi-English translation
  - [X] Add multilingual embedding support
  - [X] Create language detection pipeline


## Phase 5: API & Testing

1. Sample Upload Request:
POST /hackrx/run
Content-Type: application/json
Accept: application/json
Authorization: Bearer ae70502de0cd6837c2c114459115122e18584bd8c54f2f23cb3aa53e2ef06f38
{
"documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
"questions": [
"What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
"What is the waiting period for pre-existing diseases (PED) to be covered?",
"Does this policy cover maternity expenses, and what are the conditions?",
"What is the waiting period for cataract surgery?",
"Are the medical expenses for an organ donor covered under this policy?",
"What is the No Claim Discount (NCD) offered in this policy?",
"Is there a benefit for preventive health check-ups?",
"How does the policy define a 'Hospital'?",
"What is the extent of coverage for AYUSH treatments?",
"Are there any sub-limits on room rent and ICU charges for Plan A?"
]
}

Sample Response:
{
"answers": [
"A grace period of thirty days is provided for premium payment after the due date to renew or continue the policy without losing continuity benefits.",
"There is a waiting period of thirty-six (36) months of continuous coverage from the first policy inception for pre-existing diseases and their direct complications to be covered.",
"Yes, the policy covers maternity expenses, including childbirth and lawful medical termination of pregnancy. To be eligible, the female insured person must have been continuously covered for at least 24 months. The benefit is limited to two deliveries or terminations during the policy period.",
"The policy has a specific waiting period of two (2) years for cataract surgery.",
"Yes, the policy indemnifies the medical expenses for the organ donor's hospitalization for the purpose of harvesting the organ, provided the organ is for an insured person and the donation complies with the Transplantation of Human Organs Act, 1994.",
"A No Claim Discount of 5% on the base premium is offered on renewal for a one-year policy term if no claims were made in the preceding year. The maximum aggregate NCD is capped at 5% of the total base premium.",
"Yes, the policy reimburses expenses for health check-ups at the end of every block of two continuous policy years, provided the policy has been renewed without a break. The amount is subject to the limits specified in the Table of Benefits.",
"A hospital is defined as an institution with at least 10 inpatient beds (in towns with a population below ten lakhs) or 15 beds (in all other places), with qualified nursing staff and medical practitioners available 24/7, a fully equipped operation theatre, and which maintains daily records of patients.",
"The policy covers medical expenses for inpatient treatment under Ayurveda, Yoga, Naturopathy, Unani, Siddha, and Homeopathy systems up to the Sum Insured limit, provided the treatment is taken in an AYUSH Hospital.",
"Yes, for Plan A, the daily room rent is capped at 1% of the Sum Insured, and ICU charges are capped at 2% of the Sum Insured. These limits do not apply if the treatment is for a listed procedure in a Preferred Provider Network (PPN)."
]
}
this is the result

### 5.1 API Development
- [ ] Create FastAPI endpoints
- [ ] Implement request/response models
- [ ] Create health check and monitoring

### 5.2 Testing & Validation
- [ ] Create test query dataset
- [ ] Implement accuracy measurement (>90% target)
- [ ] Add performance benchmarking
- [ ] Create unit and integration tests

### 5.3 Monitoring & Logging
- [ ] Implement query logging
- [ ] Add performance metrics tracking
- [ ] Create error handling and reporting
- [ ] Add usage analytics

## Success Metrics
- [ ] Achieve >90% accuracy on insurance query answering
- [ ] Response time <2 seconds per query
- [ ] Support for multilingual queries (Hindi + English)
- [ ] Handle complex policy interpretation queries
- [ ] Accurate citation and source attribution

## Technologies Stack
- **Embeddings**: Qwen3-Embedding-0.6B via Ollama
- **Reranking**: Qwen3-Reranker-0.6B via Ollama  
- **Vector DB**: FAISS (local) or Pinecone (cloud)
- **BM25**: Whoosh or Elasticsearch
- **LLM**: deepseek/deepseek-chat-v3-0324:free via OpenRouter
- **API**: FastAPI with Pydantic
- **Database**: PostgreSQL for metadata
- **Caching**: Redis for performance

---

**Current Status**: ✅ Phase 1-3 and 4.1 COMPLETE - Full hybrid RAG system with robust LLM integration is operational! ➡️ Starting Phase 4.2: RAG Pipeline
