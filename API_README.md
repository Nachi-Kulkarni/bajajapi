# Bajaj Insurance RAG Chatbot API

This document describes the FastAPI implementation for the Bajaj Insurance RAG Chatbot, corresponding to **Phase 5** of the implementation plan.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables
Create a `.env` file with:
```env
OPENROUTER_API_KEY=your_openrouter_api_key
PINCONE_API_KEY=your_pinecone_api_key
PINCONE_ENVIRONMENT=your_pinecone_environment
PINCONE_INDEX_NAME=bajaj-insurance-rag
```

### 3. Start the API Server
```bash
# Development mode with auto-reload
python run_api.py --reload

# Production mode
python run_api.py --host 0.0.0.0 --port 8000 --workers 4
```

### 4. Access API Documentation
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 📋 API Endpoints

### Core Endpoints

#### 1. Insurance Question Answering
**POST** `/hackrx/run`

Process insurance documents and answer questions.

**Request Body:**
```json
{
  "documents": "https://example.com/policy.pdf",
  "questions": [
    "What is the grace period for premium payment?",
    "What is the waiting period for pre-existing diseases?"
  ]
}
```

**Response:**
```json
{
  "answers": [
    "The grace period for premium payment is 30 days from the due date...",
    "The waiting period for pre-existing diseases is 48 months..."
  ]
}
```

#### 2. Detailed Insurance Question Answering
**POST** `/hackrx/run/detailed`

Same as above but with additional metadata including confidence scores and citations.

**Response:**
```json
{
  "answers": [
    {
      "question": "What is the grace period for premium payment?",
      "answer": "The grace period for premium payment is 30 days...",
      "confidence_score": 0.95,
      "citations": ["Section 4.2, Page 15"],
      "processing_time_ms": 1250
    }
  ],
  "total_processing_time_ms": 2500,
  "document_metadata": {
    "url": "https://example.com/policy.pdf",
    "pages_processed": 45,
    "chunks_created": 128
  }
}
```

### Monitoring Endpoints

#### 3. Health Check
**GET** `/health`

Check API and component health status.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00Z",
  "components": {
    "rag_pipeline": "healthy",
    "vector_store": "healthy",
    "llm_service": "healthy"
  },
  "uptime_seconds": 3600
}
```

#### 4. Statistics
**GET** `/stats`

Get API usage statistics.

**Response:**
```json
{
  "total_requests": 150,
  "total_questions_processed": 300,
  "average_processing_time_ms": 1800,
  "cache_stats": {
    "total_documents": 25,
    "cache_size_mb": 120.5,
    "hit_rate": 0.75
  },
  "uptime_seconds": 7200
}
```

### Admin Endpoints

#### 5. Cache Cleanup
**POST** `/admin/cleanup`

Clean up document cache and temporary files.

**Response:**
```json
{
  "message": "Cache cleanup completed",
  "files_removed": 15,
  "space_freed_mb": 45.2
}
```

## 🧪 Testing

### Run API Tests
```bash
python test_api.py
```

### Manual Testing with curl

```bash
# Health check
curl http://localhost:8000/health

# Test question answering
curl -X POST "http://localhost:8000/hackrx/run" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": "https://example.com/policy.pdf",
    "questions": ["What is the coverage amount?"]
  }'
```

## 🏗️ Architecture

### Components

1. **FastAPI Application** (`src/api/main.py`)
   - Main API server with endpoints
   - Middleware for CORS, logging, and security
   - Error handling and validation

2. **Pydantic Models** (`src/api/models.py`)
   - Request/response data models
   - Input validation and serialization

3. **Document Processor** (`src/api/document_processor.py`)
   - PDF download and caching
   - Content extraction and preprocessing

4. **RAG Integration** (`src/api/rag_integration.py`)
   - Interface to existing RAG pipeline
   - Question processing and answer generation

### Data Flow

1. **Request Validation**: Pydantic models validate input
2. **Document Processing**: Download and parse PDF documents
3. **RAG Processing**: Generate embeddings and retrieve relevant content
4. **Answer Generation**: Use LLM to generate answers
5. **Response Formatting**: Return structured JSON response

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENROUTER_API_KEY` | OpenRouter API key for LLM access | Yes |
| `PINECONE_API_KEY` | Pinecone API key for vector storage | Yes |
| `PINECONE_ENVIRONMENT` | Pinecone environment | Yes |
| `PINECONE_INDEX_NAME` | Pinecone index name | No (default: bajaj-insurance-rag) |
| `MAX_DOCUMENT_SIZE_MB` | Maximum document size | No (default: 50) |
| `CACHE_DIR` | Document cache directory | No (default: ./cache) |

### API Configuration

The API can be configured through command-line arguments:

```bash
python run_api.py --help
```

## 🚨 Error Handling

The API provides structured error responses:

```json
{
  "error": "Document processing failed",
  "details": "Unable to download PDF from URL",
  "error_code": "DOCUMENT_DOWNLOAD_ERROR",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Common Error Codes

- `VALIDATION_ERROR`: Invalid request format
- `DOCUMENT_DOWNLOAD_ERROR`: Failed to download document
- `DOCUMENT_PROCESSING_ERROR`: Failed to parse document
- `RAG_PROCESSING_ERROR`: RAG pipeline failure
- `LLM_ERROR`: Language model service error

## 📊 Performance

### Optimization Features

- **Document Caching**: Avoid re-downloading same documents
- **Async Processing**: Non-blocking I/O operations
- **Request Batching**: Process multiple questions efficiently
- **Connection Pooling**: Reuse HTTP connections

### Expected Performance

- **Single Question**: ~1-3 seconds
- **Multiple Questions**: ~2-5 seconds (batched)
- **Document Processing**: ~5-15 seconds (first time)
- **Cached Documents**: ~0.5-1 second

## 🔒 Security

### Security Features

- **Input Validation**: Strict Pydantic model validation
- **URL Validation**: Verify document URLs before download
- **File Size Limits**: Prevent large file attacks
- **CORS Configuration**: Controlled cross-origin access
- **Trusted Hosts**: Whitelist allowed hosts

### Security Considerations

- Keep API keys secure and rotate regularly
- Use HTTPS in production
- Implement rate limiting for production use
- Monitor for unusual usage patterns

## 🚀 Deployment

### Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["python", "run_api.py", "--host", "0.0.0.0", "--port", "8000"]
```

### Production Considerations

- Use a reverse proxy (nginx) for SSL termination
- Implement proper logging and monitoring
- Set up health checks and auto-scaling
- Configure environment-specific settings

## 📝 API Specification

The complete OpenAPI specification is available at `/docs` when the server is running, providing:

- Interactive API testing
- Request/response schemas
- Authentication requirements
- Example requests and responses

---

**Note**: This API implementation corresponds to Phase 5.1 of the Bajaj Insurance RAG Chatbot project and provides a production-ready interface for insurance document question answering.