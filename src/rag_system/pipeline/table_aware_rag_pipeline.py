"""
Enhanced RAG Pipeline with Structured Table Support
Provides table-aware retrieval and generation for numerical queries
"""
import sys
import os
import logging
import time
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
import json
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from rag_system.pipeline.table_aware_document_loader import (
    TableAwareDocumentLoader, StructuredTableChunk, DocumentChunk, InsuranceDocument
)
from rag_system.embeddings.embedding_service import OllamaEmbeddingService
from rag_system.embeddings.vector_database import FAISSVectorDatabase
from rag_system.llm.dspy_llm_service import GeminiLLMService
from rag_system.query_understanding.pipeline import QueryUnderstandingPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TableAwareRetrievalResult:
    """Enhanced retrieval result with table support"""
    content: str
    metadata: Dict[str, Any]
    dense_score: float = 0.0
    hybrid_score: float = 0.0
    relevance_score: float = 0.0
    source_document: str = ""
    chunk_type: str = "text"
    structured_table: Optional[StructuredTableChunk] = None
    table_query_result: Optional[Dict[str, Any]] = None
    is_table_based: bool = False


@dataclass
class TableAwareRAGResponse:
    """Complete RAG response with table-aware features"""
    answer: str
    confidence: float
    retrieval_confidence: float
    llm_confidence: float
    citations: List[Dict[str, Any]]
    context_used: List[TableAwareRetrievalResult]
    query_intent: str
    processing_time: float
    metadata: Dict[str, Any]
    table_data_used: List[Dict[str, Any]]
    numerical_query_detected: bool = False
    table_lookup_performed: bool = False
    table_lookup_results: Optional[Dict[str, Any]] = None


class NumericalQueryDetector:
    """Detects if query is asking for numerical data"""
    
    def __init__(self):
        self.numerical_patterns = [
            r'(?i)(how much|what is|what\'s|amount|limit|coverage|premium|deductible|cost|price|rs\.?|₹)',
            r'(?i)(maximum|minimum|max|min|total|sum|value|rate|percentage)',
            r'(?i)(₹\d+|rs\.?\s*\d+|\$\d+|\d+\s*(rupees|rs|₹))',
            r'(?i)(plan\s+[a-z]\b|policy\s+[a-z]\b|option\s+[a-z]\b)',
            r'(?i)(room\s+rent|sum\s+insured|coverage\s+limit)'
        ]
    
    def is_numerical_query(self, query: str) -> Tuple[bool, Dict[str, Any]]:
        """Detect if query is asking for numerical data"""
        query_lower = query.lower()
        
        matches = []
        for pattern in self.numerical_patterns:
            found = re.findall(pattern, query_lower)
            if found:
                matches.extend(found)
        
        # Additional context analysis
        context_keywords = {
            'plan_specific': bool(re.search(r'(?i)plan\s+[a-z]\b', query_lower)),
            'amount_related': bool(re.search(r'(?i)amount|cost|price|premium', query_lower)),
            'limit_related': bool(re.search(r'(?i)limit|coverage|maximum|minimum', query_lower))
        }
        
        is_numerical = len(matches) > 0 or any(context_keywords.values())
        
        return is_numerical, {
            'numerical_patterns': matches,
            'context_analysis': context_keywords,
            'confidence': min(1.0, len(matches) * 0.3 + sum(context_keywords.values()) * 0.2)
        }


class TableQueryEngine:
    """Engine for querying structured table data"""
    
    def __init__(self):
        self.currency_patterns = [
            r'₹\s*(\d+(?:,\d+)*)',
            r'Rs\.?\s*(\d+(?:,\d+)*)',
            r'\$\s*(\d+(?:,\d+)*)'
        ]
    
    def query_table(self, 
                   query: str, 
                   table: StructuredTableChunk) -> Dict[str, Any]:
        """Query a specific table based on the query"""
        
        query_lower = query.lower()
        df = table.table_data
        
        # Plan detection
        plan_match = re.search(r'(?i)plan\s+([a-z])\b', query_lower)
        plan_filter = plan_match.group(1).upper() if plan_match else None
        
        # Amount detection
        amount_keywords = ['limit', 'coverage', 'sum', 'premium', 'rent', 'cost']
        target_column = None
        
        # Find relevant column
        for col in df.columns:
            col_name = str(col).lower()
            for keyword in amount_keywords:
                if keyword in col_name:
                    target_column = col
                    break
            if target_column:
                break
        
        # If no specific column found, use first numerical column
        if not target_column and table.numerical_columns:
            target_column = table.numerical_columns[0]
        
        if not target_column:
            return {
                'found': False,
                'reason': 'No numerical column found',
                'table_info': {
                    'columns': list(df.columns),
                    'rows': len(df)
                }
            }
        
        # Apply plan filter if specified
        filtered_df = df
        if plan_filter:
            # Look for plan column
            plan_col = None
            for col in df.columns:
                if 'plan' in str(col).lower():
                    plan_col = col
                    break
            
            if plan_col:
                filtered_df = df[df[plan_col].astype(str).str.contains(plan_filter, case=False, na=False)]
        
        if filtered_df.empty:
            return {
                'found': False,
                'reason': f'No data found for plan {plan_filter}',
                'available_plans': df[plan_col].unique().tolist() if plan_col else []
            }
        
        # Extract numerical values
        try:
            values = pd.to_numeric(filtered_df[target_column], errors='coerce').dropna()
            if values.empty:
                return {
                    'found': False,
                    'reason': 'No valid numerical values found',
                    'column': target_column
                }
            
            result = {
                'found': True,
                'value': values.iloc[0] if len(values) == 1 else values.tolist(),
                'column': target_column,
                'plan': plan_filter,
                'source_table': table.chunk_id,
                'row_count': len(filtered_df),
                'exact_match': len(values) == 1
            }
            
            # Add context
            if len(filtered_df) == 1:
                result['full_row'] = filtered_df.iloc[0].to_dict()
            
            return result
            
        except Exception as e:
            return {
                'found': False,
                'reason': f'Error processing data: {str(e)}',
                'column': target_column
            }


class TableAwareRAGPipeline:
    """Enhanced RAG pipeline with structured table support"""
    
    def __init__(self,
                 documents_dir: str = "parsed_outputs",
                 embedding_model: str = "dengcao/Qwen3-Embedding-0.6B:Q8_0",
                 llm_model: str = "gemini/gemini-2.0-flash-exp",
                 top_k_retrieval: int = 10,
                 max_context_length: int = 4000):
        
        self.documents_dir = documents_dir
        self.top_k_retrieval = top_k_retrieval
        self.max_context_length = max_context_length
        
        logger.info("🚀 Initializing Table-Aware RAG Pipeline...")
        
        # Initialize components
        self.document_loader = TableAwareDocumentLoader(documents_dir)
        self.embedding_service = OllamaEmbeddingService(model_name=embedding_model)
        self.vector_db = FAISSVectorDatabase()
        self.llm_service = GeminiLLMService()
        self.query_detector = NumericalQueryDetector()
        self.table_engine = TableQueryEngine()
        self.query_understanding = QueryUnderstandingPipeline()
        
        # Load documents
        self._load_documents()
    
    def _load_documents(self):
        """Load documents with structured table support"""
        logger.info(f"📚 Loading documents from {self.documents_dir}...")
        
        documents = self.document_loader.load_all_documents_with_tables()
        
        if not documents:
            logger.warning("No documents found")
            return
        
        # Prepare documents for embedding
        all_chunks = []
        embedding_requests = []
        
        for doc in documents:
            # Add text chunks
            for chunk in doc.chunks:
                all_chunks.append(chunk)
                embedding_requests.append({
                    'text': chunk.content,
                    'chunk_id': chunk.chunk_id,
                    'metadata': {
                        **chunk.metadata,
                        'document_id': doc.document_id,
                        'filename': doc.filename,
                        'structured_table': chunk.structured_table is not None
                    }
                })
        
        # Generate embeddings
        if embedding_requests:
            logger.info(f"🔍 Generating embeddings for {len(embedding_requests)} chunks...")
            
            # Create EmbeddingResult objects
            from ..embeddings.embedding_service import EmbeddingRequest, EmbeddingResult
            from ..embeddings.vector_database import SearchResult
            
            embedding_results = []
            for req in embedding_requests:
                # Generate embedding
                embedding = self.embedding_service.get_single_embedding(req['text'])
                if embedding is not None:
                    result = EmbeddingResult(
                        chunk_id=req['chunk_id'],
                        embedding=embedding,
                        text=req['text'],
                        metadata=req['metadata'],
                        embedding_time=0.0  # Placeholder
                    )
                    embedding_results.append(result)
            
            # Add to vector database
            if embedding_results:
                logger.info(f"🔍 Indexing {len(embedding_results)} chunks...")
                self.vector_db.add_embeddings(embedding_results)
                logger.info("✓ Documents indexed successfully")
        
        # Store documents for table access
        self.documents = {doc.document_id: doc for doc in documents}
    
    def retrieve_with_tables(self, query: str, top_k: int = None) -> List[TableAwareRetrievalResult]:
        """Enhanced retrieval with table-aware features"""
        
        top_k = top_k or self.top_k_retrieval
        
        # Detect numerical query
        is_numerical, numerical_info = self.query_detector.is_numerical_query(query)
        
        # Generate query embedding
        query_embedding = self.embedding_service.get_single_embedding(query)
        if query_embedding is None:
            logger.error("Failed to generate query embedding")
            return []
            
        # Perform vector search
        search_results = self.vector_db.search(query_embedding, top_k=top_k*2)
        
        # Enhance results with table data
        enhanced_results = []
        
        for result in search_results:
            doc_id = result['metadata']['document_id']
            
            # Create enhanced result
            enhanced_result = TableAwareRetrievalResult(
                content=result['content'],
                metadata=result['metadata'],
                dense_score=result['score'],
                hybrid_score=result['score'],
                source_document=result['metadata']['filename'],
                chunk_type=result['metadata'].get('chunk_type', 'text')
            )
            
            # If numerical query, check for table data
            if is_numerical and doc_id in self.documents:
                doc = self.documents[doc_id]
                
                # Query relevant tables
                for table in doc.structured_tables:
                    table_result = self.table_engine.query_table(query, table)
                    if table_result['found']:
                        enhanced_result.structured_table = table
                        enhanced_result.table_query_result = table_result
                        enhanced_result.is_table_based = True
                        break
            
            enhanced_results.append(enhanced_result)
        
        # Sort by score and relevance
        enhanced_results.sort(key=lambda x: x.hybrid_score, reverse=True)
        
        return enhanced_results[:top_k]
    
    def generate_with_tables(self, query: str) -> TableAwareRAGResponse:
        """Generate response with table-aware features"""
        
        start_time = time.time()
        
        # Query understanding
        query_result = self.query_understanding.process_query(query)
        
        # Detect numerical query
        is_numerical, numerical_info = self.query_detector.is_numerical_query(query)
        
        # Enhanced retrieval
        retrieval_results = self.retrieve_with_tables(query)
        
        # Perform table lookups if numerical query
        table_lookup_results = None
        table_data_used = []
        
        if is_numerical:
            for result in retrieval_results:
                if result.is_table_based and result.table_query_result:
                    table_data_used.append({
                        'table_id': result.structured_table.chunk_id,
                        'query_result': result.table_query_result,
                        'source_document': result.source_document
                    })
        
        # Build context for LLM
        context_parts = []
        citations = []
        
        for i, result in enumerate(retrieval_results, 1):
            if result.is_table_based and result.table_query_result:
                # Include table data in context
                table_info = result.table_query_result
                context_parts.append(
                    f"[Table Data - {result.source_document}]\n"
                    f"Query: {query}\n"
                    f"Found: {table_info.get('value', 'N/A')}\n"
                    f"Column: {table_info.get('column', 'N/A')}\n"
                    f"Plan: {table_info.get('plan', 'N/A')}"
                )
                
                citations.append({
                    'id': i,
                    'source_document': result.source_document,
                    'table_data': table_info,
                    'type': 'table_lookup'
                })
            else:
                context_parts.append(f"[{i}] {result.content}")
                
                citations.append({
                    'id': i,
                    'source_document': result.source_document,
                    'content_preview': result.content[:100] + '...' if len(result.content) > 100 else result.content,
                    'type': 'text_context'
                })
        
        context = "\n\n".join(context_parts)
        
        # Generate response
        prompt = self._build_enhanced_prompt(query, context, is_numerical, table_data_used)
        
        try:
            llm_response = self.llm_service.generate_response(
                question=prompt,
                context=context,
                chat_history=""
            )['answer']
            
            # Calculate confidence
            retrieval_confidence = self._calculate_retrieval_confidence(retrieval_results)
            llm_confidence = 0.8  # Placeholder - could be enhanced
            
            return TableAwareRAGResponse(
                answer=llm_response,
                confidence=(retrieval_confidence + llm_confidence) / 2,
                retrieval_confidence=retrieval_confidence,
                llm_confidence=llm_confidence,
                citations=citations,
                context_used=retrieval_results,
                query_intent=query_result.intent.intent.value if query_result.intent else 'unknown',
                processing_time=time.time() - start_time,
                metadata={
                    'documents_searched': len(self.documents),
                    'chunks_retrieved': len(retrieval_results)
                },
                table_data_used=table_data_used,
                numerical_query_detected=is_numerical,
                table_lookup_performed=len(table_data_used) > 0,
                table_lookup_results=table_lookup_results
            )
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return TableAwareRAGResponse(
                answer="I encountered an error processing your query.",
                confidence=0.0,
                retrieval_confidence=0.0,
                llm_confidence=0.0,
                citations=[],
                context_used=retrieval_results,
                query_intent='error',
                processing_time=time.time() - start_time,
                metadata={'error': str(e)},
                table_data_used=[]
            )
    
    def _build_enhanced_prompt(self, 
                             query: str, 
                             context: str, 
                             is_numerical: bool,
                             table_data: List[Dict[str, Any]]) -> str:
        """Build enhanced prompt with table-aware context"""
        
        base_prompt = f"""Based on the following context, please answer the question accurately.

Question: {query}

Context:
{context}

"""
        
        if is_numerical and table_data:
            table_prompt = """
For numerical queries, I have provided specific table lookup results above. 
Please use the exact numerical values from the table data to answer the question.
If the query asks about a specific plan (e.g., "Plan A"), use the corresponding plan data.
Include the exact amount, plan name, and any relevant context from the tables.

Answer format: Provide the exact numerical value followed by the plan/context information.
"""
            base_prompt += table_prompt
        
        base_prompt += """
Answer the question concisely and accurately. If the information is not available in the context, say so.
"""
        
        return base_prompt
    
    def _calculate_retrieval_confidence(self, results: List[TableAwareRetrievalResult]) -> float:
        """Calculate retrieval confidence"""
        if not results:
            return 0.0
        
        # Consider table-based results as higher confidence
        table_based_count = sum(1 for r in results if r.is_table_based)
        avg_score = sum(r.hybrid_score for r in results) / len(results)
        
        # Boost confidence for table-based results
        table_boost = min(table_based_count * 0.2, 0.4)
        
        return min(1.0, avg_score + table_boost)


# Example usage and testing
if __name__ == "__main__":
    pipeline = TableAwareRAGPipeline()
    
    # Test queries
    test_queries = [
        "What is the room rent limit for Plan A?",
        "What is the sum insured for health insurance?",
        "What is the premium amount for Plan B?",
        "Tell me about the coverage details"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Query: {query}")
        response = pipeline.generate_with_tables(query)
        print(f"✅ Answer: {response.answer}")
        print(f"📊 Confidence: {response.confidence:.2f}")
        print(f"📈 Table lookup: {response.table_lookup_performed}")
        if response.table_data_used:
            print(f"📋 Tables used: {len(response.table_data_used)}")