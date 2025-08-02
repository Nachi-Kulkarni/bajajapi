"""
Complete Embedding Pipeline Integration Test
Combines document loading, embedding generation, and vector database storage
"""

import sys
import logging
from pathlib import Path
import time
from typing import List, Dict, Any

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from rag_system.pipeline.document_loader import MarkdownDocumentLoader
from rag_system.embeddings.embedding_service import OllamaEmbeddingService
from rag_system.embeddings.vector_database import FAISSVectorDatabase

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EmbeddingPipeline:
    """
    Complete embedding pipeline that processes documents and stores them in vector database
    """
    
    def __init__(
        self,
        documents_path: str = "parsed_outputs",
        vector_db_path: str = "storage/vector_db",
        embedding_model: str = "dengcao/qwen3-embedding-0.6b:q8_0",
        index_type: str = "Flat"  # Start with simple index for testing
    ):
        self.documents_path = documents_path
        
        # Initialize components
        logger.info("Initializing embedding pipeline components...")
        
        self.document_loader = MarkdownDocumentLoader(
            documents_path=documents_path
        )
        
        self.embedding_service = OllamaEmbeddingService(
            model_name=embedding_model,
            batch_size=5  # Small batch size for testing
        )
        
        self.vector_db = FAISSVectorDatabase(
            index_type=index_type,
            storage_path=vector_db_path
        )
        
        logger.info("✅ All components initialized successfully")
    
    def process_documents(self, limit_documents: int = None) -> Dict[str, Any]:
        """
        Process all documents through the complete pipeline
        
        Args:
            limit_documents: Limit number of documents to process (for testing)
            
        Returns:
            Processing statistics and results
        """
        start_time = time.time()
        results = {
            "documents_loaded": 0,
            "chunks_processed": 0,
            "embeddings_generated": 0,
            "embeddings_stored": 0,
            "processing_time": 0,
            "errors": []
        }
        
        try:
            # Step 1: Load documents
            logger.info("\n🔄 Step 1: Loading documents...")
            documents = self.document_loader.load_all_documents()
            
            if limit_documents:
                documents = documents[:limit_documents]
            
            results["documents_loaded"] = len(documents)
            logger.info(f"Loaded {len(documents)} documents")
            
            # Step 2: Extract all chunks from documents
            logger.info("\n🔄 Step 2: Extracting document chunks...")
            all_chunks = []
            
            for doc in documents:
                chunks = doc.chunks
                # Convert DocumentChunk dataclass to dict format expected by embedding service
                for chunk in chunks:
                    # Merge document-level metadata with chunk metadata
                    merged_metadata = chunk.metadata.copy()
                    merged_metadata.update({
                        'document_name': doc.filename,
                        'policy_type': doc.metadata.get('policy_type', 'unknown'),
                        'document_metadata': doc.metadata
                    })
                    
                    # Create dictionary format expected by embedding service
                    chunk_dict = {
                        'content': chunk.content,
                        'metadata': merged_metadata,
                        'chunk_id': f"{doc.filename}_{chunk.chunk_id}"
                    }
                    all_chunks.append(chunk_dict)
            
            results["chunks_processed"] = len(all_chunks)
            logger.info(f"Extracted {len(all_chunks)} chunks from all documents")
            
            # Step 3: Generate embeddings
            logger.info("\n🔄 Step 3: Generating embeddings...")
            embedding_results = self.embedding_service.embed_document_chunks(all_chunks)
            
            results["embeddings_generated"] = len(embedding_results)
            logger.info(f"Generated {len(embedding_results)} embeddings")
            
            # Step 4: Store in vector database
            logger.info("\n🔄 Step 4: Storing embeddings in vector database...")
            stored_count = self.vector_db.add_embeddings(embedding_results)
            
            results["embeddings_stored"] = stored_count
            logger.info(f"Stored {stored_count} embeddings in vector database")
            
            # Step 5: Save database to disk
            logger.info("\n🔄 Step 5: Saving vector database...")
            self.vector_db.save_database()
            
            processing_time = time.time() - start_time
            results["processing_time"] = processing_time
            
            logger.info(f"\n✅ Pipeline completed successfully in {processing_time:.2f} seconds")
            
        except Exception as e:
            error_msg = f"Pipeline failed: {str(e)}"
            logger.error(error_msg)
            results["errors"].append(error_msg)
        
        return results
    
    def test_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Test semantic search functionality
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of search results
        """
        logger.info(f"\n🔍 Testing search with query: '{query}'")
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.get_single_embedding(query)
            
            if query_embedding is None:
                logger.error("Failed to generate query embedding")
                return []
            
            # Search vector database
            search_results = self.vector_db.search(
                query_embedding=query_embedding,
                top_k=top_k,
                min_score=0.3  # Minimum similarity threshold
            )
            
            logger.info(f"Found {len(search_results)} relevant results")
            
            # Format results for display
            formatted_results = []
            for i, result in enumerate(search_results, 1):
                formatted_result = {
                    "rank": i,
                    "chunk_id": result.chunk_id,
                    "similarity_score": round(result.similarity_score, 4),
                    "text_preview": result.text[:200] + "..." if len(result.text) > 200 else result.text,
                    "metadata": {
                        "document_name": result.metadata.get('document_name', 'unknown'),
                        "policy_type": result.metadata.get('policy_type', 'unknown'),
                        "chunk_type": result.metadata.get('chunk_type', 'unknown')
                    }
                }
                formatted_results.append(formatted_result)
                
                # Print result summary
                print(f"\n{i}. Score: {result.similarity_score:.4f} | Document: {result.metadata.get('document_name', 'unknown')}")
                print(f"   Preview: {result.text[:150]}{'...' if len(result.text) > 150 else ''}")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        stats = {
            "embedding_service": self.embedding_service.get_stats(),
            "vector_database": self.vector_db.get_stats(),
            "document_loader": {
                "documents_directory": self.documents_path,
                "supported_extensions": [".md"]
            }
        }
        return stats
    
    def print_stats(self):
        """Print comprehensive pipeline statistics"""
        stats = self.get_pipeline_stats()
        
        print("\n📊 Pipeline Statistics:")
        print("=" * 50)
        
        print("\n🔤 Embedding Service:")
        for key, value in stats["embedding_service"].items():
            print(f"  {key}: {value}")
        
        print("\n🗄️ Vector Database:")
        for key, value in stats["vector_database"].items():
            print(f"  {key}: {value}")
        
        print("\n📄 Document Loader:")
        for key, value in stats["document_loader"].items():
            print(f"  {key}: {value}")


def main():
    """Main function to run the embedding pipeline test"""
    print("🚀 Starting Bajaj Insurance RAG Embedding Pipeline Test")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = EmbeddingPipeline()
    
    # Process documents (limit to 2 for testing)
    print("\n📝 Processing documents...")
    results = pipeline.process_documents(limit_documents=2)
    
    print("\n📋 Processing Results:")
    for key, value in results.items():
        if key != "errors":
            print(f"  {key}: {value}")
    
    if results["errors"]:
        print("\n❌ Errors:")
        for error in results["errors"]:
            print(f"  - {error}")
    
    # Print comprehensive stats
    pipeline.print_stats()
    
    # Test some searches if processing was successful
    if results["embeddings_stored"] > 0:
        print("\n" + "=" * 60)
        print("🔍 Testing Semantic Search")
        
        test_queries = [
            "health insurance coverage for medical expenses",
            "car insurance premium calculation",
            "policy claim process and documentation",
            "coverage limits and exclusions"
        ]
        
        for query in test_queries:
            pipeline.test_search(query, top_k=3)
            print("-" * 40)
    
    print("\n✅ Pipeline test completed!")


if __name__ == "__main__":
    main()
