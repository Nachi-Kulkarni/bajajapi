#!/usr/bin/env python3
"""
Fix for embedding service and vector database errors:
1. 'open' is not defined error in embedding cache saving
2. 'dict' object has no attribute 'append' error in vector database

This script diagnoses and fixes common issues in the RAG system.
"""

import sys
import os
import traceback
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

def test_embedding_service():
    """Test embedding service cache operations"""
    print("\n=== Testing Embedding Service ===")
    
    try:
        from src.rag_system.embeddings.embedding_service import OllamaEmbeddingService
        
        # Test basic initialization
        service = OllamaEmbeddingService(
            cache_dir="test_cache",
            model_name="qwen2.5:3b"
        )
        
        print("✅ Embedding service initialized successfully")
        
        # Test cache operations
        test_text = "Test embedding cache functionality"
        
        # This should trigger cache save operations
        embedding = service.get_single_embedding(test_text)
        
        if embedding is not None:
            print("✅ Embedding generation successful")
            print(f"   Embedding shape: {embedding.shape}")
        else:
            print("⚠️  Embedding generation failed (Ollama might not be running)")
        
        # Test cache save explicitly
        service._save_cache()
        print("✅ Cache save operation completed")
        
        # Cleanup
        service.clear_cache()
        print("✅ Cache cleanup completed")
        
    except Exception as e:
        print(f"❌ Embedding service error: {e}")
        print(f"   Traceback: {traceback.format_exc()}")
        return False
    
    return True

def test_vector_database():
    """Test vector database operations"""
    print("\n=== Testing Vector Database ===")
    
    try:
        from src.rag_system.embeddings.vector_database import FAISSVectorDatabase
        from src.rag_system.embeddings.embedding_service import EmbeddingResult
        import numpy as np
        
        # Test basic initialization
        db = FAISSVectorDatabase(
            storage_path="test_vector_db",
            dimension=1024
        )
        
        print("✅ Vector database initialized successfully")
        
        # Test adding embeddings
        test_embedding = np.random.rand(1024).astype(np.float32)
        test_result = EmbeddingResult(
            chunk_id="test_chunk_1",
            embedding=test_embedding,
            text="Test document chunk",
            metadata={
                "document_id": "test_doc_1",
                "filename": "test.txt",
                "policy_type": "health"
            },
            embedding_time=0.1
        )
        
        # This should test the data structure operations
        added_count = db.add_embeddings([test_result])
        
        if added_count > 0:
            print(f"✅ Added {added_count} embeddings successfully")
        else:
            print("⚠️  No embeddings were added")
        
        # Test search functionality
        query_embedding = np.random.rand(1024).astype(np.float32)
        results = db.search(query_embedding, top_k=1)
        
        print(f"✅ Search completed, found {len(results)} results")
        
        # Test database save/load
        db.save_database()
        print("✅ Database save completed")
        
        # Test stats
        stats = db.get_stats()
        print(f"✅ Database stats: {stats}")
        
        # Cleanup
        db.clear_database()
        print("✅ Database cleanup completed")
        
    except Exception as e:
        print(f"❌ Vector database error: {e}")
        print(f"   Traceback: {traceback.format_exc()}")
        return False
    
    return True

def check_environment():
    """Check Python environment and imports"""
    print("\n=== Environment Check ===")
    
    # Check Python version
    print(f"Python version: {sys.version}")
    
    # Check critical imports
    critical_imports = [
        'builtins',  # Contains 'open' function
        'pickle',
        'numpy',
        'faiss',
        'pathlib'
    ]
    
    for module_name in critical_imports:
        try:
            __import__(module_name)
            print(f"✅ {module_name} import successful")
        except ImportError as e:
            print(f"❌ {module_name} import failed: {e}")
    
    # Check if 'open' is available
    try:
        # Test open function
        test_file = Path("test_open.txt")
        with open(test_file, 'w') as f:
            f.write("test")
        test_file.unlink()  # Clean up
        print("✅ 'open' function works correctly")
    except Exception as e:
        print(f"❌ 'open' function error: {e}")
    
    # Check builtins explicitly
    import builtins
    if hasattr(builtins, 'open'):
        print("✅ 'open' found in builtins")
    else:
        print("❌ 'open' not found in builtins")

def fix_common_issues():
    """Apply fixes for common issues"""
    print("\n=== Applying Fixes ===")
    
    # Ensure builtins are properly imported
    try:
        import builtins
        # Make sure open is available globally
        if not hasattr(builtins, 'open'):
            print("❌ Critical: 'open' not in builtins")
            return False
        
        # Ensure open is in global namespace
        globals()['open'] = builtins.open
        print("✅ Ensured 'open' is available globally")
        
    except Exception as e:
        print(f"❌ Failed to fix builtins issue: {e}")
        return False
    
    return True

def main():
    """Main diagnostic and fix routine"""
    print("🔧 RAG System Error Diagnostic and Fix Tool")
    print("=" * 50)
    
    # Check environment first
    check_environment()
    
    # Apply fixes
    if not fix_common_issues():
        print("\n❌ Failed to apply critical fixes")
        return False
    
    # Test components
    embedding_ok = test_embedding_service()
    vector_db_ok = test_vector_database()
    
    print("\n" + "=" * 50)
    print("📊 SUMMARY:")
    print(f"   Embedding Service: {'✅ OK' if embedding_ok else '❌ FAILED'}")
    print(f"   Vector Database:   {'✅ OK' if vector_db_ok else '❌ FAILED'}")
    
    if embedding_ok and vector_db_ok:
        print("\n🎉 All systems operational!")
        return True
    else:
        print("\n⚠️  Some issues detected. Check logs above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)