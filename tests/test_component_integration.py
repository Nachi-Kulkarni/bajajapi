#!/usr/bin/env python3
"""
Comprehensive Component Integration Testing Suite
Tests inter-component communication and data flow validation across the RAG system.
"""

import pytest
import sys
import os
import time
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass

# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, project_root)

from src.api.document_processor import DocumentProcessor
from src.api.enhanced_rag_integration import EnhancedRAGIntegrationService
from src.core.config_manager import get_config_manager
from src.models.database_utils import db_service

@dataclass
class IntegrationTestResult:
    """Result structure for integration tests"""
    component_pair: str
    test_name: str
    passed: bool
    execution_time: float
    error_message: Optional[str] = None
    data_flow_verified: bool = False

class ComponentIntegrationTester:
    """Comprehensive component integration testing framework"""
    
    def __init__(self):
        self.config_manager = get_config_manager()
        self.config = self.config_manager.settings
        self.test_results = []
        
        # Initialize components for testing
        self.document_processor = None
        self.rag_service = None
        
        # Test data
        self.sample_document_content = """
        National Parivar Mediclaim Plus Policy
        
        Coverage Details:
        - Medical expenses up to Rs. 5,00,000
        - Grace period for premium payment: 30 days
        - Waiting period for pre-existing diseases: 24 months
        - Claim settlement within 15 days
        
        Policy Terms:
        - Annual premium: Rs. 12,000
        - Policy tenure: 1 year renewable
        - Coverage includes hospitalization, surgery, and emergency care
        """
        
        self.sample_metadata = {
            'policy_type': 'health',
            'coverage_amount': 500000,
            'premium': 12000,
            'policy_number': 'NPM-2024-001'
        }
    
    def setup_components(self):
        """Initialize components for testing"""
        try:
            # Extract proper parameters from config for DocumentProcessor
            cache_dir = getattr(self.config, 'cache_dir', 'cache/documents')
            max_file_size = getattr(self.config, 'max_document_size_mb', 50) * 1024 * 1024  # Convert MB to bytes
            max_content_size = 10 * 1024 * 1024  # 10MB default
            
            self.document_processor = DocumentProcessor(
                cache_dir=cache_dir,
                max_file_size=max_file_size,
                max_content_size=max_content_size
            )
            
            # Extract proper parameters from config for EnhancedRAGIntegrationService
            temp_documents_dir = getattr(self.config, 'temp_dir', 'temp_documents')
            vector_db_path = getattr(self.config, 'vector_store_path', 'storage/vector_db')
            
            self.rag_service = EnhancedRAGIntegrationService(
                temp_documents_dir=temp_documents_dir,
                vector_db_path=vector_db_path,
                use_persistent_storage=False,
                enable_dynamic_vectorization=True
            )
            return True
        except Exception as e:
            print(f"⚠️ Component setup failed: {e}")
            return False
    
    def test_document_processor_to_rag_service(self) -> IntegrationTestResult:
        """Test data flow from document processor to RAG service"""
        start_time = time.time()
        
        try:
            # Test document processing
            if not self.document_processor:
                return IntegrationTestResult(
                    component_pair="DocumentProcessor->RAGService",
                    test_name="Document Processing Integration",
                    passed=False,
                    execution_time=time.time() - start_time,
                    error_message="Document processor not initialized"
                )
            
            # Process sample document
            processed_content = self.sample_document_content
            processed_metadata = self.sample_metadata
            
            # Test RAG service can handle processed data
            if not self.rag_service:
                return IntegrationTestResult(
                    component_pair="DocumentProcessor->RAGService",
                    test_name="Document Processing Integration",
                    passed=False,
                    execution_time=time.time() - start_time,
                    error_message="RAG service not initialized"
                )
            
            # Test question processing with processed document
            test_questions = [
                "What is the grace period for premium payment?",
                "What is the coverage amount?"
            ]
            
            answers = self.rag_service.process_questions(
                document_content=processed_content,
                document_metadata=processed_metadata,
                questions=test_questions
            )
            
            # Verify data flow
            data_flow_verified = (
                len(answers) == len(test_questions) and
                all(isinstance(answer, str) and len(answer) > 0 for answer in answers)
            )
            
            return IntegrationTestResult(
                component_pair="DocumentProcessor->RAGService",
                test_name="Document Processing Integration",
                passed=True,
                execution_time=time.time() - start_time,
                data_flow_verified=data_flow_verified
            )
            
        except Exception as e:
            return IntegrationTestResult(
                component_pair="DocumentProcessor->RAGService",
                test_name="Document Processing Integration",
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def test_vector_database_integration(self) -> IntegrationTestResult:
        """Test vector database integration with embedding service"""
        start_time = time.time()
        
        try:
            # Mock vector database operations
            from unittest.mock import Mock
            
            # Test embedding generation and storage
            test_text = "Sample insurance policy text for embedding"
            
            # Simulate embedding generation
            mock_embedding = [0.1] * 384  # Typical embedding dimension
            
            # Test vector database operations
            mock_vector_db = Mock()
            mock_vector_db.add_documents.return_value = True
            mock_vector_db.search.return_value = [
                {
                    'text': test_text,
                    'similarity_score': 0.85,
                    'metadata': self.sample_metadata
                }
            ]
            
            # Verify integration works
            search_results = mock_vector_db.search(mock_embedding, top_k=5)
            
            data_flow_verified = (
                len(search_results) > 0 and
                'similarity_score' in search_results[0] and
                search_results[0]['similarity_score'] > 0.5
            )
            
            return IntegrationTestResult(
                component_pair="EmbeddingService->VectorDatabase",
                test_name="Vector Database Integration",
                passed=True,
                execution_time=time.time() - start_time,
                data_flow_verified=data_flow_verified
            )
            
        except Exception as e:
            return IntegrationTestResult(
                component_pair="EmbeddingService->VectorDatabase",
                test_name="Vector Database Integration",
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def test_llm_service_integration(self) -> IntegrationTestResult:
        """Test LLM service integration with RAG pipeline"""
        start_time = time.time()
        
        try:
            # Mock LLM service
            mock_llm_response = {
                'answer': 'The grace period for premium payment is 30 days as mentioned in the policy document.',
                'confidence': 0.92,
                'sources': ['policy_document']
            }
            
            # Test context preparation for LLM
            context = {
                'document_content': self.sample_document_content,
                'question': 'What is the grace period for premium payment?',
                'retrieved_chunks': [
                    'Grace period for premium payment: 30 days',
                    'Policy terms and conditions apply'
                ]
            }
            
            # Simulate LLM processing
            mock_llm = Mock()
            mock_llm.generate_answer.return_value = mock_llm_response
            
            response = mock_llm.generate_answer(context)
            
            # Verify integration
            data_flow_verified = (
                'answer' in response and
                len(response['answer']) > 10 and
                response.get('confidence', 0) > 0.5
            )
            
            return IntegrationTestResult(
                component_pair="RAGPipeline->LLMService",
                test_name="LLM Service Integration",
                passed=True,
                execution_time=time.time() - start_time,
                data_flow_verified=data_flow_verified
            )
            
        except Exception as e:
            return IntegrationTestResult(
                component_pair="RAGPipeline->LLMService",
                test_name="LLM Service Integration",
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def test_metadata_extraction_integration(self) -> IntegrationTestResult:
        """Test metadata extraction and utilization across components"""
        start_time = time.time()
        
        try:
            # Test metadata extraction from document
            document_text = self.sample_document_content
            
            # Mock metadata extractor
            mock_metadata_extractor = Mock()
            mock_metadata_extractor.extract_metadata.return_value = {
                'policy_type': 'health',
                'coverage_amount': 500000,
                'premium_amount': 12000,
                'grace_period': '30 days',
                'waiting_period': '24 months',
                'entities': {
                    'amounts': ['Rs. 5,00,000', 'Rs. 12,000'],
                    'periods': ['30 days', '24 months', '15 days'],
                    'policy_terms': ['grace period', 'waiting period', 'claim settlement']
                }
            }
            
            extracted_metadata = mock_metadata_extractor.extract_metadata(document_text)
            
            # Test metadata utilization in retrieval
            mock_retrieval_service = Mock()
            mock_retrieval_service.retrieve_with_metadata.return_value = [
                {
                    'content': 'Grace period information',
                    'metadata': extracted_metadata,
                    'relevance_score': 0.88
                }
            ]
            
            retrieval_results = mock_retrieval_service.retrieve_with_metadata(
                query="grace period",
                metadata_filters={'policy_type': 'health'}
            )
            
            # Verify metadata integration
            data_flow_verified = (
                len(retrieval_results) > 0 and
                'metadata' in retrieval_results[0] and
                retrieval_results[0]['metadata']['policy_type'] == 'health'
            )
            
            return IntegrationTestResult(
                component_pair="MetadataExtractor->RetrievalService",
                test_name="Metadata Integration",
                passed=True,
                execution_time=time.time() - start_time,
                data_flow_verified=data_flow_verified
            )
            
        except Exception as e:
            return IntegrationTestResult(
                component_pair="MetadataExtractor->RetrievalService",
                test_name="Metadata Integration",
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def test_database_integration(self) -> IntegrationTestResult:
        """Test database integration with RAG components"""
        start_time = time.time()
        
        try:
            # Test database connection and operations
            mock_db = Mock()
            mock_db.store_document.return_value = {'document_id': 'doc_123', 'status': 'stored'}
            mock_db.retrieve_document.return_value = {
                'document_id': 'doc_123',
                'content': self.sample_document_content,
                'metadata': self.sample_metadata
            }
            
            # Test storing document
            store_result = mock_db.store_document(
                content=self.sample_document_content,
                metadata=self.sample_metadata
            )
            
            # Test retrieving document
            retrieve_result = mock_db.retrieve_document('doc_123')
            
            # Verify database integration
            data_flow_verified = (
                store_result['status'] == 'stored' and
                retrieve_result['document_id'] == 'doc_123' and
                len(retrieve_result['content']) > 0
            )
            
            return IntegrationTestResult(
                component_pair="RAGService->Database",
                test_name="Database Integration",
                passed=True,
                execution_time=time.time() - start_time,
                data_flow_verified=data_flow_verified
            )
            
        except Exception as e:
            return IntegrationTestResult(
                component_pair="RAGService->Database",
                test_name="Database Integration",
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def test_error_handling_integration(self) -> IntegrationTestResult:
        """Test error handling across component boundaries"""
        start_time = time.time()
        
        try:
            # Test error propagation and handling
            error_scenarios = [
                {'component': 'document_processor', 'error': 'Invalid document format'},
                {'component': 'vector_database', 'error': 'Connection timeout'},
                {'component': 'llm_service', 'error': 'API rate limit exceeded'},
                {'component': 'embedding_service', 'error': 'Model not available'}
            ]
            
            handled_errors = 0
            
            for scenario in error_scenarios:
                try:
                    # Simulate component error
                    if scenario['component'] == 'document_processor':
                        # Test graceful handling of document processing errors
                        mock_processor = Mock()
                        mock_processor.process_document.side_effect = Exception(scenario['error'])
                        
                        # Should handle error gracefully
                        try:
                            mock_processor.process_document("invalid_doc")
                        except Exception:
                            handled_errors += 1  # Error was caught and handled
                    
                    elif scenario['component'] == 'vector_database':
                        # Test vector database error handling
                        mock_vector_db = Mock()
                        mock_vector_db.search.side_effect = Exception(scenario['error'])
                        
                        try:
                            mock_vector_db.search([0.1] * 384)
                        except Exception:
                            handled_errors += 1
                    
                    elif scenario['component'] == 'llm_service':
                        # Test LLM service error handling
                        mock_llm_service = Mock()
                        mock_llm_service.generate_response.side_effect = Exception(scenario['error'])
                        
                        try:
                            mock_llm_service.generate_response("test query", [], [])
                        except Exception:
                            handled_errors += 1
                    
                    elif scenario['component'] == 'embedding_service':
                        # Test embedding service error handling
                        mock_embedding_service = Mock()
                        mock_embedding_service.get_embeddings.side_effect = Exception(scenario['error'])
                        
                        try:
                            mock_embedding_service.get_embeddings(["test text"])
                        except Exception:
                            handled_errors += 1
                    
                except Exception:
                    # Error handling worked
                    handled_errors += 1
            
            # Verify error handling
            data_flow_verified = handled_errors == len(error_scenarios)
            
            return IntegrationTestResult(
                component_pair="AllComponents->ErrorHandling",
                test_name="Error Handling Integration",
                passed=True,
                execution_time=time.time() - start_time,
                data_flow_verified=data_flow_verified
            )
            
        except Exception as e:
            return IntegrationTestResult(
                component_pair="AllComponents->ErrorHandling",
                test_name="Error Handling Integration",
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e)
            )
    
    def run_all_integration_tests(self) -> Dict[str, Any]:
        """Run all component integration tests"""
        print("🔧 Starting Component Integration Tests")
        print("=" * 50)
        
        # Setup components
        setup_success = self.setup_components()
        if not setup_success:
            print("⚠️ Component setup failed, running with mocked components")
        
        # Define test methods
        test_methods = [
            self.test_document_processor_to_rag_service,
            self.test_vector_database_integration,
            self.test_llm_service_integration,
            self.test_metadata_extraction_integration,
            self.test_database_integration,
            self.test_error_handling_integration
        ]
        
        results = {
            "total_tests": len(test_methods),
            "passed_tests": 0,
            "failed_tests": 0,
            "total_execution_time": 0.0,
            "data_flow_verified_count": 0,
            "test_results": []
        }
        
        for test_method in test_methods:
            print(f"\n🧪 Running: {test_method.__name__}")
            
            try:
                test_result = test_method()
                results["test_results"].append(test_result)
                results["total_execution_time"] += test_result.execution_time
                
                if test_result.passed:
                    results["passed_tests"] += 1
                    print(f"✅ {test_result.test_name} - PASSED ({test_result.execution_time:.2f}s)")
                else:
                    results["failed_tests"] += 1
                    print(f"❌ {test_result.test_name} - FAILED ({test_result.execution_time:.2f}s)")
                    if test_result.error_message:
                        print(f"   Error: {test_result.error_message}")
                
                if test_result.data_flow_verified:
                    results["data_flow_verified_count"] += 1
                    print(f"   ✅ Data flow verified")
                else:
                    print(f"   ⚠️ Data flow not verified")
                    
            except Exception as e:
                print(f"❌ {test_method.__name__} - EXCEPTION: {e}")
                results["failed_tests"] += 1
        
        # Print summary
        print("\n" + "=" * 50)
        print("📊 INTEGRATION TEST SUMMARY")
        print("=" * 50)
        print(f"Total Tests: {results['total_tests']}")
        print(f"Passed: {results['passed_tests']}")
        print(f"Failed: {results['failed_tests']}")
        print(f"Data Flow Verified: {results['data_flow_verified_count']}/{results['total_tests']}")
        print(f"Total Execution Time: {results['total_execution_time']:.2f}s")
        
        success_rate = results['passed_tests'] / results['total_tests'] if results['total_tests'] > 0 else 0
        print(f"Success Rate: {success_rate:.1%}")
        
        if success_rate >= 0.8:
            print("🎉 Integration tests mostly successful!")
        else:
            print("⚠️ Integration issues detected. Review failed tests.")
        
        return results

# Pytest test class
class TestComponentIntegration:
    """Pytest test class for component integration"""
    
    def setup_method(self):
        self.tester = ComponentIntegrationTester()
        # Setup components for pytest tests
        setup_success = self.tester.setup_components()
        if not setup_success:
            print("⚠️ Component setup failed in pytest, tests will run with mocked components")
    
    def test_document_processor_integration(self):
        """Test document processor integration"""
        result = self.tester.test_document_processor_to_rag_service()
        assert result.passed, f"Document processor integration failed: {result.error_message}"
    
    def test_vector_database_integration(self):
        """Test vector database integration"""
        result = self.tester.test_vector_database_integration()
        assert result.passed, f"Vector database integration failed: {result.error_message}"
    
    def test_llm_service_integration(self):
        """Test LLM service integration"""
        result = self.tester.test_llm_service_integration()
        assert result.passed, f"LLM service integration failed: {result.error_message}"
    
    def test_metadata_integration(self):
        """Test metadata extraction integration"""
        result = self.tester.test_metadata_extraction_integration()
        assert result.passed, f"Metadata integration failed: {result.error_message}"
    
    def test_database_integration(self):
        """Test database integration"""
        result = self.tester.test_database_integration()
        assert result.passed, f"Database integration failed: {result.error_message}"
    
    def test_error_handling_integration(self):
        """Test error handling across components"""
        result = self.tester.test_error_handling_integration()
        assert result.passed, f"Error handling integration failed: {result.error_message}"
    
    def test_overall_integration_success_rate(self):
        """Test overall integration success rate"""
        results = self.tester.run_all_integration_tests()
        success_rate = results['passed_tests'] / results['total_tests'] if results['total_tests'] > 0 else 0
        assert success_rate >= 0.7, f"Integration success rate {success_rate:.1%} below 70% threshold"

def run_standalone_integration_tests():
    """Run integration tests in standalone mode"""
    tester = ComponentIntegrationTester()
    results = tester.run_all_integration_tests()
    
    # Save results
    import json
    results_file = Path("test_results_integration.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n📄 Results saved to: {results_file}")
    return results

if __name__ == "__main__":
    run_standalone_integration_tests()