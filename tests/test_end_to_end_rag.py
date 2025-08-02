#!/usr/bin/env python3
"""
Comprehensive End-to-End RAG Testing Suite
Tests complete document processing and question answering workflows with real documents.
"""

import pytest
import sys
import os
import time
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from unittest.mock import Mock, patch
import requests
from dataclasses import dataclass

# Add src to path - multiple approaches for robustness
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(project_root, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi.testclient import TestClient
from src.api.main import app
from src.api.document_processor import DocumentProcessor
from src.api.enhanced_rag_integration import EnhancedRAGIntegrationService
from src.core.config_manager import get_config_manager

@dataclass
class RAGTestCase:
    """Test case structure for end-to-end testing"""
    document_url: str
    questions: List[str]
    expected_keywords: List[str]  # Keywords that should appear in answers
    accuracy_threshold: float = 0.8
    max_response_time: float = 30.0

@dataclass
class AccuracyMetrics:
    """Accuracy measurement results"""
    semantic_similarity: float
    keyword_coverage: float
    factual_accuracy: float
    overall_score: float
    response_time: float

class EndToEndRAGTester:
    """Comprehensive end-to-end RAG testing framework"""
    
    def __init__(self):
        self.client = TestClient(app)
        self.config_manager = get_config_manager()
        self.test_results = []
        self.accuracy_scores = []
        
        # Real test cases with insurance documents
        self.test_cases = [
            RAGTestCase(
                document_url="https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
                questions=[
                    "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
                    "What is the waiting period for pre-existing diseases (PED) to be covered?",
                    "What are the coverage limits for this policy?"
                ],
                expected_keywords=["grace period", "premium", "waiting period", "pre-existing", "coverage"],
                accuracy_threshold=0.85
            ),
            RAGTestCase(
                document_url="file://dataset/dataset1.pdf",
                questions=[
                    "What types of insurance coverage are available?",
                    "What are the claim settlement procedures?",
                    "What documents are required for claims?"
                ],
                expected_keywords=["insurance", "coverage", "claim", "settlement", "documents"],
                accuracy_threshold=0.80
            )
        ]
    
    def calculate_semantic_similarity(self, answer: str, expected_keywords: List[str]) -> float:
        """Calculate semantic similarity score based on keyword presence"""
        answer_lower = answer.lower()
        keyword_matches = sum(1 for keyword in expected_keywords if keyword.lower() in answer_lower)
        return keyword_matches / len(expected_keywords) if expected_keywords else 0.0
    
    def calculate_factual_accuracy(self, answer: str, question: str) -> float:
        """Calculate factual accuracy score (simplified implementation)"""
        # Basic checks for factual accuracy
        if not answer or len(answer.strip()) < 10:
            return 0.0
        
        # Check if answer is relevant to question
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        relevance = len(question_words.intersection(answer_words)) / len(question_words)
        
        # Check for specific patterns that indicate good answers
        quality_indicators = [
            "days", "period", "coverage", "policy", "amount", "percent", 
            "according to", "as per", "mentioned", "specified"
        ]
        
        quality_score = sum(1 for indicator in quality_indicators if indicator in answer.lower())
        quality_score = min(quality_score / 3, 1.0)  # Normalize to 0-1
        
        return (relevance + quality_score) / 2
    
    def measure_accuracy(self, answer: str, question: str, expected_keywords: List[str], response_time: float) -> AccuracyMetrics:
        """Comprehensive accuracy measurement"""
        semantic_sim = self.calculate_semantic_similarity(answer, expected_keywords)
        factual_acc = self.calculate_factual_accuracy(answer, question)
        keyword_coverage = semantic_sim  # Same as semantic similarity in this implementation
        
        # Overall score is weighted average
        overall_score = (semantic_sim * 0.3 + factual_acc * 0.5 + keyword_coverage * 0.2)
        
        return AccuracyMetrics(
            semantic_similarity=semantic_sim,
            keyword_coverage=keyword_coverage,
            factual_accuracy=factual_acc,
            overall_score=overall_score,
            response_time=response_time
        )
    
    def test_single_document_workflow(self, test_case: RAGTestCase) -> Dict[str, Any]:
        """Test complete workflow for a single document"""
        print(f"\n=== Testing Document: {test_case.document_url} ===")
        
        results = {
            "document_url": test_case.document_url,
            "questions_tested": len(test_case.questions),
            "answers": [],
            "accuracy_metrics": [],
            "overall_accuracy": 0.0,
            "avg_response_time": 0.0,
            "passed": False
        }
        
        total_response_time = 0.0
        total_accuracy = 0.0
        
        for i, question in enumerate(test_case.questions):
            print(f"\nQuestion {i+1}: {question}")
            
            # Prepare request
            request_data = {
                "documents": test_case.document_url,
                "questions": [question]
            }
            
            # Measure response time
            start_time = time.time()
            
            try:
                response = self.client.post("/hackrx/run", json=request_data, timeout=60)
                response_time = time.time() - start_time
                total_response_time += response_time
                
                print(f"Response time: {response_time:.2f}s")
                print(f"Status code: {response.status_code}")
                
                if response.status_code == 200:
                    response_data = response.json()
                    answers = response_data.get('answers', [])
                    
                    if answers:
                        answer = answers[0]
                        print(f"Answer: {answer[:200]}...")
                        
                        # Measure accuracy
                        metrics = self.measure_accuracy(
                            answer, question, test_case.expected_keywords, response_time
                        )
                        
                        results["answers"].append(answer)
                        results["accuracy_metrics"].append(metrics)
                        total_accuracy += metrics.overall_score
                        
                        print(f"Accuracy Score: {metrics.overall_score:.3f}")
                        print(f"Semantic Similarity: {metrics.semantic_similarity:.3f}")
                        print(f"Factual Accuracy: {metrics.factual_accuracy:.3f}")
                        
                    else:
                        print("❌ No answers received")
                        results["answers"].append("")
                        results["accuracy_metrics"].append(
                            AccuracyMetrics(0, 0, 0, 0, response_time)
                        )
                else:
                    print(f"❌ Request failed: {response.text}")
                    results["answers"].append("")
                    results["accuracy_metrics"].append(
                        AccuracyMetrics(0, 0, 0, 0, response_time)
                    )
                    
            except Exception as e:
                response_time = time.time() - start_time
                total_response_time += response_time
                print(f"❌ Exception occurred: {e}")
                results["answers"].append("")
                results["accuracy_metrics"].append(
                    AccuracyMetrics(0, 0, 0, 0, response_time)
                )
        
        # Calculate overall metrics
        if test_case.questions:
            results["overall_accuracy"] = total_accuracy / len(test_case.questions)
            results["avg_response_time"] = total_response_time / len(test_case.questions)
            results["passed"] = results["overall_accuracy"] >= test_case.accuracy_threshold
        
        print(f"\n📊 Overall Results:")
        print(f"Average Accuracy: {results['overall_accuracy']:.3f}")
        print(f"Average Response Time: {results['avg_response_time']:.2f}s")
        print(f"Test Passed: {'✅' if results['passed'] else '❌'}")
        
        return results
    
    def run_comprehensive_tests(self) -> Dict[str, Any]:
        """Run all end-to-end tests"""
        print("🚀 Starting Comprehensive End-to-End RAG Tests")
        print("=" * 60)
        
        all_results = {
            "test_cases_run": 0,
            "test_cases_passed": 0,
            "overall_accuracy": 0.0,
            "avg_response_time": 0.0,
            "detailed_results": [],
            "accuracy_target_met": False
        }
        
        total_accuracy = 0.0
        total_response_time = 0.0
        
        for test_case in self.test_cases:
            try:
                result = self.test_single_document_workflow(test_case)
                all_results["detailed_results"].append(result)
                all_results["test_cases_run"] += 1
                
                if result["passed"]:
                    all_results["test_cases_passed"] += 1
                
                total_accuracy += result["overall_accuracy"]
                total_response_time += result["avg_response_time"]
                
            except Exception as e:
                print(f"❌ Test case failed with exception: {e}")
                all_results["test_cases_run"] += 1
        
        # Calculate final metrics
        if all_results["test_cases_run"] > 0:
            all_results["overall_accuracy"] = total_accuracy / all_results["test_cases_run"]
            all_results["avg_response_time"] = total_response_time / all_results["test_cases_run"]
            all_results["accuracy_target_met"] = all_results["overall_accuracy"] >= 0.90
        
        # Print final summary
        print("\n" + "=" * 60)
        print("📈 FINAL TEST SUMMARY")
        print("=" * 60)
        print(f"Test Cases Run: {all_results['test_cases_run']}")
        print(f"Test Cases Passed: {all_results['test_cases_passed']}")
        print(f"Overall Accuracy: {all_results['overall_accuracy']:.3f}")
        print(f"Average Response Time: {all_results['avg_response_time']:.2f}s")
        print(f"90% Accuracy Target Met: {'✅' if all_results['accuracy_target_met'] else '❌'}")
        
        if all_results["accuracy_target_met"]:
            print("🎉 All accuracy benchmarks passed!")
        else:
            print("⚠️ Accuracy target not met. System needs improvement.")
        
        return all_results

# Pytest test functions
class TestEndToEndRAG:
    """Pytest test class for end-to-end RAG testing"""
    
    def setup_method(self):
        self.tester = EndToEndRAGTester()
    
    def test_api_health_before_rag_tests(self):
        """Ensure API is healthy before running RAG tests"""
        response = self.tester.client.get("/health")
        assert response.status_code in [200, 503], "API should be accessible"
    
    def test_hackrx_endpoint_validation(self):
        """Test HackRX endpoint input validation"""
        # Test empty request
        response = self.tester.client.post("/hackrx/run", json={})
        assert response.status_code == 422, "Should reject empty request"
        
        # Test invalid URL
        invalid_request = {
            "documents": "not-a-url",
            "questions": ["Test question"]
        }
        response = self.tester.client.post("/hackrx/run", json=invalid_request)
        assert response.status_code == 422, "Should reject invalid URL"
    
    def test_end_to_end_rag_workflow(self):
        """Main end-to-end RAG workflow test"""
        results = self.tester.run_comprehensive_tests()
        
        # Assertions for test completion
        assert results["test_cases_run"] > 0, "Should run at least one test case"
        assert results["overall_accuracy"] >= 0.0, "Should have valid accuracy score"
        assert results["avg_response_time"] > 0.0, "Should have valid response time"
        
        # Store results for reporting
        self.tester.test_results = results
    
    def test_accuracy_benchmark_target(self):
        """Test that accuracy meets 90% target"""
        if hasattr(self.tester, 'test_results') and self.tester.test_results:
            results = self.tester.test_results
        else:
            results = self.tester.run_comprehensive_tests()
        
        # This is the critical test for the 90% accuracy requirement
        accuracy_target = 0.90
        assert results["overall_accuracy"] >= accuracy_target, \
            f"Accuracy {results['overall_accuracy']:.3f} does not meet {accuracy_target:.1%} target"
    
    def test_response_time_performance(self):
        """Test that response times are reasonable"""
        if hasattr(self.tester, 'test_results') and self.tester.test_results:
            results = self.tester.test_results
        else:
            results = self.tester.run_comprehensive_tests()
        
        max_acceptable_time = 30.0  # seconds
        assert results["avg_response_time"] <= max_acceptable_time, \
            f"Average response time {results['avg_response_time']:.2f}s exceeds {max_acceptable_time}s limit"

def run_standalone_tests():
    """Run tests in standalone mode"""
    tester = EndToEndRAGTester()
    results = tester.run_comprehensive_tests()
    
    # Save results to file
    results_file = Path("test_results_end_to_end.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n📄 Results saved to: {results_file}")
    return results

if __name__ == "__main__":
    # Run standalone tests
    run_standalone_tests()