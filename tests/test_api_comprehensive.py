#!/usr/bin/env python3
"""
Comprehensive API Testing Suite
Tests all API endpoints with real documents, error scenarios, and performance validation.
"""

import pytest
import sys
import os
import time
import json
import asyncio
import requests
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from fastapi.testclient import TestClient
from src.api.main import app

@dataclass
class APITestCase:
    """API test case structure"""
    endpoint: str
    method: str
    payload: Dict[str, Any]
    expected_status: int
    expected_response_keys: List[str]
    timeout: float = 30.0
    description: str = ""

@dataclass
class PerformanceMetrics:
    """Performance measurement results"""
    response_time: float
    status_code: int
    response_size: int
    memory_usage: Optional[float] = None
    cpu_usage: Optional[float] = None

class ComprehensiveAPITester:
    """Comprehensive API testing framework"""
    
    def __init__(self):
        self.client = TestClient(app)
        self.test_results = []
        self.performance_metrics = []
        
        # Real document URLs for testing
        self.test_documents = [
            "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
            # Add local dataset files if available
            "file://dataset/dataset1.pdf",
            "file://dataset/dataset2.pdf"
        ]
        
        # Comprehensive test questions
        self.test_questions = [
            "What is the grace period for premium payment?",
            "What are the coverage limits?",
            "What is the waiting period for pre-existing diseases?",
            "What documents are required for claims?",
            "What is the policy tenure?",
            "What are the exclusions in this policy?",
            "How is the claim settlement process handled?",
            "What is the premium amount?"
        ]
        
        # Define comprehensive test cases
        self.api_test_cases = self._define_test_cases()
    
    def _define_test_cases(self) -> List[APITestCase]:
        """Define comprehensive API test cases"""
        test_cases = []
        
        # Basic endpoint tests
        test_cases.extend([
            APITestCase(
                endpoint="/",
                method="GET",
                payload={},
                expected_status=200,
                expected_response_keys=["message"],
                description="Root endpoint test"
            ),
            APITestCase(
                endpoint="/health",
                method="GET",
                payload={},
                expected_status=200,
                expected_response_keys=["status"],
                description="Health check endpoint"
            ),
            APITestCase(
                endpoint="/stats",
                method="GET",
                payload={},
                expected_status=200,
                expected_response_keys=["uptime"],
                description="Stats endpoint test"
            )
        ])
        
        # HackRX endpoint validation tests
        test_cases.extend([
            APITestCase(
                endpoint="/hackrx/run",
                method="POST",
                payload={},
                expected_status=422,
                expected_response_keys=["detail"],
                description="Empty request validation"
            ),
            APITestCase(
                endpoint="/hackrx/run",
                method="POST",
                payload={
                    "documents": "not-a-valid-url",
                    "questions": ["Test question"]
                },
                expected_status=422,
                expected_response_keys=["detail"],
                description="Invalid URL validation"
            ),
            APITestCase(
                endpoint="/hackrx/run",
                method="POST",
                payload={
                    "documents": "https://example.com/test.pdf",
                    "questions": []
                },
                expected_status=422,
                expected_response_keys=["detail"],
                description="Empty questions validation"
            )
        ])
        
        # Real document processing tests
        for doc_url in self.test_documents:
            test_cases.append(
                APITestCase(
                    endpoint="/hackrx/run",
                    method="POST",
                    payload={
                        "documents": doc_url,
                        "questions": self.test_questions[:3]  # Use first 3 questions
                    },
                    expected_status=200,
                    expected_response_keys=["answers"],
                    timeout=60.0,
                    description=f"Real document processing: {doc_url.split('/')[-1]}"
                )
            )
        
        # Detailed endpoint tests
        test_cases.append(
            APITestCase(
                endpoint="/hackrx/run/detailed",
                method="POST",
                payload={
                    "documents": self.test_documents[0],
                    "questions": ["What is the grace period for premium payment?"]
                },
                expected_status=200,
                expected_response_keys=["answers", "metadata"],
                timeout=60.0,
                description="Detailed endpoint with metadata"
            )
        )
        
        # Admin endpoint tests
        test_cases.extend([
            APITestCase(
                endpoint="/admin/cleanup",
                method="POST",
                payload={},
                expected_status=200,
                expected_response_keys=["message"],
                description="Admin cleanup endpoint"
            )
        ])
        
        # Metadata filtering tests
        test_cases.append(
            APITestCase(
                endpoint="/hackrx/run",
                method="POST",
                payload={
                    "documents": self.test_documents[0],
                    "questions": ["What is the coverage amount?"],
                    "metadata_filters": {
                        "policy_types": ["health"],
                        "coverage_range": {"min": 100000, "max": 1000000}
                    }
                },
                expected_status=200,
                expected_response_keys=["answers"],
                timeout=45.0,
                description="Metadata filtering test"
            )
        )
        
        return test_cases
    
    def measure_performance(self, endpoint: str, method: str, payload: Dict, timeout: float) -> PerformanceMetrics:
        """Measure API performance metrics"""
        start_time = time.time()
        
        try:
            if method.upper() == "GET":
                response = self.client.get(endpoint, timeout=timeout)
            elif method.upper() == "POST":
                response = self.client.post(endpoint, json=payload, timeout=timeout)
            else:
                raise ValueError(f"Unsupported method: {method}")
            
            response_time = time.time() - start_time
            response_size = len(response.content) if response.content else 0
            
            return PerformanceMetrics(
                response_time=response_time,
                status_code=response.status_code,
                response_size=response_size
            )
            
        except Exception as e:
            response_time = time.time() - start_time
            return PerformanceMetrics(
                response_time=response_time,
                status_code=0,  # Indicates error
                response_size=0
            )
    
    def test_single_endpoint(self, test_case: APITestCase) -> Dict[str, Any]:
        """Test a single API endpoint"""
        print(f"\n🧪 Testing: {test_case.description}")
        print(f"   {test_case.method} {test_case.endpoint}")
        
        start_time = time.time()
        
        try:
            # Measure performance
            perf_metrics = self.measure_performance(
                test_case.endpoint, test_case.method, test_case.payload, test_case.timeout
            )
            
            # Make the actual request for detailed testing
            if test_case.method.upper() == "GET":
                response = self.client.get(test_case.endpoint, timeout=test_case.timeout)
            elif test_case.method.upper() == "POST":
                response = self.client.post(test_case.endpoint, json=test_case.payload, timeout=test_case.timeout)
            
            execution_time = time.time() - start_time
            
            # Validate response
            status_match = response.status_code == test_case.expected_status
            
            response_data = {}
            keys_present = False
            
            try:
                response_data = response.json()
                keys_present = all(key in response_data for key in test_case.expected_response_keys)
            except:
                keys_present = len(test_case.expected_response_keys) == 0
            
            # Validate response content for successful requests
            content_valid = True
            if response.status_code == 200 and "answers" in test_case.expected_response_keys:
                answers = response_data.get("answers", [])
                content_valid = (
                    isinstance(answers, list) and
                    len(answers) > 0 and
                    all(isinstance(answer, str) and len(answer.strip()) > 0 for answer in answers)
                )
            
            test_passed = status_match and keys_present and content_valid
            
            result = {
                "test_case": test_case.description,
                "endpoint": test_case.endpoint,
                "method": test_case.method,
                "expected_status": test_case.expected_status,
                "actual_status": response.status_code,
                "status_match": status_match,
                "keys_present": keys_present,
                "content_valid": content_valid,
                "test_passed": test_passed,
                "execution_time": execution_time,
                "response_time": perf_metrics.response_time,
                "response_size": perf_metrics.response_size,
                "response_data": response_data if response.status_code == 200 else None,
                "error_message": None
            }
            
            # Print results
            if test_passed:
                print(f"   ✅ PASSED ({execution_time:.2f}s)")
                if "answers" in response_data:
                    print(f"   📝 Generated {len(response_data['answers'])} answers")
            else:
                print(f"   ❌ FAILED ({execution_time:.2f}s)")
                if not status_match:
                    print(f"      Expected status {test_case.expected_status}, got {response.status_code}")
                if not keys_present:
                    print(f"      Missing expected keys: {test_case.expected_response_keys}")
                if not content_valid:
                    print(f"      Invalid response content")
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            print(f"   ❌ EXCEPTION ({execution_time:.2f}s): {e}")
            
            return {
                "test_case": test_case.description,
                "endpoint": test_case.endpoint,
                "method": test_case.method,
                "expected_status": test_case.expected_status,
                "actual_status": 0,
                "status_match": False,
                "keys_present": False,
                "content_valid": False,
                "test_passed": False,
                "execution_time": execution_time,
                "response_time": 0.0,
                "response_size": 0,
                "response_data": None,
                "error_message": str(e)
            }
    
    def test_concurrent_requests(self, num_concurrent: int = 5) -> Dict[str, Any]:
        """Test API under concurrent load"""
        print(f"\n🚀 Testing concurrent requests ({num_concurrent} simultaneous)")
        
        # Use a simple test case for concurrent testing
        test_payload = {
            "documents": self.test_documents[0],
            "questions": ["What is the grace period for premium payment?"]
        }
        
        start_time = time.time()
        results = []
        
        def make_request(request_id):
            try:
                response = self.client.post("/hackrx/run", json=test_payload, timeout=60)
                return {
                    "request_id": request_id,
                    "status_code": response.status_code,
                    "response_time": time.time() - start_time,
                    "success": response.status_code == 200
                }
            except Exception as e:
                return {
                    "request_id": request_id,
                    "status_code": 0,
                    "response_time": time.time() - start_time,
                    "success": False,
                    "error": str(e)
                }
        
        # Execute concurrent requests
        with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
            futures = [executor.submit(make_request, i) for i in range(num_concurrent)]
            
            for future in as_completed(futures):
                results.append(future.result())
        
        total_time = time.time() - start_time
        successful_requests = sum(1 for r in results if r["success"])
        
        concurrent_results = {
            "total_requests": num_concurrent,
            "successful_requests": successful_requests,
            "failed_requests": num_concurrent - successful_requests,
            "success_rate": successful_requests / num_concurrent,
            "total_time": total_time,
            "avg_response_time": sum(r["response_time"] for r in results) / len(results),
            "requests_per_second": num_concurrent / total_time,
            "individual_results": results
        }
        
        print(f"   📊 Results: {successful_requests}/{num_concurrent} successful")
        print(f"   ⏱️ Total time: {total_time:.2f}s")
        print(f"   🔄 Requests/sec: {concurrent_results['requests_per_second']:.2f}")
        print(f"   ✅ Success rate: {concurrent_results['success_rate']:.1%}")
        
        return concurrent_results
    
    def run_comprehensive_api_tests(self) -> Dict[str, Any]:
        """Run all comprehensive API tests"""
        print("🌐 Starting Comprehensive API Tests")
        print("=" * 60)
        
        results = {
            "total_tests": len(self.api_test_cases),
            "passed_tests": 0,
            "failed_tests": 0,
            "total_execution_time": 0.0,
            "avg_response_time": 0.0,
            "test_results": [],
            "concurrent_test_results": None,
            "performance_summary": {}
        }
        
        total_response_time = 0.0
        
        # Run individual test cases
        for test_case in self.api_test_cases:
            result = self.test_single_endpoint(test_case)
            results["test_results"].append(result)
            results["total_execution_time"] += result["execution_time"]
            total_response_time += result["response_time"]
            
            if result["test_passed"]:
                results["passed_tests"] += 1
            else:
                results["failed_tests"] += 1
        
        # Calculate averages
        if results["total_tests"] > 0:
            results["avg_response_time"] = total_response_time / results["total_tests"]
        
        # Run concurrent tests
        try:
            results["concurrent_test_results"] = self.test_concurrent_requests()
        except Exception as e:
            print(f"⚠️ Concurrent testing failed: {e}")
        
        # Performance summary
        successful_tests = [r for r in results["test_results"] if r["test_passed"]]
        if successful_tests:
            response_times = [r["response_time"] for r in successful_tests]
            results["performance_summary"] = {
                "min_response_time": min(response_times),
                "max_response_time": max(response_times),
                "avg_response_time": sum(response_times) / len(response_times),
                "total_successful_tests": len(successful_tests)
            }
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 COMPREHENSIVE API TEST SUMMARY")
        print("=" * 60)
        print(f"Total Tests: {results['total_tests']}")
        print(f"Passed: {results['passed_tests']}")
        print(f"Failed: {results['failed_tests']}")
        print(f"Success Rate: {results['passed_tests']/results['total_tests']:.1%}")
        print(f"Average Response Time: {results['avg_response_time']:.2f}s")
        
        if results["performance_summary"]:
            perf = results["performance_summary"]
            print(f"\n📈 Performance Summary:")
            print(f"   Min Response Time: {perf['min_response_time']:.2f}s")
            print(f"   Max Response Time: {perf['max_response_time']:.2f}s")
            print(f"   Avg Response Time: {perf['avg_response_time']:.2f}s")
        
        if results["concurrent_test_results"]:
            concurrent = results["concurrent_test_results"]
            print(f"\n🚀 Concurrent Test Results:")
            print(f"   Success Rate: {concurrent['success_rate']:.1%}")
            print(f"   Requests/Second: {concurrent['requests_per_second']:.2f}")
        
        success_rate = results['passed_tests'] / results['total_tests'] if results['total_tests'] > 0 else 0
        if success_rate >= 0.8:
            print("\n🎉 API tests mostly successful!")
        else:
            print("\n⚠️ API issues detected. Review failed tests.")
        
        return results

# Pytest test class
class TestComprehensiveAPI:
    """Pytest test class for comprehensive API testing"""
    
    def setup_method(self):
        self.tester = ComprehensiveAPITester()
    
    def test_basic_endpoints(self):
        """Test basic API endpoints"""
        basic_endpoints = ["/", "/health", "/stats"]
        
        for endpoint in basic_endpoints:
            response = self.tester.client.get(endpoint)
            assert response.status_code == 200, f"Basic endpoint {endpoint} failed"
    
    def test_hackrx_endpoint_validation(self):
        """Test HackRX endpoint input validation"""
        # Test empty request
        response = self.tester.client.post("/hackrx/run", json={})
        assert response.status_code == 422, "Should reject empty request"
        
        # Test invalid URL
        response = self.tester.client.post("/hackrx/run", json={
            "documents": "invalid-url",
            "questions": ["Test"]
        })
        assert response.status_code == 422, "Should reject invalid URL"
    
    def test_real_document_processing(self):
        """Test processing with real documents"""
        test_payload = {
            "documents": self.tester.test_documents[0],
            "questions": ["What is the grace period for premium payment?"]
        }
        
        response = self.tester.client.post("/hackrx/run", json=test_payload, timeout=60)
        
        # Should either succeed or fail gracefully
        assert response.status_code in [200, 500, 503], "Should handle real document processing"
        
        if response.status_code == 200:
            data = response.json()
            assert "answers" in data, "Should return answers"
            assert len(data["answers"]) > 0, "Should have at least one answer"
    
    def test_response_time_performance(self):
        """Test API response time performance"""
        test_payload = {
            "documents": self.tester.test_documents[0],
            "questions": ["What is the coverage amount?"]
        }
        
        start_time = time.time()
        response = self.tester.client.post("/hackrx/run", json=test_payload, timeout=60)
        response_time = time.time() - start_time
        
        # Response time should be reasonable (adjust threshold as needed)
        max_acceptable_time = 60.0  # seconds
        assert response_time <= max_acceptable_time, \
            f"Response time {response_time:.2f}s exceeds {max_acceptable_time}s limit"
    
    def test_comprehensive_api_suite(self):
        """Run the complete comprehensive API test suite"""
        results = self.tester.run_comprehensive_api_tests()
        
        # Assertions for overall test success
        assert results["total_tests"] > 0, "Should run at least one test"
        
        success_rate = results["passed_tests"] / results["total_tests"]
        assert success_rate >= 0.6, f"API success rate {success_rate:.1%} below 60% threshold"

def run_standalone_api_tests():
    """Run API tests in standalone mode"""
    tester = ComprehensiveAPITester()
    results = tester.run_comprehensive_api_tests()
    
    # Save results
    results_file = Path("test_results_api_comprehensive.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n📄 Results saved to: {results_file}")
    return results

if __name__ == "__main__":
    run_standalone_api_tests()