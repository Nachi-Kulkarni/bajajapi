#!/usr/bin/env python3
"""
Load Testing and Performance Framework
Tests system performance under various load conditions and concurrent requests.
"""

import pytest
import sys
import os
import time
import json
import asyncio
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import statistics
import psutil
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from fastapi.testclient import TestClient
from src.api.main import app

@dataclass
class LoadTestConfig:
    """Load test configuration"""
    concurrent_users: int
    requests_per_user: int
    ramp_up_time: float  # seconds
    test_duration: float  # seconds
    request_timeout: float  # seconds
    think_time: float  # seconds between requests

@dataclass
class PerformanceMetrics:
    """Performance metrics collection"""
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_response_time: float
    min_response_time: float
    max_response_time: float
    median_response_time: float
    p95_response_time: float
    p99_response_time: float
    requests_per_second: float
    error_rate: float
    throughput: float
    cpu_usage: List[float]
    memory_usage: List[float]
    test_duration: float

class LoadTestFramework:
    """Comprehensive load testing framework"""
    
    def __init__(self):
        self.client = TestClient(app)
        self.test_document = "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D"
        
        # Test scenarios with varying complexity
        self.test_scenarios = {
            "simple_query": {
                "question": "What is the grace period for premium payment?",
                "expected_complexity": "low"
            },
            "complex_query": {
                "question": "What are all the exclusions and waiting periods mentioned in this policy, and how do they affect coverage?",
                "expected_complexity": "high"
            },
            "numerical_query": {
                "question": "What is the annual premium amount and coverage limit?",
                "expected_complexity": "medium"
            },
            "multi_part_query": {
                "question": "What documents are required for claims and what is the settlement timeline?",
                "expected_complexity": "medium"
            }
        }
        
        # System monitoring
        self.cpu_usage_history = []
        self.memory_usage_history = []
        self.monitoring_active = False
    
    def start_system_monitoring(self):
        """Start monitoring system resources"""
        self.monitoring_active = True
        self.cpu_usage_history = []
        self.memory_usage_history = []
        
        def monitor():
            while self.monitoring_active:
                try:
                    cpu_percent = psutil.cpu_percent(interval=1)
                    memory_percent = psutil.virtual_memory().percent
                    
                    self.cpu_usage_history.append(cpu_percent)
                    self.memory_usage_history.append(memory_percent)
                except Exception as e:
                    print(f"Monitoring error: {e}")
                    break
        
        self.monitor_thread = threading.Thread(target=monitor, daemon=True)
        self.monitor_thread.start()
    
    def stop_system_monitoring(self):
        """Stop monitoring system resources"""
        self.monitoring_active = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=2)
    
    def make_api_request(self, scenario_name: str, request_id: int) -> Dict[str, Any]:
        """Make a single API request and measure performance"""
        scenario = self.test_scenarios[scenario_name]
        start_time = time.time()
        
        try:
            request_data = {
                "documents": self.test_document,
                "questions": [scenario["question"]]
            }
            
            response = self.client.post("/hackrx/run", json=request_data, timeout=30)
            response_time = time.time() - start_time
            
            result = {
                "request_id": request_id,
                "scenario": scenario_name,
                "response_time": response_time,
                "status_code": response.status_code,
                "success": response.status_code == 200,
                "timestamp": datetime.now().isoformat(),
                "response_size": len(response.content) if response.content else 0
            }
            
            if response.status_code == 200:
                try:
                    response_data = response.json()
                    answers = response_data.get('answers', [])
                    result["answer_received"] = len(answers) > 0
                    result["answer_length"] = len(answers[0]) if answers else 0
                except Exception:
                    result["answer_received"] = False
                    result["answer_length"] = 0
            else:
                result["answer_received"] = False
                result["answer_length"] = 0
                result["error_message"] = response.text[:200] if response.text else "Unknown error"
            
            return result
            
        except Exception as e:
            response_time = time.time() - start_time
            return {
                "request_id": request_id,
                "scenario": scenario_name,
                "response_time": response_time,
                "status_code": 0,
                "success": False,
                "timestamp": datetime.now().isoformat(),
                "response_size": 0,
                "answer_received": False,
                "answer_length": 0,
                "error_message": str(e)[:200]
            }
    
    def run_user_simulation(self, user_id: int, config: LoadTestConfig, scenario_name: str) -> List[Dict[str, Any]]:
        """Simulate a single user's requests"""
        results = []
        
        # Ramp-up delay
        ramp_delay = (config.ramp_up_time / config.concurrent_users) * user_id
        time.sleep(ramp_delay)
        
        print(f"🚀 User {user_id} starting requests (scenario: {scenario_name})")
        
        for request_num in range(config.requests_per_user):
            request_id = f"{user_id}_{request_num}"
            result = self.make_api_request(scenario_name, request_id)
            results.append(result)
            
            # Think time between requests
            if request_num < config.requests_per_user - 1:
                time.sleep(config.think_time)
        
        print(f"✅ User {user_id} completed {len(results)} requests")
        return results
    
    def calculate_performance_metrics(self, all_results: List[Dict[str, Any]], test_duration: float) -> PerformanceMetrics:
        """Calculate comprehensive performance metrics"""
        if not all_results:
            return PerformanceMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [], [], test_duration)
        
        successful_results = [r for r in all_results if r["success"]]
        failed_results = [r for r in all_results if not r["success"]]
        
        response_times = [r["response_time"] for r in all_results]
        successful_response_times = [r["response_time"] for r in successful_results]
        
        total_requests = len(all_results)
        successful_requests = len(successful_results)
        failed_requests = len(failed_results)
        
        # Calculate percentiles
        if successful_response_times:
            sorted_times = sorted(successful_response_times)
            p95_index = int(0.95 * len(sorted_times))
            p99_index = int(0.99 * len(sorted_times))
            
            p95_response_time = sorted_times[min(p95_index, len(sorted_times) - 1)]
            p99_response_time = sorted_times[min(p99_index, len(sorted_times) - 1)]
            
            avg_response_time = statistics.mean(successful_response_times)
            min_response_time = min(successful_response_times)
            max_response_time = max(successful_response_times)
            median_response_time = statistics.median(successful_response_times)
        else:
            avg_response_time = 0
            min_response_time = 0
            max_response_time = 0
            median_response_time = 0
            p95_response_time = 0
            p99_response_time = 0
        
        # Calculate rates
        requests_per_second = total_requests / test_duration if test_duration > 0 else 0
        error_rate = failed_requests / total_requests if total_requests > 0 else 0
        throughput = successful_requests / test_duration if test_duration > 0 else 0
        
        return PerformanceMetrics(
            total_requests=total_requests,
            successful_requests=successful_requests,
            failed_requests=failed_requests,
            avg_response_time=avg_response_time,
            min_response_time=min_response_time,
            max_response_time=max_response_time,
            median_response_time=median_response_time,
            p95_response_time=p95_response_time,
            p99_response_time=p99_response_time,
            requests_per_second=requests_per_second,
            error_rate=error_rate,
            throughput=throughput,
            cpu_usage=self.cpu_usage_history.copy(),
            memory_usage=self.memory_usage_history.copy(),
            test_duration=test_duration
        )
    
    def run_load_test(self, config: LoadTestConfig, scenario_name: str = "simple_query") -> Dict[str, Any]:
        """Run a comprehensive load test"""
        print(f"\n🔥 Starting Load Test: {scenario_name}")
        print("=" * 60)
        print(f"Concurrent Users: {config.concurrent_users}")
        print(f"Requests per User: {config.requests_per_user}")
        print(f"Total Requests: {config.concurrent_users * config.requests_per_user}")
        print(f"Ramp-up Time: {config.ramp_up_time}s")
        print(f"Think Time: {config.think_time}s")
        print("=" * 60)
        
        # Start system monitoring
        self.start_system_monitoring()
        
        start_time = time.time()
        all_results = []
        
        try:
            # Use ThreadPoolExecutor for concurrent users
            with ThreadPoolExecutor(max_workers=config.concurrent_users) as executor:
                # Submit all user simulations
                future_to_user = {
                    executor.submit(self.run_user_simulation, user_id, config, scenario_name): user_id
                    for user_id in range(config.concurrent_users)
                }
                
                # Collect results as they complete
                for future in as_completed(future_to_user):
                    user_id = future_to_user[future]
                    try:
                        user_results = future.result(timeout=config.test_duration)
                        all_results.extend(user_results)
                    except Exception as e:
                        print(f"❌ User {user_id} failed: {e}")
        
        except Exception as e:
            print(f"❌ Load test execution error: {e}")
        
        finally:
            test_duration = time.time() - start_time
            self.stop_system_monitoring()
        
        # Calculate metrics
        metrics = self.calculate_performance_metrics(all_results, test_duration)
        
        # Prepare comprehensive results
        results = {
            "test_config": {
                "concurrent_users": config.concurrent_users,
                "requests_per_user": config.requests_per_user,
                "total_expected_requests": config.concurrent_users * config.requests_per_user,
                "ramp_up_time": config.ramp_up_time,
                "think_time": config.think_time,
                "scenario": scenario_name
            },
            "performance_metrics": {
                "total_requests": metrics.total_requests,
                "successful_requests": metrics.successful_requests,
                "failed_requests": metrics.failed_requests,
                "success_rate": (metrics.successful_requests / metrics.total_requests) if metrics.total_requests > 0 else 0,
                "error_rate": metrics.error_rate,
                "avg_response_time": metrics.avg_response_time,
                "min_response_time": metrics.min_response_time,
                "max_response_time": metrics.max_response_time,
                "median_response_time": metrics.median_response_time,
                "p95_response_time": metrics.p95_response_time,
                "p99_response_time": metrics.p99_response_time,
                "requests_per_second": metrics.requests_per_second,
                "throughput": metrics.throughput,
                "test_duration": metrics.test_duration
            },
            "system_metrics": {
                "avg_cpu_usage": statistics.mean(metrics.cpu_usage) if metrics.cpu_usage else 0,
                "max_cpu_usage": max(metrics.cpu_usage) if metrics.cpu_usage else 0,
                "avg_memory_usage": statistics.mean(metrics.memory_usage) if metrics.memory_usage else 0,
                "max_memory_usage": max(metrics.memory_usage) if metrics.memory_usage else 0,
                "cpu_usage_history": metrics.cpu_usage,
                "memory_usage_history": metrics.memory_usage
            },
            "detailed_results": all_results,
            "test_timestamp": datetime.now().isoformat()
        }
        
        # Print summary
        self.print_load_test_summary(results)
        
        return results
    
    def print_load_test_summary(self, results: Dict[str, Any]):
        """Print comprehensive load test summary"""
        config = results["test_config"]
        perf = results["performance_metrics"]
        system = results["system_metrics"]
        
        print("\n" + "=" * 60)
        print("📊 LOAD TEST RESULTS SUMMARY")
        print("=" * 60)
        
        print(f"\n🎯 Test Configuration:")
        print(f"   Scenario: {config['scenario']}")
        print(f"   Concurrent Users: {config['concurrent_users']}")
        print(f"   Requests per User: {config['requests_per_user']}")
        print(f"   Total Expected: {config['total_expected_requests']}")
        
        print(f"\n📈 Performance Metrics:")
        print(f"   Total Requests: {perf['total_requests']}")
        print(f"   Successful: {perf['successful_requests']} ({perf['success_rate']:.1%})")
        print(f"   Failed: {perf['failed_requests']} ({perf['error_rate']:.1%})")
        print(f"   Requests/Second: {perf['requests_per_second']:.2f}")
        print(f"   Throughput: {perf['throughput']:.2f} successful req/s")
        
        print(f"\n⏱️ Response Times:")
        print(f"   Average: {perf['avg_response_time']:.3f}s")
        print(f"   Median: {perf['median_response_time']:.3f}s")
        print(f"   95th Percentile: {perf['p95_response_time']:.3f}s")
        print(f"   99th Percentile: {perf['p99_response_time']:.3f}s")
        print(f"   Min: {perf['min_response_time']:.3f}s")
        print(f"   Max: {perf['max_response_time']:.3f}s")
        
        print(f"\n💻 System Resources:")
        print(f"   Average CPU: {system['avg_cpu_usage']:.1f}%")
        print(f"   Peak CPU: {system['max_cpu_usage']:.1f}%")
        print(f"   Average Memory: {system['avg_memory_usage']:.1f}%")
        print(f"   Peak Memory: {system['max_memory_usage']:.1f}%")
        
        print(f"\n⏰ Test Duration: {perf['test_duration']:.2f}s")
        
        # Performance assessment
        print(f"\n🎯 Performance Assessment:")
        if perf['success_rate'] >= 0.95:
            print("   ✅ Excellent success rate (≥95%)")
        elif perf['success_rate'] >= 0.90:
            print("   ⚠️ Good success rate (≥90%)")
        else:
            print("   ❌ Poor success rate (<90%)")
        
        if perf['avg_response_time'] <= 5.0:
            print("   ✅ Excellent response time (≤5s)")
        elif perf['avg_response_time'] <= 10.0:
            print("   ⚠️ Acceptable response time (≤10s)")
        else:
            print("   ❌ Poor response time (>10s)")
        
        if perf['p95_response_time'] <= 15.0:
            print("   ✅ Good 95th percentile (≤15s)")
        else:
            print("   ⚠️ High 95th percentile (>15s)")
    
    def run_stress_test(self) -> Dict[str, Any]:
        """Run progressive stress test to find breaking point"""
        print("\n🔥 Starting Progressive Stress Test")
        print("=" * 60)
        
        stress_configs = [
            LoadTestConfig(concurrent_users=1, requests_per_user=5, ramp_up_time=1, test_duration=60, request_timeout=30, think_time=1),
            LoadTestConfig(concurrent_users=3, requests_per_user=5, ramp_up_time=3, test_duration=60, request_timeout=30, think_time=1),
            LoadTestConfig(concurrent_users=5, requests_per_user=3, ramp_up_time=5, test_duration=60, request_timeout=30, think_time=1),
            LoadTestConfig(concurrent_users=10, requests_per_user=2, ramp_up_time=10, test_duration=60, request_timeout=30, think_time=2),
            LoadTestConfig(concurrent_users=15, requests_per_user=2, ramp_up_time=15, test_duration=60, request_timeout=30, think_time=2)
        ]
        
        stress_results = []
        
        for i, config in enumerate(stress_configs):
            print(f"\n📊 Stress Level {i+1}: {config.concurrent_users} users")
            
            result = self.run_load_test(config, "simple_query")
            stress_results.append(result)
            
            # Check if system is breaking
            success_rate = result["performance_metrics"]["success_rate"]
            avg_response_time = result["performance_metrics"]["avg_response_time"]
            
            if success_rate < 0.80 or avg_response_time > 30.0:
                print(f"\n⚠️ System stress detected at {config.concurrent_users} users")
                print(f"   Success Rate: {success_rate:.1%}")
                print(f"   Avg Response Time: {avg_response_time:.2f}s")
                break
            
            # Brief pause between stress levels
            time.sleep(5)
        
        return {
            "stress_levels_tested": len(stress_results),
            "max_stable_users": stress_configs[len(stress_results)-1].concurrent_users if stress_results else 0,
            "detailed_results": stress_results,
            "test_timestamp": datetime.now().isoformat()
        }

# Pytest test class
class TestLoadPerformance:
    """Pytest test class for load and performance testing"""
    
    def setup_method(self):
        self.framework = LoadTestFramework()
    
    def test_light_load_performance(self):
        """Test performance under light load"""
        config = LoadTestConfig(
            concurrent_users=2,
            requests_per_user=3,
            ramp_up_time=2,
            test_duration=30,
            request_timeout=30,
            think_time=1
        )
        
        results = self.framework.run_load_test(config, "simple_query")
        
        # Assertions for light load
        perf = results["performance_metrics"]
        assert perf["success_rate"] >= 0.90, f"Success rate {perf['success_rate']:.1%} below 90%"
        assert perf["avg_response_time"] <= 15.0, f"Average response time {perf['avg_response_time']:.2f}s too high"
    
    def test_moderate_load_performance(self):
        """Test performance under moderate load"""
        config = LoadTestConfig(
            concurrent_users=5,
            requests_per_user=2,
            ramp_up_time=5,
            test_duration=45,
            request_timeout=30,
            think_time=2
        )
        
        results = self.framework.run_load_test(config, "complex_query")
        
        # Assertions for moderate load
        perf = results["performance_metrics"]
        assert perf["success_rate"] >= 0.85, f"Success rate {perf['success_rate']:.1%} below 85%"
        assert perf["avg_response_time"] <= 25.0, f"Average response time {perf['avg_response_time']:.2f}s too high"
    
    def test_concurrent_user_scalability(self):
        """Test system scalability with concurrent users"""
        config = LoadTestConfig(
            concurrent_users=8,
            requests_per_user=2,
            ramp_up_time=8,
            test_duration=60,
            request_timeout=30,
            think_time=1
        )
        
        results = self.framework.run_load_test(config, "numerical_query")
        
        # Assertions for scalability
        perf = results["performance_metrics"]
        system = results["system_metrics"]
        
        assert perf["success_rate"] >= 0.80, f"Success rate {perf['success_rate']:.1%} below 80%"
        assert perf["p95_response_time"] <= 30.0, f"95th percentile {perf['p95_response_time']:.2f}s too high"
        assert system["max_cpu_usage"] <= 90.0, f"CPU usage {system['max_cpu_usage']:.1f}% too high"
    
    def test_response_time_consistency(self):
        """Test response time consistency under load"""
        config = LoadTestConfig(
            concurrent_users=3,
            requests_per_user=5,
            ramp_up_time=3,
            test_duration=45,
            request_timeout=30,
            think_time=1
        )
        
        results = self.framework.run_load_test(config, "multi_part_query")
        
        # Check response time consistency
        perf = results["performance_metrics"]
        response_time_variance = perf["max_response_time"] - perf["min_response_time"]
        
        assert response_time_variance <= 20.0, f"Response time variance {response_time_variance:.2f}s too high"
        assert perf["p99_response_time"] <= perf["avg_response_time"] * 3, "99th percentile too far from average"
    
    def test_error_handling_under_load(self):
        """Test error handling capabilities under load"""
        config = LoadTestConfig(
            concurrent_users=6,
            requests_per_user=3,
            ramp_up_time=6,
            test_duration=50,
            request_timeout=20,  # Shorter timeout to test error handling
            think_time=1
        )
        
        results = self.framework.run_load_test(config, "complex_query")
        
        # Check error handling
        perf = results["performance_metrics"]
        
        # Even with shorter timeout, should handle errors gracefully
        assert perf["error_rate"] <= 0.20, f"Error rate {perf['error_rate']:.1%} too high"
        assert perf["total_requests"] > 0, "No requests completed"

def run_comprehensive_load_tests():
    """Run comprehensive load testing suite"""
    framework = LoadTestFramework()
    
    print("🚀 Starting Comprehensive Load Testing Suite")
    print("=" * 80)
    
    all_results = {
        "test_suite_start": datetime.now().isoformat(),
        "individual_tests": {},
        "stress_test": {},
        "summary": {}
    }
    
    # Test configurations
    test_configs = {
        "baseline": LoadTestConfig(1, 3, 1, 30, 30, 1),
        "light_load": LoadTestConfig(3, 3, 3, 45, 30, 1),
        "moderate_load": LoadTestConfig(5, 2, 5, 60, 30, 2),
        "heavy_load": LoadTestConfig(8, 2, 8, 60, 30, 2)
    }
    
    # Run individual load tests
    for test_name, config in test_configs.items():
        print(f"\n🔄 Running {test_name} test...")
        try:
            result = framework.run_load_test(config, "simple_query")
            all_results["individual_tests"][test_name] = result
        except Exception as e:
            print(f"❌ {test_name} test failed: {e}")
            all_results["individual_tests"][test_name] = {"error": str(e)}
    
    # Run stress test
    print(f"\n🔥 Running stress test...")
    try:
        stress_result = framework.run_stress_test()
        all_results["stress_test"] = stress_result
    except Exception as e:
        print(f"❌ Stress test failed: {e}")
        all_results["stress_test"] = {"error": str(e)}
    
    # Generate summary
    all_results["test_suite_end"] = datetime.now().isoformat()
    
    # Save results
    results_file = Path("test_results_load_performance.json")
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n📄 Comprehensive results saved to: {results_file}")
    
    # Create summary report
    summary_file = Path("load_performance_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("LOAD TESTING SUMMARY REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        for test_name, result in all_results["individual_tests"].items():
            if "error" not in result:
                perf = result["performance_metrics"]
                f.write(f"{test_name.upper()} TEST:\n")
                f.write(f"  Success Rate: {perf['success_rate']:.1%}\n")
                f.write(f"  Avg Response Time: {perf['avg_response_time']:.2f}s\n")
                f.write(f"  Throughput: {perf['throughput']:.2f} req/s\n")
                f.write(f"  95th Percentile: {perf['p95_response_time']:.2f}s\n\n")
        
        if "error" not in all_results["stress_test"]:
            stress = all_results["stress_test"]
            f.write(f"STRESS TEST:\n")
            f.write(f"  Max Stable Users: {stress['max_stable_users']}\n")
            f.write(f"  Stress Levels Tested: {stress['stress_levels_tested']}\n\n")
    
    print(f"📄 Summary report saved to: {summary_file}")
    
    return all_results

if __name__ == "__main__":
    run_comprehensive_load_tests()