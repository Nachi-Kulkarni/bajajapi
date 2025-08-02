#!/usr/bin/env python3
"""
Test Reporting Dashboard
Aggregates and visualizes results from all test suites with comprehensive reporting.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import statistics
import subprocess

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@dataclass
class SuiteResult:
    """Test suite result summary"""
    name: str
    total_tests: int
    passed_tests: int
    failed_tests: int
    success_rate: float
    execution_time: float
    timestamp: str
    details: Dict[str, Any]

@dataclass
class DashboardMetrics:
    """Overall dashboard metrics"""
    total_test_suites: int
    total_tests: int
    overall_success_rate: float
    total_execution_time: float
    critical_failures: int
    performance_score: float
    accuracy_score: float
    reliability_score: float

class ReportingDashboard:
    """Comprehensive test reporting and dashboard system"""
    
    def __init__(self):
        self.test_results_dir = Path("test_results")
        self.test_results_dir.mkdir(exist_ok=True)
        
        self.reports_dir = Path("test_reports")
        self.reports_dir.mkdir(exist_ok=True)
        
        # Test suite configurations
        self.test_suites = {
            "end_to_end_rag": {
                "name": "End-to-End RAG Tests",
                "script": "test_end_to_end_rag.py",
                "critical": True,
                "timeout": 300
            },
            "component_integration": {
                "name": "Component Integration Tests",
                "script": "test_component_integration.py",
                "critical": True,
                "timeout": 180
            },
            "api_comprehensive": {
                "name": "Comprehensive API Tests",
                "script": "test_api_comprehensive.py",
                "critical": True,
                "timeout": 240
            },
            "accuracy_benchmarks": {
                "name": "Accuracy Benchmark Tests",
                "script": "test_accuracy_benchmarks_optimized.py",
                "critical": True,
                "timeout": 600
            },
            "load_performance": {
                "name": "Load Performance Tests",
                "script": "test_load_performance.py",
                "critical": False,
                "timeout": 900
            },
            "enhanced_hybrid_rag": {
                "name": "Enhanced Hybrid RAG Integration",
                "script": "test_enhanced_hybrid_rag_integration.py",
                "critical": True,
                "timeout": 180
            }
        }
    
    def run_single_test_suite(self, suite_key: str) -> SuiteResult:
        """Run a single test suite and capture results"""
        suite_config = self.test_suites[suite_key]
        suite_name = suite_config["name"]
        script_path = Path(__file__).parent / suite_config["script"]
        
        print(f"\n🧪 Running {suite_name}...")
        print(f"   Script: {suite_config['script']}")
        print(f"   Critical: {'Yes' if suite_config['critical'] else 'No'}")
        
        start_time = time.time()
        
        try:
            # Check if script exists
            if not script_path.exists():
                print(f"   ❌ Script not found: {script_path}")
                return SuiteResult(
                    name=suite_name,
                    total_tests=0,
                    passed_tests=0,
                    failed_tests=1,
                    success_rate=0.0,
                    execution_time=0.0,
                    timestamp=datetime.now().isoformat(),
                    details={"error": "Script not found"}
                )
            
            # Run the test script
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=suite_config["timeout"],
                cwd=script_path.parent
            )
            
            execution_time = time.time() - start_time
            
            # Parse results based on return code and output
            if result.returncode == 0:
                print(f"   ✅ Completed successfully in {execution_time:.2f}s")
                
                # Try to load JSON results if available
                json_results = self.load_test_results(suite_key)
                
                if json_results:
                    return self.parse_json_results(suite_name, json_results, execution_time)
                else:
                    # Default success result
                    return SuiteResult(
                        name=suite_name,
                        total_tests=1,
                        passed_tests=1,
                        failed_tests=0,
                        success_rate=1.0,
                        execution_time=execution_time,
                        timestamp=datetime.now().isoformat(),
                        details={"stdout": result.stdout[:500], "stderr": result.stderr[:500]}
                    )
            else:
                print(f"   ❌ Failed with return code {result.returncode}")
                print(f"   Error: {result.stderr[:200]}")
                
                return SuiteResult(
                    name=suite_name,
                    total_tests=1,
                    passed_tests=0,
                    failed_tests=1,
                    success_rate=0.0,
                    execution_time=execution_time,
                    timestamp=datetime.now().isoformat(),
                    details={
                        "error": result.stderr[:500],
                        "stdout": result.stdout[:500],
                        "return_code": result.returncode
                    }
                )
        
        except subprocess.TimeoutExpired:
            execution_time = time.time() - start_time
            print(f"   ⏰ Timeout after {execution_time:.2f}s")
            
            return SuiteResult(
                name=suite_name,
                total_tests=1,
                passed_tests=0,
                failed_tests=1,
                success_rate=0.0,
                execution_time=execution_time,
                timestamp=datetime.now().isoformat(),
                details={"error": f"Timeout after {suite_config['timeout']}s"}
            )
        
        except Exception as e:
            execution_time = time.time() - start_time
            print(f"   ❌ Exception: {e}")
            
            return SuiteResult(
                name=suite_name,
                total_tests=1,
                passed_tests=0,
                failed_tests=1,
                success_rate=0.0,
                execution_time=execution_time,
                timestamp=datetime.now().isoformat(),
                details={"error": str(e)}
            )
    
    def load_test_results(self, suite_key: str) -> Optional[Dict[str, Any]]:
        """Load JSON test results if available"""
        possible_files = [
            f"test_results_{suite_key}.json",
            f"{suite_key}_results.json",
            f"test_results_{suite_key.replace('_', '-')}.json"
        ]
        
        for filename in possible_files:
            file_path = Path(filename)
            if file_path.exists():
                try:
                    with open(file_path, 'r') as f:
                        return json.load(f)
                except Exception as e:
                    print(f"   ⚠️ Error loading {filename}: {e}")
        
        return None
    
    def parse_json_results(self, suite_name: str, json_data: Dict[str, Any], execution_time: float) -> SuiteResult:
        """Parse JSON results into SuiteResult"""
        try:
            # Different parsing strategies based on data structure
            if "total_questions" in json_data:  # Accuracy benchmark format
                total = json_data.get("total_questions", 0)
                passed = json_data.get("successful_answers", 0)
                failed = json_data.get("failed_answers", 0)
                success_rate = json_data.get("overall_accuracy", 0.0)
            
            elif "performance_metrics" in json_data:  # Load test format
                metrics = json_data["performance_metrics"]
                total = metrics.get("total_requests", 0)
                passed = metrics.get("successful_requests", 0)
                failed = metrics.get("failed_requests", 0)
                success_rate = metrics.get("success_rate", 0.0)
            
            elif "test_results" in json_data:  # General test format
                results = json_data["test_results"]
                total = len(results)
                passed = sum(1 for r in results if r.get("success", False))
                failed = total - passed
                success_rate = passed / total if total > 0 else 0.0
            
            elif "successful_tests" in json_data:  # Integration test format
                total = json_data.get("total_tests", 0)
                passed = json_data.get("successful_tests", 0)
                failed = json_data.get("failed_tests", 0)
                success_rate = json_data.get("overall_success_rate", 0.0)
            
            else:
                # Default parsing
                total = 1
                passed = 1 if json_data.get("success", True) else 0
                failed = 1 - passed
                success_rate = float(passed)
            
            return SuiteResult(
                name=suite_name,
                total_tests=total,
                passed_tests=passed,
                failed_tests=failed,
                success_rate=success_rate,
                execution_time=execution_time,
                timestamp=datetime.now().isoformat(),
                details=json_data
            )
        
        except Exception as e:
            print(f"   ⚠️ Error parsing JSON results: {e}")
            return SuiteResult(
                name=suite_name,
                total_tests=1,
                passed_tests=0,
                failed_tests=1,
                success_rate=0.0,
                execution_time=execution_time,
                timestamp=datetime.now().isoformat(),
                details={"parse_error": str(e), "raw_data": json_data}
            )
    
    def run_all_test_suites(self) -> Dict[str, SuiteResult]:
        """Run all test suites and collect results"""
        print("🚀 Starting Comprehensive Test Suite Execution")
        print("=" * 80)
        print(f"Total Test Suites: {len(self.test_suites)}")
        print(f"Critical Suites: {sum(1 for s in self.test_suites.values() if s['critical'])}")
        print("=" * 80)
        
        all_results = {}
        
        for suite_key in self.test_suites.keys():
            result = self.run_single_test_suite(suite_key)
            all_results[suite_key] = result
            
            # Brief pause between test suites
            time.sleep(2)
        
        return all_results
    
    def calculate_dashboard_metrics(self, results: Dict[str, SuiteResult]) -> DashboardMetrics:
        """Calculate overall dashboard metrics"""
        total_suites = len(results)
        total_tests = sum(r.total_tests for r in results.values())
        total_passed = sum(r.passed_tests for r in results.values())
        total_failed = sum(r.failed_tests for r in results.values())
        
        overall_success_rate = total_passed / total_tests if total_tests > 0 else 0.0
        total_execution_time = sum(r.execution_time for r in results.values())
        
        # Count critical failures
        critical_failures = 0
        for suite_key, result in results.items():
            if self.test_suites[suite_key]["critical"] and result.success_rate < 0.80:
                critical_failures += 1
        
        # Calculate composite scores
        performance_score = self.calculate_performance_score(results)
        accuracy_score = self.calculate_accuracy_score(results)
        reliability_score = self.calculate_reliability_score(results)
        
        return DashboardMetrics(
            total_test_suites=total_suites,
            total_tests=total_tests,
            overall_success_rate=overall_success_rate,
            total_execution_time=total_execution_time,
            critical_failures=critical_failures,
            performance_score=performance_score,
            accuracy_score=accuracy_score,
            reliability_score=reliability_score
        )
    
    def calculate_performance_score(self, results: Dict[str, SuiteResult]) -> float:
        """Calculate performance score based on execution times and success rates"""
        performance_weights = {
            "load_performance": 0.4,
            "api_comprehensive": 0.3,
            "end_to_end_rag": 0.2,
            "component_integration": 0.1
        }
        
        weighted_score = 0.0
        total_weight = 0.0
        
        for suite_key, weight in performance_weights.items():
            if suite_key in results:
                result = results[suite_key]
                # Score based on success rate and reasonable execution time
                time_score = min(1.0, 60.0 / max(result.execution_time, 1.0))  # Prefer under 60s
                suite_score = (result.success_rate * 0.7) + (time_score * 0.3)
                weighted_score += suite_score * weight
                total_weight += weight
        
        return weighted_score / total_weight if total_weight > 0 else 0.0
    
    def calculate_accuracy_score(self, results: Dict[str, SuiteResult]) -> float:
        """Calculate accuracy score from accuracy benchmarks"""
        if "accuracy_benchmarks" in results:
            result = results["accuracy_benchmarks"]
            if "details" in result.details and "overall_accuracy" in result.details:
                return result.details["overall_accuracy"]
            else:
                return result.success_rate
        
        # Fallback to overall success rate
        accuracy_suites = ["end_to_end_rag", "enhanced_hybrid_rag", "component_integration"]
        scores = [results[suite].success_rate for suite in accuracy_suites if suite in results]
        
        return statistics.mean(scores) if scores else 0.0
    
    def calculate_reliability_score(self, results: Dict[str, SuiteResult]) -> float:
        """Calculate reliability score based on consistency and error rates"""
        success_rates = [r.success_rate for r in results.values()]
        
        if not success_rates:
            return 0.0
        
        # Base score on mean success rate
        mean_success = statistics.mean(success_rates)
        
        # Penalize high variance (inconsistency)
        if len(success_rates) > 1:
            variance_penalty = statistics.stdev(success_rates) * 0.5
            reliability = max(0.0, mean_success - variance_penalty)
        else:
            reliability = mean_success
        
        # Penalize critical failures heavily
        critical_penalty = 0.0
        for suite_key, result in results.items():
            if self.test_suites[suite_key]["critical"] and result.success_rate < 0.50:
                critical_penalty += 0.2
        
        return max(0.0, reliability - critical_penalty)
    
    def generate_html_dashboard(self, results: Dict[str, SuiteResult], metrics: DashboardMetrics) -> str:
        """Generate HTML dashboard report"""
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG System Test Dashboard</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f7fa;
            color: #333;
        }}
        .dashboard {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
        }}
        .header h1 {{
            margin: 0;
            font-size: 2.5em;
        }}
        .header p {{
            margin: 10px 0 0 0;
            opacity: 0.9;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .metric-card {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            text-align: center;
        }}
        .metric-value {{
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }}
        .metric-label {{
            color: #666;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .success {{ color: #27ae60; }}
        .warning {{ color: #f39c12; }}
        .danger {{ color: #e74c3c; }}
        .test-suites {{
            background: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            overflow: hidden;
        }}
        .test-suite {{
            padding: 20px;
            border-bottom: 1px solid #eee;
        }}
        .test-suite:last-child {{
            border-bottom: none;
        }}
        .suite-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }}
        .suite-name {{
            font-size: 1.2em;
            font-weight: bold;
        }}
        .suite-badge {{
            padding: 5px 10px;
            border-radius: 20px;
            font-size: 0.8em;
            font-weight: bold;
            text-transform: uppercase;
        }}
        .critical {{
            background-color: #e74c3c;
            color: white;
        }}
        .optional {{
            background-color: #95a5a6;
            color: white;
        }}
        .suite-stats {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: 15px;
        }}
        .stat {{
            text-align: center;
        }}
        .stat-value {{
            font-size: 1.5em;
            font-weight: bold;
        }}
        .stat-label {{
            color: #666;
            font-size: 0.8em;
        }}
        .progress-bar {{
            width: 100%;
            height: 8px;
            background-color: #ecf0f1;
            border-radius: 4px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .progress-fill {{
            height: 100%;
            transition: width 0.3s ease;
        }}
        .timestamp {{
            color: #666;
            font-size: 0.8em;
            margin-top: 10px;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding: 20px;
            color: #666;
        }}
    </style>
</head>
<body>
    <div class="dashboard">
        <div class="header">
            <h1>🤖 RAG System Test Dashboard</h1>
            <p>Comprehensive Testing Results &amp; Performance Metrics</p>
            <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Overall Success Rate</div>
                <div class="metric-value {'success' if metrics.overall_success_rate >= 0.90 else 'warning' if metrics.overall_success_rate >= 0.80 else 'danger'}">
                    {metrics.overall_success_rate:.1%}
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Total Tests</div>
                <div class="metric-value">{metrics.total_tests}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Critical Failures</div>
                <div class="metric-value {'success' if metrics.critical_failures == 0 else 'danger'}">
                    {metrics.critical_failures}
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Execution Time</div>
                <div class="metric-value">{metrics.total_execution_time:.1f}s</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Performance Score</div>
                <div class="metric-value {'success' if metrics.performance_score >= 0.80 else 'warning' if metrics.performance_score >= 0.60 else 'danger'}">
                    {metrics.performance_score:.1%}
                </div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Accuracy Score</div>
                <div class="metric-value {'success' if metrics.accuracy_score >= 0.90 else 'warning' if metrics.accuracy_score >= 0.80 else 'danger'}">
                    {metrics.accuracy_score:.1%}
                </div>
            </div>
        </div>
        
        <div class="test-suites">
"""
        
        # Add test suite details
        for suite_key, result in results.items():
            suite_config = self.test_suites[suite_key]
            success_color = 'success' if result.success_rate >= 0.90 else 'warning' if result.success_rate >= 0.80 else 'danger'
            
            html_content += f"""
            <div class="test-suite">
                <div class="suite-header">
                    <div class="suite-name">{result.name}</div>
                    <div class="suite-badge {'critical' if suite_config['critical'] else 'optional'}">
                        {'Critical' if suite_config['critical'] else 'Optional'}
                    </div>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill {success_color}" style="width: {result.success_rate * 100}%"></div>
                </div>
                <div class="suite-stats">
                    <div class="stat">
                        <div class="stat-value {success_color}">{result.success_rate:.1%}</div>
                        <div class="stat-label">Success Rate</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value">{result.total_tests}</div>
                        <div class="stat-label">Total Tests</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value success">{result.passed_tests}</div>
                        <div class="stat-label">Passed</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value {'danger' if result.failed_tests > 0 else ''}">{result.failed_tests}</div>
                        <div class="stat-label">Failed</div>
                    </div>
                    <div class="stat">
                        <div class="stat-value">{result.execution_time:.1f}s</div>
                        <div class="stat-label">Duration</div>
                    </div>
                </div>
                <div class="timestamp">Executed: {result.timestamp}</div>
            </div>
"""
        
        html_content += f"""
        </div>
        
        <div class="footer">
            <p>🔬 RAG System Testing Framework | Generated automatically</p>
            <p>For detailed logs and raw data, check the test_results directory</p>
        </div>
    </div>
</body>
</html>
"""
        
        return html_content
    
    def generate_comprehensive_report(self, results: Dict[str, SuiteResult], metrics: DashboardMetrics):
        """Generate comprehensive test report"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save detailed JSON results
        json_report = {
            "dashboard_metrics": {
                "total_test_suites": metrics.total_test_suites,
                "total_tests": metrics.total_tests,
                "overall_success_rate": metrics.overall_success_rate,
                "total_execution_time": metrics.total_execution_time,
                "critical_failures": metrics.critical_failures,
                "performance_score": metrics.performance_score,
                "accuracy_score": metrics.accuracy_score,
                "reliability_score": metrics.reliability_score
            },
            "test_suite_results": {
                suite_key: {
                    "name": result.name,
                    "total_tests": result.total_tests,
                    "passed_tests": result.passed_tests,
                    "failed_tests": result.failed_tests,
                    "success_rate": result.success_rate,
                    "execution_time": result.execution_time,
                    "timestamp": result.timestamp,
                    "is_critical": self.test_suites[suite_key]["critical"],
                    "details": result.details
                }
                for suite_key, result in results.items()
            },
            "report_timestamp": datetime.now().isoformat(),
            "report_summary": {
                "status": "PASS" if metrics.overall_success_rate >= 0.90 and metrics.critical_failures == 0 else "FAIL",
                "recommendations": self.generate_recommendations(results, metrics)
            }
        }
        
        json_file = self.reports_dir / f"test_dashboard_report_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(json_report, f, indent=2, default=str)
        
        # Generate HTML dashboard
        html_content = self.generate_html_dashboard(results, metrics)
        html_file = self.reports_dir / f"test_dashboard_{timestamp}.html"
        with open(html_file, 'w') as f:
            f.write(html_content)
        
        # Generate text summary
        text_summary = self.generate_text_summary(results, metrics)
        text_file = self.reports_dir / f"test_summary_{timestamp}.txt"
        with open(text_file, 'w') as f:
            f.write(text_summary)
        
        return {
            "json_report": json_file,
            "html_dashboard": html_file,
            "text_summary": text_file,
            "metrics": metrics
        }
    
    def generate_recommendations(self, results: Dict[str, SuiteResult], metrics: DashboardMetrics) -> List[str]:
        """Generate actionable recommendations based on test results"""
        recommendations = []
        
        # Overall success rate recommendations
        if metrics.overall_success_rate < 0.90:
            recommendations.append(f"Overall success rate ({metrics.overall_success_rate:.1%}) is below 90% target. Focus on improving failing test cases.")
        
        # Critical failure recommendations
        if metrics.critical_failures > 0:
            recommendations.append(f"{metrics.critical_failures} critical test suite(s) failing. These must be addressed immediately.")
        
        # Performance recommendations
        if metrics.performance_score < 0.70:
            recommendations.append("Performance score is low. Consider optimizing response times and system resource usage.")
        
        # Accuracy recommendations
        if metrics.accuracy_score < 0.90:
            recommendations.append("Accuracy score below 90% target. Review RAG pipeline and improve answer quality.")
        
        # Suite-specific recommendations
        for suite_key, result in results.items():
            if result.success_rate < 0.80:
                recommendations.append(f"{result.name}: Success rate ({result.success_rate:.1%}) needs improvement.")
            
            if result.execution_time > 300:  # 5 minutes
                recommendations.append(f"{result.name}: Execution time ({result.execution_time:.1f}s) is too long.")
        
        # Reliability recommendations
        if metrics.reliability_score < 0.80:
            recommendations.append("System reliability is inconsistent. Focus on error handling and stability improvements.")
        
        if not recommendations:
            recommendations.append("All tests are performing well! Continue monitoring and maintain current quality standards.")
        
        return recommendations
    
    def generate_text_summary(self, results: Dict[str, SuiteResult], metrics: DashboardMetrics) -> str:
        """Generate text summary report"""
        summary = f"""
RAG SYSTEM TEST DASHBOARD SUMMARY
{'=' * 50}

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

OVERALL METRICS:
  Total Test Suites: {metrics.total_test_suites}
  Total Tests: {metrics.total_tests}
  Overall Success Rate: {metrics.overall_success_rate:.1%}
  Critical Failures: {metrics.critical_failures}
  Total Execution Time: {metrics.total_execution_time:.1f}s
  Performance Score: {metrics.performance_score:.1%}
  Accuracy Score: {metrics.accuracy_score:.1%}
  Reliability Score: {metrics.reliability_score:.1%}

TEST SUITE RESULTS:
{'-' * 50}
"""
        
        for suite_key, result in results.items():
            suite_config = self.test_suites[suite_key]
            status = "✅ PASS" if result.success_rate >= 0.90 else "⚠️ WARN" if result.success_rate >= 0.80 else "❌ FAIL"
            critical_marker = "[CRITICAL]" if suite_config["critical"] else "[OPTIONAL]"
            
            summary += f"""
{result.name} {critical_marker}
  Status: {status}
  Success Rate: {result.success_rate:.1%} ({result.passed_tests}/{result.total_tests})
  Execution Time: {result.execution_time:.1f}s
  Timestamp: {result.timestamp}
"""
        
        recommendations = self.generate_recommendations(results, metrics)
        summary += f"""

RECOMMENDATIONS:
{'-' * 50}
"""
        
        for i, rec in enumerate(recommendations, 1):
            summary += f"{i}. {rec}\n"
        
        overall_status = "PASS" if metrics.overall_success_rate >= 0.90 and metrics.critical_failures == 0 else "FAIL"
        summary += f"""

OVERALL STATUS: {overall_status}
{'=' * 50}
"""
        
        return summary
    
    def run_dashboard(self) -> Dict[str, Any]:
        """Run complete dashboard generation process"""
        print("🎯 Starting Test Dashboard Generation")
        print("=" * 80)
        
        # Run all test suites
        results = self.run_all_test_suites()
        
        # Calculate metrics
        metrics = self.calculate_dashboard_metrics(results)
        
        # Generate comprehensive report
        report_files = self.generate_comprehensive_report(results, metrics)
        
        # Print summary
        print("\n" + "=" * 80)
        print("📊 TEST DASHBOARD SUMMARY")
        print("=" * 80)
        print(f"Overall Success Rate: {metrics.overall_success_rate:.1%}")
        print(f"Critical Failures: {metrics.critical_failures}")
        print(f"Performance Score: {metrics.performance_score:.1%}")
        print(f"Accuracy Score: {metrics.accuracy_score:.1%}")
        print(f"Reliability Score: {metrics.reliability_score:.1%}")
        
        overall_status = "PASS" if metrics.overall_success_rate >= 0.90 and metrics.critical_failures == 0 else "FAIL"
        print(f"\n🎯 Overall Status: {overall_status}")
        
        print(f"\n📄 Reports Generated:")
        print(f"   HTML Dashboard: {report_files['html_dashboard']}")
        print(f"   JSON Report: {report_files['json_report']}")
        print(f"   Text Summary: {report_files['text_summary']}")
        
        return {
            "results": results,
            "metrics": metrics,
            "report_files": report_files,
            "overall_status": overall_status
        }

def run_test_dashboard():
    """Run the test dashboard in standalone mode"""
    dashboard = ReportingDashboard()
    return dashboard.run_dashboard()

if __name__ == "__main__":
    run_test_dashboard()