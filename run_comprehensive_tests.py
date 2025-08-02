#!/usr/bin/env python3
"""
Comprehensive Test Runner
Master script to orchestrate all testing infrastructure components.
"""

import sys
import os
import argparse
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import subprocess
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

class ComprehensiveTestRunner:
    """Master test runner for the RAG system testing infrastructure"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.tests_dir = self.project_root / "tests"
        self.results_dir = self.project_root / "test_results"
        self.reports_dir = self.project_root / "test_reports"
        
        # Ensure directories exist
        self.results_dir.mkdir(exist_ok=True)
        self.reports_dir.mkdir(exist_ok=True)
        
        # Test suite configurations
        self.test_suites = {
            "unit": {
                "name": "Unit Tests",
                "description": "Individual component unit tests",
                "scripts": [
                    "test_entity_extractor.py",
                    "test_intent_classifier.py",
                    "test_query_expander.py",
                    "test_multilingual_support.py"
                ],
                "required": False,
                "timeout": 120
            },
            "integration": {
                "name": "Integration Tests",
                "description": "Component integration and data flow tests",
                "scripts": [
                    "tests/test_component_integration.py",
                    "tests/test_enhanced_hybrid_rag_integration.py"
                ],
                "required": True,
                "timeout": 300
            },
            "api": {
                "name": "API Tests",
                "description": "Comprehensive API endpoint testing",
                "scripts": [
                    "test_api.py",
                    "tests/test_api_comprehensive.py"
                ],
                "required": True,
                "timeout": 240
            },
            "e2e": {
                "name": "End-to-End Tests",
                "description": "Complete RAG workflow testing",
                "scripts": [
                    "tests/test_end_to_end_rag.py"
                ],
                "required": True,
                "timeout": 600
            },
            "accuracy": {
                "name": "Accuracy Benchmarks",
                "description": "90% accuracy target validation",
                "scripts": [
                    "tests/test_accuracy_benchmarks_optimized.py"
                ],
                "required": True,
                "timeout": 900
            },
            "performance": {
                "name": "Performance & Load Tests",
                "description": "System performance under load",
                "scripts": [
                    "tests/test_load_performance.py"
                ],
                "required": False,
                "timeout": 1200
            },
            "dashboard": {
                "name": "Test Reporting Dashboard",
                "description": "Comprehensive test result aggregation",
                "scripts": [
                    "tests/test_reporting_dashboard.py"
                ],
                "required": False,
                "timeout": 300
            }
        }
    
    def check_dependencies(self) -> bool:
        """Check if all required dependencies are available"""
        print("🔍 Checking Dependencies...")
        
        required_packages = [
            "fastapi", "pytest", "requests", "psutil"
        ]
        
        missing_packages = []
        
        for package in required_packages:
            try:
                __import__(package)
                print(f"   ✅ {package}")
            except ImportError:
                missing_packages.append(package)
                print(f"   ❌ {package} (missing)")
        
        if missing_packages:
            print(f"\n⚠️ Missing packages: {', '.join(missing_packages)}")
            print("Install with: pip install " + " ".join(missing_packages))
            return False
        
        print("✅ All dependencies available")
        return True
    
    def check_test_files(self) -> Dict[str, List[str]]:
        """Check which test files exist"""
        print("\n📁 Checking Test Files...")
        
        available_suites = {}
        missing_files = []
        
        for suite_key, suite_config in self.test_suites.items():
            available_scripts = []
            
            for script in suite_config["scripts"]:
                script_path = self.project_root / script
                if script_path.exists():
                    available_scripts.append(script)
                    print(f"   ✅ {script}")
                else:
                    missing_files.append(script)
                    print(f"   ❌ {script} (missing)")
            
            if available_scripts:
                available_suites[suite_key] = available_scripts
        
        if missing_files:
            print(f"\n⚠️ Missing test files: {len(missing_files)}")
            for file in missing_files:
                print(f"   - {file}")
        
        print(f"\n✅ Available test suites: {len(available_suites)}")
        return available_suites
    
    def run_test_script(self, script_path: str, timeout: int = 300) -> Dict[str, Any]:
        """Run a single test script and capture results"""
        script_name = Path(script_path).name
        full_path = self.project_root / script_path
        
        print(f"\n🧪 Running {script_name}...")
        print(f"   Path: {script_path}")
        print(f"   Timeout: {timeout}s")
        
        start_time = time.time()
        
        try:
            # Run the test script
            result = subprocess.run(
                [sys.executable, str(full_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.project_root
            )
            
            execution_time = time.time() - start_time
            
            success = result.returncode == 0
            
            print(f"   {'✅' if success else '❌'} Completed in {execution_time:.2f}s")
            
            if not success:
                print(f"   Error: {result.stderr[:200]}...")
            
            return {
                "script": script_name,
                "path": script_path,
                "success": success,
                "return_code": result.returncode,
                "execution_time": execution_time,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "timestamp": datetime.now().isoformat()
            }
        
        except subprocess.TimeoutExpired:
            execution_time = time.time() - start_time
            print(f"   ⏰ Timeout after {execution_time:.2f}s")
            
            return {
                "script": script_name,
                "path": script_path,
                "success": False,
                "return_code": -1,
                "execution_time": execution_time,
                "stdout": "",
                "stderr": f"Timeout after {timeout}s",
                "timestamp": datetime.now().isoformat()
            }
        
        except Exception as e:
            execution_time = time.time() - start_time
            print(f"   ❌ Exception: {e}")
            
            return {
                "script": script_name,
                "path": script_path,
                "success": False,
                "return_code": -2,
                "execution_time": execution_time,
                "stdout": "",
                "stderr": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def run_test_suite(self, suite_key: str, available_scripts: List[str]) -> Dict[str, Any]:
        """Run a complete test suite"""
        suite_config = self.test_suites[suite_key]
        
        print(f"\n🎯 Running Test Suite: {suite_config['name']}")
        print(f"   Description: {suite_config['description']}")
        print(f"   Required: {'Yes' if suite_config['required'] else 'No'}")
        print(f"   Scripts: {len(available_scripts)}")
        print("   " + "-" * 50)
        
        suite_start_time = time.time()
        script_results = []
        
        for script in available_scripts:
            result = self.run_test_script(script, suite_config["timeout"])
            script_results.append(result)
        
        suite_execution_time = time.time() - suite_start_time
        
        # Calculate suite metrics
        total_scripts = len(script_results)
        successful_scripts = sum(1 for r in script_results if r["success"])
        failed_scripts = total_scripts - successful_scripts
        success_rate = successful_scripts / total_scripts if total_scripts > 0 else 0.0
        
        suite_result = {
            "suite_name": suite_config["name"],
            "suite_key": suite_key,
            "description": suite_config["description"],
            "required": suite_config["required"],
            "total_scripts": total_scripts,
            "successful_scripts": successful_scripts,
            "failed_scripts": failed_scripts,
            "success_rate": success_rate,
            "execution_time": suite_execution_time,
            "script_results": script_results,
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"\n   📊 Suite Results:")
        print(f"      Success Rate: {success_rate:.1%} ({successful_scripts}/{total_scripts})")
        print(f"      Execution Time: {suite_execution_time:.2f}s")
        print(f"      Status: {'✅ PASS' if success_rate >= 0.80 else '❌ FAIL'}")
        
        return suite_result
    
    def run_all_tests(self, include_optional: bool = True, specific_suites: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run all available test suites"""
        print("🚀 Starting Comprehensive Test Execution")
        print("=" * 80)
        print(f"Include Optional: {include_optional}")
        print(f"Specific Suites: {specific_suites or 'All'}")
        print("=" * 80)
        
        # Check dependencies
        if not self.check_dependencies():
            return {"error": "Missing dependencies"}
        
        # Check available test files
        available_suites = self.check_test_files()
        
        if not available_suites:
            print("❌ No test suites available")
            return {"error": "No test suites available"}
        
        # Filter suites based on parameters
        suites_to_run = {}
        
        for suite_key, scripts in available_suites.items():
            suite_config = self.test_suites[suite_key]
            
            # Skip if specific suites requested and this isn't one
            if specific_suites and suite_key not in specific_suites:
                continue
            
            # Skip optional suites if not including them
            if not include_optional and not suite_config["required"]:
                continue
            
            suites_to_run[suite_key] = scripts
        
        print(f"\n🎯 Test Suites to Execute: {len(suites_to_run)}")
        for suite_key in suites_to_run.keys():
            suite_config = self.test_suites[suite_key]
            print(f"   - {suite_config['name']} ({'Required' if suite_config['required'] else 'Optional'})")
        
        # Execute test suites
        overall_start_time = time.time()
        suite_results = []
        
        for suite_key, scripts in suites_to_run.items():
            try:
                result = self.run_test_suite(suite_key, scripts)
                suite_results.append(result)
            except Exception as e:
                print(f"❌ Suite {suite_key} failed with exception: {e}")
                suite_results.append({
                    "suite_name": self.test_suites[suite_key]["name"],
                    "suite_key": suite_key,
                    "error": str(e),
                    "success_rate": 0.0,
                    "execution_time": 0.0,
                    "timestamp": datetime.now().isoformat()
                })
        
        overall_execution_time = time.time() - overall_start_time
        
        # Calculate overall metrics
        total_suites = len(suite_results)
        successful_suites = sum(1 for r in suite_results if r.get("success_rate", 0) >= 0.80)
        failed_suites = total_suites - successful_suites
        
        total_scripts = sum(r.get("total_scripts", 0) for r in suite_results)
        successful_scripts = sum(r.get("successful_scripts", 0) for r in suite_results)
        failed_scripts = total_scripts - successful_scripts
        
        overall_success_rate = successful_scripts / total_scripts if total_scripts > 0 else 0.0
        
        # Check critical failures
        critical_failures = 0
        for result in suite_results:
            suite_key = result.get("suite_key")
            if suite_key and self.test_suites[suite_key]["required"]:
                if result.get("success_rate", 0) < 0.80:
                    critical_failures += 1
        
        # Compile final results
        final_results = {
            "execution_summary": {
                "start_time": datetime.fromtimestamp(overall_start_time).isoformat(),
                "end_time": datetime.now().isoformat(),
                "total_execution_time": overall_execution_time,
                "include_optional": include_optional,
                "specific_suites": specific_suites
            },
            "overall_metrics": {
                "total_suites": total_suites,
                "successful_suites": successful_suites,
                "failed_suites": failed_suites,
                "total_scripts": total_scripts,
                "successful_scripts": successful_scripts,
                "failed_scripts": failed_scripts,
                "overall_success_rate": overall_success_rate,
                "critical_failures": critical_failures
            },
            "suite_results": suite_results,
            "recommendations": self.generate_recommendations(suite_results, overall_success_rate, critical_failures)
        }
        
        # Save results
        self.save_results(final_results)
        
        # Print summary
        self.print_final_summary(final_results)
        
        return final_results
    
    def generate_recommendations(self, suite_results: List[Dict], overall_success_rate: float, critical_failures: int) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        if overall_success_rate < 0.90:
            recommendations.append(f"Overall success rate ({overall_success_rate:.1%}) below 90% target. Review failing tests.")
        
        if critical_failures > 0:
            recommendations.append(f"{critical_failures} critical test suite(s) failing. Address immediately.")
        
        # Suite-specific recommendations
        for result in suite_results:
            if "error" in result:
                recommendations.append(f"{result['suite_name']}: Failed to execute - {result['error']}")
            elif result.get("success_rate", 0) < 0.80:
                recommendations.append(f"{result['suite_name']}: Low success rate ({result.get('success_rate', 0):.1%})")
        
        # Performance recommendations
        slow_suites = [r for r in suite_results if r.get("execution_time", 0) > 300]
        if slow_suites:
            recommendations.append(f"{len(slow_suites)} test suite(s) taking >5 minutes. Consider optimization.")
        
        if not recommendations:
            recommendations.append("All tests performing well! Continue monitoring quality.")
        
        return recommendations
    
    def save_results(self, results: Dict[str, Any]):
        """Save test results to files"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save JSON results
        json_file = self.results_dir / f"comprehensive_test_results_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save summary text
        summary_file = self.results_dir / f"test_summary_{timestamp}.txt"
        with open(summary_file, 'w') as f:
            f.write(self.generate_text_summary(results))
        
        print(f"\n📄 Results saved:")
        print(f"   JSON: {json_file}")
        print(f"   Summary: {summary_file}")
    
    def generate_text_summary(self, results: Dict[str, Any]) -> str:
        """Generate text summary of results"""
        metrics = results["overall_metrics"]
        
        summary = f"""
COMPREHENSIVE TEST EXECUTION SUMMARY
{'=' * 60}

Execution Time: {results['execution_summary']['total_execution_time']:.2f}s
Timestamp: {results['execution_summary']['end_time']}

OVERALL METRICS:
  Total Suites: {metrics['total_suites']}
  Successful Suites: {metrics['successful_suites']}
  Failed Suites: {metrics['failed_suites']}
  Total Scripts: {metrics['total_scripts']}
  Successful Scripts: {metrics['successful_scripts']}
  Failed Scripts: {metrics['failed_scripts']}
  Overall Success Rate: {metrics['overall_success_rate']:.1%}
  Critical Failures: {metrics['critical_failures']}

SUITE RESULTS:
{'-' * 40}
"""
        
        for result in results["suite_results"]:
            status = "✅ PASS" if result.get("success_rate", 0) >= 0.80 else "❌ FAIL"
            summary += f"""
{result['suite_name']}:
  Status: {status}
  Success Rate: {result.get('success_rate', 0):.1%}
  Execution Time: {result.get('execution_time', 0):.2f}s
  Scripts: {result.get('successful_scripts', 0)}/{result.get('total_scripts', 0)}
"""
        
        summary += f"""

RECOMMENDATIONS:
{'-' * 40}
"""
        
        for i, rec in enumerate(results["recommendations"], 1):
            summary += f"{i}. {rec}\n"
        
        overall_status = "PASS" if metrics['overall_success_rate'] >= 0.90 and metrics['critical_failures'] == 0 else "FAIL"
        summary += f"""
OVERALL STATUS: {overall_status}
{'=' * 60}
"""
        
        return summary
    
    def print_final_summary(self, results: Dict[str, Any]):
        """Print final execution summary"""
        metrics = results["overall_metrics"]
        
        print("\n" + "=" * 80)
        print("📊 COMPREHENSIVE TEST EXECUTION SUMMARY")
        print("=" * 80)
        
        print(f"Total Execution Time: {results['execution_summary']['total_execution_time']:.2f}s")
        print(f"Overall Success Rate: {metrics['overall_success_rate']:.1%}")
        print(f"Critical Failures: {metrics['critical_failures']}")
        print(f"Suites: {metrics['successful_suites']}/{metrics['total_suites']} passed")
        print(f"Scripts: {metrics['successful_scripts']}/{metrics['total_scripts']} passed")
        
        overall_status = "PASS" if metrics['overall_success_rate'] >= 0.90 and metrics['critical_failures'] == 0 else "FAIL"
        print(f"\n🎯 Overall Status: {overall_status}")
        
        if results["recommendations"]:
            print(f"\n📋 Key Recommendations:")
            for rec in results["recommendations"][:3]:  # Show top 3
                print(f"   • {rec}")

def main():
    """Main entry point with command line interface"""
    parser = argparse.ArgumentParser(
        description="Comprehensive RAG System Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_comprehensive_tests.py                    # Run all required tests
  python run_comprehensive_tests.py --all              # Run all tests including optional
  python run_comprehensive_tests.py --suites e2e api  # Run specific test suites
  python run_comprehensive_tests.py --quick            # Run only critical tests quickly
"""
    )
    
    parser.add_argument(
        "--all", 
        action="store_true", 
        help="Include optional test suites"
    )
    
    parser.add_argument(
        "--suites", 
        nargs="+", 
        choices=["unit", "integration", "api", "e2e", "accuracy", "performance", "dashboard"],
        help="Specific test suites to run"
    )
    
    parser.add_argument(
        "--quick", 
        action="store_true", 
        help="Run only critical tests with shorter timeouts"
    )
    
    parser.add_argument(
        "--list", 
        action="store_true", 
        help="List available test suites and exit"
    )
    
    args = parser.parse_args()
    
    runner = ComprehensiveTestRunner()
    
    if args.list:
        print("Available Test Suites:")
        print("=" * 40)
        for key, config in runner.test_suites.items():
            status = "Required" if config["required"] else "Optional"
            print(f"{key:12} - {config['name']} ({status})")
            print(f"{'':14} {config['description']}")
            print()
        return
    
    # Adjust settings for quick mode
    if args.quick:
        for suite_config in runner.test_suites.values():
            suite_config["timeout"] = min(suite_config["timeout"], 120)
    
    # Run tests
    include_optional = args.all and not args.quick
    specific_suites = args.suites
    
    results = runner.run_all_tests(
        include_optional=include_optional,
        specific_suites=specific_suites
    )
    
    # Exit with appropriate code
    if "error" in results:
        sys.exit(1)
    
    metrics = results["overall_metrics"]
    if metrics["overall_success_rate"] >= 0.90 and metrics["critical_failures"] == 0:
        sys.exit(0)  # Success
    else:
        sys.exit(1)  # Failure

if __name__ == "__main__":
    main()