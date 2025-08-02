# RAG System Testing Infrastructure

Comprehensive testing framework for the Bajaj Hackathon RAG (Retrieval-Augmented Generation) system, designed to ensure 90% accuracy and robust performance.

## 🎯 Overview

This testing infrastructure provides:
- **End-to-End RAG Testing** - Complete workflow validation
- **Component Integration Tests** - Inter-component communication validation
- **API Testing Suite** - Comprehensive endpoint testing
- **Accuracy Benchmarks** - 90% accuracy target validation
- **Load Testing Framework** - Performance under concurrent load
- **Test Reporting Dashboard** - Visual results aggregation

## 📁 Project Structure

```
bajajhackathon/
├── tests/                              # Main testing directory
│   ├── test_end_to_end_rag.py         # End-to-end RAG workflow tests
│   ├── test_component_integration.py   # Component integration tests
│   ├── test_api_comprehensive.py      # Comprehensive API tests
│   ├── test_accuracy_benchmarks.py    # 90% accuracy validation
│   ├── test_load_performance.py       # Load and performance tests
│   ├── test_reporting_dashboard.py    # Test result aggregation
│   └── test_enhanced_hybrid_rag_integration.py  # Existing integration tests
├── run_comprehensive_tests.py         # Master test runner
├── test_api.py                        # Basic API tests
├── test_results/                      # Test execution results
├── test_reports/                      # Generated reports and dashboards
└── TESTING_INFRASTRUCTURE.md         # This documentation
```

## 🚀 Quick Start

### Prerequisites

```bash
# Install required dependencies
pip install fastapi pytest requests psutil

# Ensure the RAG system is running
cd /path/to/bajajhackathon
python -m src.api.main  # Start the API server
```

### Running Tests

```bash
# Run all critical tests (recommended)
python run_comprehensive_tests.py

# Run all tests including optional ones
python run_comprehensive_tests.py --all

# Run specific test suites
python run_comprehensive_tests.py --suites e2e accuracy api

# Quick test run (shorter timeouts)
python run_comprehensive_tests.py --quick

# List available test suites
python run_comprehensive_tests.py --list
```

### Individual Test Execution

```bash
# Run individual test suites
python tests/test_end_to_end_rag.py
python tests/test_accuracy_benchmarks.py
python tests/test_load_performance.py

# Run with pytest
pytest tests/test_component_integration.py -v
pytest tests/test_api_comprehensive.py -v
```

## 📊 Test Suites

### 1. End-to-End RAG Tests (`test_end_to_end_rag.py`)

**Purpose**: Validates the complete RAG workflow from document ingestion to answer generation.

**Key Features**:
- Real document processing with insurance policy PDFs
- Semantic similarity scoring
- Factual accuracy validation
- Response time measurement
- 90% accuracy target validation

**Test Cases**:
- Single document workflow
- Multiple question processing
- Accuracy benchmark validation
- Performance threshold testing

```bash
# Run standalone
python tests/test_end_to_end_rag.py

# Expected output: JSON results file with accuracy metrics
```

### 2. Component Integration Tests (`test_component_integration.py`)

**Purpose**: Validates inter-component communication and data flow.

**Key Features**:
- DocumentProcessor ↔ RAG service integration
- Vector database ↔ embedding service communication
- LLM service ↔ RAG pipeline integration
- Metadata extraction and utilization
- Error handling across component boundaries

**Test Cases**:
- Data flow validation
- Component communication testing
- Error propagation handling
- Integration robustness

```bash
# Run standalone
python tests/test_component_integration.py

# Expected output: Integration test results with success rates
```

### 3. Comprehensive API Tests (`test_api_comprehensive.py`)

**Purpose**: Thorough testing of all API endpoints with various scenarios.

**Key Features**:
- All endpoint validation
- Real document processing
- Performance measurement
- Concurrent request testing
- Error handling validation

**Test Cases**:
- Basic endpoint functionality
- HackRX endpoint validation
- Real document processing
- Metadata filtering
- Performance benchmarking
- Concurrent user simulation

```bash
# Run standalone
python tests/test_api_comprehensive.py

# Expected output: API test results with performance metrics
```

### 4. Accuracy Benchmark Tests (`test_accuracy_benchmarks.py`)

**Purpose**: Validates the critical 90% accuracy requirement.

**Key Features**:
- 10 comprehensive benchmark questions
- Multi-dimensional scoring (semantic, factual, keyword)
- Answer type classification (factual, numerical, descriptive)
- Difficulty level assessment
- Confidence scoring

**Scoring Metrics**:
- **Semantic Similarity**: Text similarity between expected and actual answers
- **Keyword Match**: Presence of expected keywords
- **Factual Accuracy**: Correctness of factual information
- **Completeness**: Answer thoroughness
- **Relevance**: Answer relevance to question

**Benchmark Questions**:
1. Grace period for premium payment
2. Waiting period for pre-existing diseases
3. Coverage limits
4. Annual premium amount
5. Claim settlement timeline
6. Types of medical expenses covered
7. Policy tenure
8. Required claim documents
9. Policy exclusions
10. Maximum enrollment age

```bash
# Run standalone
python tests/test_accuracy_benchmarks.py

# Expected output: Detailed accuracy report with 90% target validation
```

### 5. Load Performance Tests (`test_load_performance.py`)

**Purpose**: Tests system performance under various load conditions.

**Key Features**:
- Concurrent user simulation
- Progressive stress testing
- System resource monitoring
- Response time analysis
- Throughput measurement

**Test Scenarios**:
- Light load (2-3 concurrent users)
- Moderate load (5-8 concurrent users)
- Heavy load (10+ concurrent users)
- Stress testing (progressive load increase)

**Metrics Collected**:
- Requests per second
- Average/median/95th/99th percentile response times
- Success/error rates
- CPU and memory usage
- System throughput

```bash
# Run standalone
python tests/test_load_performance.py

# Expected output: Performance metrics and system resource usage
```

### 6. Test Reporting Dashboard (`test_reporting_dashboard.py`)

**Purpose**: Aggregates results from all test suites into comprehensive reports.

**Key Features**:
- HTML dashboard generation
- JSON result aggregation
- Performance trend analysis
- Recommendation generation
- Visual result presentation

**Generated Reports**:
- Interactive HTML dashboard
- Detailed JSON results
- Text summary reports
- Performance recommendations

```bash
# Run standalone
python tests/test_reporting_dashboard.py

# Expected output: HTML dashboard and comprehensive reports
```

## 📈 Performance Targets

### Accuracy Requirements
- **Overall Accuracy**: ≥ 90%
- **Factual Questions**: ≥ 95%
- **Numerical Questions**: ≥ 90%
- **Descriptive Questions**: ≥ 85%

### Performance Requirements
- **Average Response Time**: ≤ 10 seconds
- **95th Percentile**: ≤ 15 seconds
- **Success Rate**: ≥ 95%
- **Concurrent Users**: Support 10+ users
- **Throughput**: ≥ 1 request/second

### System Requirements
- **CPU Usage**: ≤ 80% under normal load
- **Memory Usage**: ≤ 85% under normal load
- **Error Rate**: ≤ 5%
- **Availability**: ≥ 99%

## 🔧 Configuration

### Test Configuration

Edit test parameters in individual test files:

```python
# test_accuracy_benchmarks.py
class AccuracyBenchmarkTester:
    def __init__(self):
        self.test_document = "your_test_document_url"
        self.benchmark_questions = [...]  # Add/modify questions

# test_load_performance.py
class LoadTestFramework:
    def __init__(self):
        self.test_scenarios = {...}  # Modify test scenarios
```

### Environment Variables

```bash
# Optional: Set custom test document
export TEST_DOCUMENT_URL="https://your-test-document.pdf"

# Optional: Set API base URL
export API_BASE_URL="http://localhost:8000"

# Optional: Set test timeout
export TEST_TIMEOUT="300"
```

## 📊 Understanding Results

### Success Criteria

**PASS Conditions**:
- Overall accuracy ≥ 90%
- No critical test failures
- Response times within limits
- Success rate ≥ 95%

**FAIL Conditions**:
- Accuracy < 90%
- Critical component failures
- Performance degradation
- High error rates

### Result Files

```
test_results/
├── comprehensive_test_results_YYYYMMDD_HHMMSS.json
├── test_summary_YYYYMMDD_HHMMSS.txt
├── test_results_end_to_end_rag.json
├── test_results_accuracy_benchmarks.json
├── test_results_load_performance.json
└── ...

test_reports/
├── test_dashboard_YYYYMMDD_HHMMSS.html
├── test_dashboard_report_YYYYMMDD_HHMMSS.json
├── accuracy_benchmark_summary.txt
├── load_performance_summary.txt
└── ...
```

### Reading HTML Dashboard

1. Open `test_reports/test_dashboard_YYYYMMDD_HHMMSS.html` in a browser
2. Review overall metrics at the top
3. Examine individual test suite results
4. Check performance trends and recommendations
5. Identify areas needing improvement

## 🐛 Troubleshooting

### Common Issues

**1. Import Errors**
```bash
# Solution: Ensure src is in Python path
export PYTHONPATH="${PYTHONPATH}:/path/to/bajajhackathon/src"
```

**2. API Connection Errors**
```bash
# Solution: Ensure API server is running
python -m src.api.main
# Check http://localhost:8000/health
```

**3. Test Timeouts**
```bash
# Solution: Increase timeout or use --quick mode
python run_comprehensive_tests.py --quick
```

**4. Missing Dependencies**
```bash
# Solution: Install required packages
pip install fastapi pytest requests psutil
```

**5. Permission Errors**
```bash
# Solution: Ensure write permissions for results directories
chmod 755 test_results test_reports
```

### Debug Mode

```bash
# Run with verbose output
python run_comprehensive_tests.py --suites e2e -v

# Run individual tests with pytest for detailed output
pytest tests/test_accuracy_benchmarks.py -v -s

# Check API health before running tests
curl http://localhost:8000/health
```

### Performance Issues

**Slow Tests**:
- Use `--quick` mode for faster execution
- Run specific suites instead of all tests
- Check system resources during execution

**High Memory Usage**:
- Monitor system resources with `htop` or `top`
- Reduce concurrent users in load tests
- Clear test result files periodically

## 🔄 Continuous Integration

### GitHub Actions Example

```yaml
name: RAG System Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.8
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Start API server
      run: |
        python -m src.api.main &
        sleep 10
    - name: Run comprehensive tests
      run: |
        python run_comprehensive_tests.py --quick
    - name: Upload test results
      uses: actions/upload-artifact@v2
      with:
        name: test-results
        path: test_results/
```

### Jenkins Pipeline Example

```groovy
pipeline {
    agent any
    stages {
        stage('Setup') {
            steps {
                sh 'pip install -r requirements.txt'
            }
        }
        stage('Start API') {
            steps {
                sh 'python -m src.api.main &'
                sh 'sleep 10'
            }
        }
        stage('Run Tests') {
            steps {
                sh 'python run_comprehensive_tests.py'
            }
        }
        stage('Publish Results') {
            steps {
                publishHTML([
                    allowMissing: false,
                    alwaysLinkToLastBuild: true,
                    keepAll: true,
                    reportDir: 'test_reports',
                    reportFiles: '*.html',
                    reportName: 'Test Dashboard'
                ])
            }
        }
    }
}
```

## 📚 Best Practices

### Test Development

1. **Modular Design**: Keep tests focused and independent
2. **Clear Assertions**: Use descriptive assertion messages
3. **Proper Cleanup**: Clean up resources after tests
4. **Realistic Data**: Use representative test data
5. **Error Handling**: Test both success and failure scenarios

### Test Execution

1. **Regular Runs**: Execute tests frequently during development
2. **Full Suite**: Run complete test suite before releases
3. **Performance Monitoring**: Track performance trends over time
4. **Result Analysis**: Review and act on test results
5. **Documentation**: Keep test documentation updated

### Maintenance

1. **Update Tests**: Modify tests when requirements change
2. **Review Metrics**: Regularly review performance targets
3. **Clean Results**: Periodically clean old result files
4. **Monitor Resources**: Watch system resource usage
5. **Improve Coverage**: Add tests for new features

## 🤝 Contributing

### Adding New Tests

1. Create test file in `tests/` directory
2. Follow existing naming convention: `test_*.py`
3. Include both pytest and standalone execution
4. Add comprehensive documentation
5. Update this README with new test information

### Modifying Existing Tests

1. Maintain backward compatibility
2. Update documentation
3. Test changes thoroughly
4. Consider impact on CI/CD pipelines

### Reporting Issues

1. Include test execution logs
2. Provide system information
3. Describe expected vs actual behavior
4. Include steps to reproduce

## 📞 Support

For questions or issues with the testing infrastructure:

1. Check this documentation first
2. Review troubleshooting section
3. Examine test result files for details
4. Check system logs for errors
5. Contact the development team

## 📄 License

This testing infrastructure is part of the Bajaj Hackathon RAG system project.

---

**Last Updated**: December 2024  
**Version**: 1.0.0  
**Maintainer**: RAG System Development Team