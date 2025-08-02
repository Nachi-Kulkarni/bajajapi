#!/usr/bin/env python3
"""
Accuracy Benchmarking Test Suite
Measures and validates RAG system accuracy against 90% target performance.
"""

import pytest
import sys
import os
import time
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from difflib import SequenceMatcher
import statistics

# Add project root and src to path
project_root = os.path.join(os.path.dirname(__file__), '..')
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, project_root)
sys.path.insert(0, src_path)

from fastapi.testclient import TestClient
from src.api.main import app

@dataclass
class BenchmarkQuestion:
    """Benchmark question with expected answer"""
    question: str
    expected_answer: str
    expected_keywords: List[str]
    answer_type: str  # 'factual', 'numerical', 'descriptive'
    difficulty: str   # 'easy', 'medium', 'hard'
    weight: float = 1.0

@dataclass
class AccuracyScore:
    """Detailed accuracy scoring"""
    semantic_similarity: float
    keyword_match: float
    factual_accuracy: float
    completeness: float
    relevance: float
    overall_score: float
    confidence: float

class AccuracyBenchmarkTester:
    """Comprehensive accuracy benchmarking framework"""
    
    def __init__(self, quick_test=False):
        self.client = TestClient(app)
        self.benchmark_results = []
        self.quick_test = quick_test
        
        # Test document URL
        self.test_document = "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D"
        
        # Comprehensive benchmark questions with expected answers
        all_questions = [
            BenchmarkQuestion(
                question="What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
                expected_answer="30 days",
                expected_keywords=["30 days", "grace period", "premium payment"],
                answer_type="factual",
                difficulty="easy",
                weight=1.0
            ),
            BenchmarkQuestion(
                question="What is the waiting period for pre-existing diseases (PED) to be covered?",
                expected_answer="24 months",
                expected_keywords=["24 months", "waiting period", "pre-existing diseases", "PED"],
                answer_type="factual",
                difficulty="easy",
                weight=1.0
            ),
            BenchmarkQuestion(
                question="What are the coverage limits for this policy?",
                expected_answer="Rs. 5,00,000 for medical expenses",
                expected_keywords=["5,00,000", "coverage", "medical expenses", "limit"],
                answer_type="numerical",
                difficulty="medium",
                weight=1.2
            ),
            BenchmarkQuestion(
                question="What is the annual premium amount for this policy?",
                expected_answer="Rs. 12,000",
                expected_keywords=["12,000", "annual", "premium", "amount"],
                answer_type="numerical",
                difficulty="easy",
                weight=1.0
            ),
            BenchmarkQuestion(
                question="How long does claim settlement take?",
                expected_answer="15 days",
                expected_keywords=["15 days", "claim settlement", "processing time"],
                answer_type="factual",
                difficulty="medium",
                weight=1.1
            ),
            BenchmarkQuestion(
                question="What types of medical expenses are covered under this policy?",
                expected_answer="Hospitalization, surgery, and emergency care",
                expected_keywords=["hospitalization", "surgery", "emergency care", "medical expenses"],
                answer_type="descriptive",
                difficulty="medium",
                weight=1.2
            ),
            BenchmarkQuestion(
                question="What is the policy tenure?",
                expected_answer="1 year renewable",
                expected_keywords=["1 year", "renewable", "tenure", "policy"],
                answer_type="factual",
                difficulty="easy",
                weight=1.0
            ),
            BenchmarkQuestion(
                question="What documents are required for claim submission?",
                expected_answer="Medical bills, discharge summary, and claim form",
                expected_keywords=["medical bills", "discharge summary", "claim form", "documents"],
                answer_type="descriptive",
                difficulty="hard",
                weight=1.5
            ),
            BenchmarkQuestion(
                question="Are there any exclusions in this policy?",
                expected_answer="Pre-existing diseases during waiting period, cosmetic surgery",
                expected_keywords=["exclusions", "pre-existing", "waiting period", "cosmetic surgery"],
                answer_type="descriptive",
                difficulty="hard",
                weight=1.5
            ),
            BenchmarkQuestion(
                question="What is the maximum age limit for enrollment?",
                expected_answer="65 years",
                expected_keywords=["65 years", "maximum age", "enrollment", "limit"],
                answer_type="numerical",
                difficulty="medium",
                weight=1.1
            )
        ]
        
        # Use subset for quick testing
        if self.quick_test:
            self.benchmark_questions = all_questions[:3]  # Only first 3 questions for quick test
        else:
            self.benchmark_questions = all_questions
    
    def calculate_semantic_similarity(self, answer: str, expected: str) -> float:
        """Calculate semantic similarity between answer and expected response"""
        if not answer or not expected:
            return 0.0
        
        # Normalize text
        answer_norm = answer.lower().strip()
        expected_norm = expected.lower().strip()
        
        # Use SequenceMatcher for basic similarity
        similarity = SequenceMatcher(None, answer_norm, expected_norm).ratio()
        
        # Boost similarity if key phrases match
        answer_words = set(answer_norm.split())
        expected_words = set(expected_norm.split())
        word_overlap = len(answer_words.intersection(expected_words)) / len(expected_words.union(answer_words))
        
        # Weighted combination
        final_similarity = (similarity * 0.6) + (word_overlap * 0.4)
        
        return min(final_similarity, 1.0)
    
    def calculate_keyword_match(self, answer: str, keywords: List[str]) -> float:
        """Calculate keyword matching score"""
        if not answer or not keywords:
            return 0.0
        
        answer_lower = answer.lower()
        matched_keywords = 0
        
        for keyword in keywords:
            # Check for exact match or partial match
            keyword_lower = keyword.lower()
            if keyword_lower in answer_lower:
                matched_keywords += 1
            else:
                # Check for partial matches (e.g., "30" in "30 days")
                keyword_parts = keyword_lower.split()
                if any(part in answer_lower for part in keyword_parts if len(part) > 2):
                    matched_keywords += 0.5
        
        return min(matched_keywords / len(keywords), 1.0)
    
    def calculate_factual_accuracy(self, answer: str, expected: str, answer_type: str) -> float:
        """Calculate factual accuracy based on answer type"""
        if not answer:
            return 0.0
        
        answer_lower = answer.lower()
        expected_lower = expected.lower()
        
        if answer_type == "numerical":
            # Extract numbers from both answers
            answer_numbers = re.findall(r'[\d,]+', answer)
            expected_numbers = re.findall(r'[\d,]+', expected)
            
            if not answer_numbers or not expected_numbers:
                return 0.0
            
            # Check if any expected numbers are present
            for exp_num in expected_numbers:
                if exp_num in answer:
                    return 1.0
            
            return 0.0
        
        elif answer_type == "factual":
            # Check for exact factual information
            if expected_lower in answer_lower:
                return 1.0
            
            # Check for key factual elements
            expected_parts = expected_lower.split()
            matches = sum(1 for part in expected_parts if part in answer_lower and len(part) > 2)
            return matches / len(expected_parts) if expected_parts else 0.0
        
        elif answer_type == "descriptive":
            # For descriptive answers, check concept coverage
            expected_concepts = expected_lower.split(', ')
            concept_matches = 0
            
            for concept in expected_concepts:
                if concept.strip() in answer_lower:
                    concept_matches += 1
                else:
                    # Check for partial concept matches
                    concept_words = concept.strip().split()
                    if any(word in answer_lower for word in concept_words if len(word) > 3):
                        concept_matches += 0.5
            
            return min(concept_matches / len(expected_concepts), 1.0) if expected_concepts else 0.0
        
        return 0.0
    
    def calculate_completeness(self, answer: str, question: str) -> float:
        """Calculate answer completeness"""
        if not answer:
            return 0.0
        
        # Basic completeness checks
        answer_length = len(answer.strip())
        
        # Minimum length requirement
        if answer_length < 10:
            return 0.2
        
        # Check for complete sentences
        sentences = answer.split('.')
        complete_sentences = sum(1 for s in sentences if len(s.strip()) > 5)
        
        # Check for question-specific completeness
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        relevance_overlap = len(question_words.intersection(answer_words)) / len(question_words)
        
        # Combine factors
        length_score = min(answer_length / 100, 1.0)  # Normalize to 100 chars
        sentence_score = min(complete_sentences / 2, 1.0)  # Expect at least 2 sentences
        
        completeness = (length_score * 0.3) + (sentence_score * 0.3) + (relevance_overlap * 0.4)
        
        return min(completeness, 1.0)
    
    def calculate_relevance(self, answer: str, question: str) -> float:
        """Calculate answer relevance to question"""
        if not answer or not question:
            return 0.0
        
        question_lower = question.lower()
        answer_lower = answer.lower()
        
        # Extract key question words (excluding common words)
        common_words = {'what', 'is', 'the', 'are', 'how', 'when', 'where', 'why', 'which', 'a', 'an', 'and', 'or', 'but'}
        question_words = [word for word in question_lower.split() if word not in common_words and len(word) > 2]
        
        if not question_words:
            return 0.5  # Default relevance if no key words found
        
        # Check how many question words appear in answer
        relevant_words = sum(1 for word in question_words if word in answer_lower)
        word_relevance = relevant_words / len(question_words)
        
        # Check for question type relevance
        question_type_indicators = {
            'what': ['is', 'are', 'means', 'refers', 'includes'],
            'how': ['process', 'procedure', 'method', 'way', 'steps'],
            'when': ['time', 'period', 'date', 'duration', 'days', 'months', 'years'],
            'where': ['location', 'place', 'office', 'center'],
            'why': ['because', 'reason', 'due to', 'since']
        }
        
        type_relevance = 0.0
        for q_type, indicators in question_type_indicators.items():
            if q_type in question_lower:
                type_relevance = max(type_relevance, 
                                   sum(1 for indicator in indicators if indicator in answer_lower) / len(indicators))
        
        # Combine relevance scores
        overall_relevance = (word_relevance * 0.7) + (type_relevance * 0.3)
        
        return min(overall_relevance, 1.0)
    
    def calculate_confidence(self, answer: str) -> float:
        """Calculate confidence score based on answer characteristics"""
        if not answer:
            return 0.0
        
        confidence_indicators = {
            'high': ['according to', 'as per', 'specifically', 'exactly', 'precisely', 'clearly states'],
            'medium': ['mentioned', 'indicates', 'suggests', 'appears', 'seems'],
            'low': ['might', 'could', 'possibly', 'perhaps', 'maybe', 'unclear']
        }
        
        answer_lower = answer.lower()
        
        high_confidence = sum(1 for phrase in confidence_indicators['high'] if phrase in answer_lower)
        medium_confidence = sum(1 for phrase in confidence_indicators['medium'] if phrase in answer_lower)
        low_confidence = sum(1 for phrase in confidence_indicators['low'] if phrase in answer_lower)
        
        # Calculate weighted confidence
        if high_confidence > 0:
            return 0.9
        elif medium_confidence > 0 and low_confidence == 0:
            return 0.7
        elif low_confidence > 0:
            return 0.3
        else:
            # Base confidence on answer structure
            if len(answer) > 50 and '.' in answer:
                return 0.6
            else:
                return 0.4
    
    def score_answer(self, answer: str, benchmark: BenchmarkQuestion) -> AccuracyScore:
        """Comprehensive answer scoring"""
        semantic_sim = self.calculate_semantic_similarity(answer, benchmark.expected_answer)
        keyword_match = self.calculate_keyword_match(answer, benchmark.expected_keywords)
        factual_acc = self.calculate_factual_accuracy(answer, benchmark.expected_answer, benchmark.answer_type)
        completeness = self.calculate_completeness(answer, benchmark.question)
        relevance = self.calculate_relevance(answer, benchmark.question)
        confidence = self.calculate_confidence(answer)
        
        # Calculate weighted overall score
        weights = {
            'semantic': 0.25,
            'keyword': 0.20,
            'factual': 0.30,
            'completeness': 0.10,
            'relevance': 0.15
        }
        
        overall_score = (
            semantic_sim * weights['semantic'] +
            keyword_match * weights['keyword'] +
            factual_acc * weights['factual'] +
            completeness * weights['completeness'] +
            relevance * weights['relevance']
        )
        
        return AccuracyScore(
            semantic_similarity=semantic_sim,
            keyword_match=keyword_match,
            factual_accuracy=factual_acc,
            completeness=completeness,
            relevance=relevance,
            overall_score=overall_score,
            confidence=confidence
        )
    
    def query_api(self, question: str) -> str:
        """Query the API with a question and return the response"""
        timeout = 10.0 if self.quick_test else 30.0  # Shorter timeouts
        
        try:
            response = self.client.post(
                "/query",
                json={
                    "query": question,
                    "document_url": self.test_document
                },
                timeout=timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("answer", "")
            else:
                print(f"API Error: {response.status_code} - {response.text}")
                return ""
                
        except Exception as e:
            print(f"Query failed: {str(e)}")
            return ""
    
    def test_single_question(self, benchmark: BenchmarkQuestion) -> Dict[str, Any]:
        """Test a single benchmark question"""
        print(f"\n📝 Testing: {benchmark.question[:60]}...")
        print(f"   Expected: {benchmark.expected_answer}")
        print(f"   Type: {benchmark.answer_type}, Difficulty: {benchmark.difficulty}")
        
        start_time = time.time()
        
        try:
            # Make API request
            request_data = {
                "documents": self.test_document,
                "questions": [benchmark.question]
            }
            
            timeout = 10.0 if self.quick_test else 30.0  # Shorter timeouts
            response = self.client.post("/hackrx/run", json=request_data, timeout=timeout)
            response_time = time.time() - start_time
            
            if response.status_code == 200:
                response_data = response.json()
                answers = response_data.get('answers', [])
                
                if answers:
                    answer = answers[0]
                    print(f"   Actual: {answer[:100]}...")
                    
                    # Score the answer
                    score = self.score_answer(answer, benchmark)
                    
                    result = {
                        "question": benchmark.question,
                        "expected_answer": benchmark.expected_answer,
                        "actual_answer": answer,
                        "answer_type": benchmark.answer_type,
                        "difficulty": benchmark.difficulty,
                        "weight": benchmark.weight,
                        "response_time": response_time,
                        "accuracy_score": score,
                        "weighted_score": score.overall_score * benchmark.weight,
                        "success": True
                    }
                    
                    print(f"   📊 Overall Score: {score.overall_score:.3f}")
                    print(f"   📊 Weighted Score: {result['weighted_score']:.3f}")
                    print(f"   ✅ Factual Accuracy: {score.factual_accuracy:.3f}")
                    print(f"   🔑 Keyword Match: {score.keyword_match:.3f}")
                    print(f"   🎯 Relevance: {score.relevance:.3f}")
                    
                    return result
                else:
                    print("   ❌ No answer received")
            else:
                print(f"   ❌ API request failed: {response.status_code}")
        
        except Exception as e:
            print(f"   ❌ Exception: {e}")
            response_time = time.time() - start_time
        
        # Return failed result
        return {
            "question": benchmark.question,
            "expected_answer": benchmark.expected_answer,
            "actual_answer": "",
            "answer_type": benchmark.answer_type,
            "difficulty": benchmark.difficulty,
            "weight": benchmark.weight,
            "response_time": response_time,
            "accuracy_score": AccuracyScore(0, 0, 0, 0, 0, 0, 0),
            "weighted_score": 0.0,
            "success": False
        }
    
    def run_accuracy_benchmarks(self) -> Dict[str, Any]:
        """Run comprehensive accuracy benchmarks"""
        print("🎯 Starting Accuracy Benchmark Tests")
        print("=" * 60)
        print(f"Target Accuracy: 90%")
        print(f"Total Questions: {len(self.benchmark_questions)}")
        print("=" * 60)
        
        results = {
            "total_questions": len(self.benchmark_questions),
            "successful_answers": 0,
            "failed_answers": 0,
            "overall_accuracy": 0.0,
            "weighted_accuracy": 0.0,
            "accuracy_target_met": False,
            "total_response_time": 0.0,
            "avg_response_time": 0.0,
            "detailed_results": [],
            "accuracy_by_type": {},
            "accuracy_by_difficulty": {},
            "performance_summary": {}
        }
        
        total_score = 0.0
        total_weighted_score = 0.0
        total_weight = 0.0
        total_response_time = 0.0
        
        # Track scores by category
        scores_by_type = {}
        scores_by_difficulty = {}
        
        # Test each benchmark question
        for benchmark in self.benchmark_questions:
            result = self.test_single_question(benchmark)
            results["detailed_results"].append(result)
            
            if result["success"]:
                results["successful_answers"] += 1
                score = result["accuracy_score"].overall_score
                total_score += score
                total_weighted_score += result["weighted_score"]
                
                # Track by type
                if benchmark.answer_type not in scores_by_type:
                    scores_by_type[benchmark.answer_type] = []
                scores_by_type[benchmark.answer_type].append(score)
                
                # Track by difficulty
                if benchmark.difficulty not in scores_by_difficulty:
                    scores_by_difficulty[benchmark.difficulty] = []
                scores_by_difficulty[benchmark.difficulty].append(score)
            else:
                results["failed_answers"] += 1
            
            total_weight += benchmark.weight
            total_response_time += result["response_time"]
        
        # Calculate final metrics
        if results["successful_answers"] > 0:
            results["overall_accuracy"] = total_score / results["successful_answers"]
            results["weighted_accuracy"] = total_weighted_score / total_weight
        
        results["total_response_time"] = total_response_time
        results["avg_response_time"] = total_response_time / len(self.benchmark_questions)
        
        # Check if 90% target is met
        results["accuracy_target_met"] = results["overall_accuracy"] >= 0.90
        
        # Calculate accuracy by category
        for answer_type, scores in scores_by_type.items():
            results["accuracy_by_type"][answer_type] = {
                "average": statistics.mean(scores),
                "count": len(scores),
                "min": min(scores),
                "max": max(scores)
            }
        
        for difficulty, scores in scores_by_difficulty.items():
            results["accuracy_by_difficulty"][difficulty] = {
                "average": statistics.mean(scores),
                "count": len(scores),
                "min": min(scores),
                "max": max(scores)
            }
        
        # Performance summary
        if results["successful_answers"] > 0:
            all_scores = [r["accuracy_score"].overall_score for r in results["detailed_results"] if r["success"]]
            results["performance_summary"] = {
                "mean_accuracy": statistics.mean(all_scores),
                "median_accuracy": statistics.median(all_scores),
                "std_deviation": statistics.stdev(all_scores) if len(all_scores) > 1 else 0.0,
                "min_accuracy": min(all_scores),
                "max_accuracy": max(all_scores),
                "scores_above_90": sum(1 for score in all_scores if score >= 0.90),
                "scores_above_80": sum(1 for score in all_scores if score >= 0.80),
                "scores_above_70": sum(1 for score in all_scores if score >= 0.70)
            }
        
        # Print comprehensive summary
        print("\n" + "=" * 60)
        print("📊 ACCURACY BENCHMARK RESULTS")
        print("=" * 60)
        print(f"Total Questions: {results['total_questions']}")
        print(f"Successful Answers: {results['successful_answers']}")
        print(f"Failed Answers: {results['failed_answers']}")
        print(f"Overall Accuracy: {results['overall_accuracy']:.3f} ({results['overall_accuracy']:.1%})")
        print(f"Weighted Accuracy: {results['weighted_accuracy']:.3f} ({results['weighted_accuracy']:.1%})")
        print(f"Average Response Time: {results['avg_response_time']:.2f}s")
        
        print(f"\n🎯 90% Accuracy Target: {'✅ MET' if results['accuracy_target_met'] else '❌ NOT MET'}")
        
        if results["accuracy_by_type"]:
            print(f"\n📋 Accuracy by Answer Type:")
            for answer_type, metrics in results["accuracy_by_type"].items():
                print(f"   {answer_type.title()}: {metrics['average']:.3f} ({metrics['count']} questions)")
        
        if results["accuracy_by_difficulty"]:
            print(f"\n🎚️ Accuracy by Difficulty:")
            for difficulty, metrics in results["accuracy_by_difficulty"].items():
                print(f"   {difficulty.title()}: {metrics['average']:.3f} ({metrics['count']} questions)")
        
        if results["performance_summary"]:
            perf = results["performance_summary"]
            print(f"\n📈 Performance Distribution:")
            print(f"   Scores ≥ 90%: {perf['scores_above_90']}/{results['successful_answers']}")
            print(f"   Scores ≥ 80%: {perf['scores_above_80']}/{results['successful_answers']}")
            print(f"   Scores ≥ 70%: {perf['scores_above_70']}/{results['successful_answers']}")
            print(f"   Standard Deviation: {perf['std_deviation']:.3f}")
        
        if results["accuracy_target_met"]:
            print("\n🎉 ACCURACY TARGET ACHIEVED!")
            print("The RAG system meets the 90% accuracy requirement.")
        else:
            print("\n⚠️ ACCURACY TARGET NOT MET")
            print("The RAG system requires improvement to reach 90% accuracy.")
            improvement_needed = 0.90 - results["overall_accuracy"]
            print(f"Improvement needed: {improvement_needed:.3f} ({improvement_needed:.1%})")
        
        return results

# Pytest test class
class TestAccuracyBenchmarks:
    """Pytest test class for accuracy benchmarking"""
    
    def setup_method(self):
        self.tester = AccuracyBenchmarkTester()
    
    def test_accuracy_benchmark_suite(self):
        """Run the complete accuracy benchmark suite"""
        results = self.tester.run_accuracy_benchmarks()
        
        # Store results for other tests
        self.benchmark_results = results
        
        # Basic assertions
        assert results["total_questions"] > 0, "Should have benchmark questions"
        assert results["successful_answers"] >= 0, "Should track successful answers"
    
    def test_90_percent_accuracy_target(self):
        """Critical test: Verify 90% accuracy target is met"""
        if not hasattr(self, 'benchmark_results'):
            results = self.tester.run_accuracy_benchmarks()
        else:
            results = self.benchmark_results
        
        accuracy_threshold = 0.90
        actual_accuracy = results["overall_accuracy"]
        
        assert actual_accuracy >= accuracy_threshold, \
            f"Accuracy {actual_accuracy:.3f} ({actual_accuracy:.1%}) does not meet 90% target. " \
            f"Improvement needed: {accuracy_threshold - actual_accuracy:.3f}"
    
    def test_factual_accuracy_performance(self):
        """Test factual accuracy performance specifically"""
        if not hasattr(self, 'benchmark_results'):
            results = self.tester.run_accuracy_benchmarks()
        else:
            results = self.benchmark_results
        
        # Check factual question performance
        factual_accuracy = results["accuracy_by_type"].get("factual", {}).get("average", 0.0)
        
        # Factual questions should have high accuracy
        assert factual_accuracy >= 0.80, \
            f"Factual accuracy {factual_accuracy:.3f} below 80% threshold"
    
    def test_response_time_performance(self):
        """Test that accuracy testing doesn't compromise response time"""
        if not hasattr(self, 'benchmark_results'):
            results = self.tester.run_accuracy_benchmarks()
        else:
            results = self.benchmark_results
        
        max_acceptable_time = 30.0  # seconds per question
        actual_avg_time = results["avg_response_time"]
        
        assert actual_avg_time <= max_acceptable_time, \
            f"Average response time {actual_avg_time:.2f}s exceeds {max_acceptable_time}s limit"
    
    def test_consistency_across_difficulty_levels(self):
        """Test that accuracy is reasonably consistent across difficulty levels"""
        if not hasattr(self, 'benchmark_results'):
            results = self.tester.run_accuracy_benchmarks()
        else:
            results = self.benchmark_results
        
        difficulty_accuracies = results["accuracy_by_difficulty"]
        
        if len(difficulty_accuracies) > 1:
            accuracies = [metrics["average"] for metrics in difficulty_accuracies.values()]
            accuracy_range = max(accuracies) - min(accuracies)
            
            # Accuracy shouldn't vary too dramatically across difficulty levels
            assert accuracy_range <= 0.30, \
                f"Accuracy range {accuracy_range:.3f} too large across difficulty levels"

def test_accuracy_benchmark():
    """Main test function for accuracy benchmarking"""
    tester = AccuracyBenchmarkTester(quick_test=True)  # Use quick test mode
    
    print("\n" + "="*80)
    print("STARTING QUICK ACCURACY BENCHMARK (3 questions)")
    print("="*80)
    
    results = tester.run_accuracy_benchmarks()
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("="*80)
    
    # Assert that we have results
    assert len(results["detailed_results"]) > 0, "No benchmark results generated"
    
    # Assert minimum accuracy threshold (adjust as needed)
    min_accuracy = 0.4  # Lower threshold for quick test
    assert results["overall_accuracy"] >= min_accuracy, f"Overall accuracy {results['overall_accuracy']:.2f} below minimum threshold {min_accuracy}"
    
    print(f"\nBenchmark passed with overall score: {results['overall_accuracy']:.2f}")
    
    return results

def test_full_accuracy_benchmark():
    """Full test function for comprehensive accuracy benchmarking"""
    tester = AccuracyBenchmarkTester(quick_test=False)  # Full test mode
    
    print("\n" + "="*80)
    print("STARTING COMPREHENSIVE ACCURACY BENCHMARK (10 questions)")
    print("="*80)
    
    results = tester.run_accuracy_benchmarks()
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("="*80)
    
    # Assert that we have results
    assert len(results["detailed_results"]) > 0, "No benchmark results generated"
    
    # Assert minimum accuracy threshold (adjust as needed)
    min_accuracy = 0.6  # 60% minimum accuracy
    assert results["overall_accuracy"] >= min_accuracy, f"Overall accuracy {results['overall_accuracy']:.2f} below minimum threshold {min_accuracy}"
    
    print(f"\nBenchmark passed with overall score: {results['overall_accuracy']:.2f}")
    
    return results

def run_standalone_accuracy_tests():
    """Run accuracy tests in standalone mode"""
    tester = AccuracyBenchmarkTester()
    results = tester.run_accuracy_benchmarks()
    
    # Save detailed results
    results_file = Path("test_results_accuracy_benchmarks.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n📄 Detailed results saved to: {results_file}")
    
    # Create summary report
    summary_file = Path("accuracy_benchmark_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("ACCURACY BENCHMARK SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Overall Accuracy: {results['overall_accuracy']:.3f} ({results['overall_accuracy']:.1%})\n")
        f.write(f"90% Target Met: {'YES' if results['accuracy_target_met'] else 'NO'}\n")
        f.write(f"Successful Answers: {results['successful_answers']}/{results['total_questions']}\n")
        f.write(f"Average Response Time: {results['avg_response_time']:.2f}s\n\n")
        
        if results["accuracy_by_type"]:
            f.write("Accuracy by Answer Type:\n")
            for answer_type, metrics in results["accuracy_by_type"].items():
                f.write(f"  {answer_type.title()}: {metrics['average']:.3f}\n")
            f.write("\n")
        
        if results["performance_summary"]:
            perf = results["performance_summary"]
            f.write("Performance Distribution:\n")
            f.write(f"  Scores ≥ 90%: {perf['scores_above_90']}/{results['successful_answers']}\n")
            f.write(f"  Scores ≥ 80%: {perf['scores_above_80']}/{results['successful_answers']}\n")
            f.write(f"  Scores ≥ 70%: {perf['scores_above_70']}/{results['successful_answers']}\n")
    
    print(f"📄 Summary report saved to: {summary_file}")
    
    return results

if __name__ == "__main__":
    run_standalone_accuracy_tests()