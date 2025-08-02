"""
Comprehensive Evaluation: PyMuPDF vs LLM OCR Parsing
Compare PDF parsing speed, accuracy, and data quality between traditional and LLM methods.
"""

import os
import time
import json
import statistics
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass
import pandas as pd
from difflib import SequenceMatcher

from pymupdf_parser import PyMuPDFParser, ParsedDocument
from llm_ocr_parser import LLMOCRParser, LLMParsedDocument


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    parsing_time: float
    text_length: int
    table_count: int
    image_count: int
    file_size: int
    pages: int
    chars_per_second: float
    pages_per_second: float
    api_cost: float = 0.0
    structured_data_quality: float = 0.0


@dataclass
class ComparisonResult:
    """Container for comparison results"""
    filename: str
    pymupdf_metrics: EvaluationMetrics
    llm_ocr_metrics: EvaluationMetrics
    text_similarity: float
    table_comparison: Dict[str, Any]
    quality_score: Dict[str, float]
    speed_advantage: str
    accuracy_advantage: str


class DocumentParsingEvaluator:
    """Comprehensive evaluator for document parsing methods"""
    
    def __init__(self, openrouter_api_key: str = None):
        self.pymupdf_parser = PyMuPDFParser()
        
        api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        if api_key:
            self.llm_parser = LLMOCRParser(api_key=api_key)
        else:
            print("⚠️  No OpenRouter API key found. LLM OCR evaluation will be skipped.")
            self.llm_parser = None
    
    def evaluate_single_document(self, file_path: str) -> ComparisonResult:
        """Evaluate a single document with both methods"""
        file_path = Path(file_path)
        
        print(f"\n{'='*60}")
        print(f"Evaluating: {file_path.name}")
        print(f"File size: {file_path.stat().st_size / 1024:.1f} KB")
        print(f"{'='*60}")
        
        # PyMuPDF parsing
        print("\n🔧 PyMuPDF (Traditional) Parsing...")
        pymupdf_start = time.perf_counter()
        try:
            pymupdf_result = self.pymupdf_parser.parse_document(str(file_path))
            pymupdf_success = True
            print(f"✅ PyMuPDF completed in {pymupdf_result.parsing_time:.2f}s")
        except Exception as e:
            print(f"❌ PyMuPDF failed: {e}")
            pymupdf_result = None
            pymupdf_success = False
        
        # LLM OCR parsing
        llm_result = None
        llm_success = False
        
        if self.llm_parser:
            print("\n🤖 LLM OCR (Gemini 2.5 Pro) Parsing...")
            try:
                llm_result = self.llm_parser.parse_document(str(file_path))
                llm_success = True
                print(f"✅ LLM OCR completed in {llm_result.parsing_time:.2f}s (${llm_result.api_cost:.4f})")
            except Exception as e:
                print(f"❌ LLM OCR failed: {e}")
        
        # Generate comparison
        return self._compare_results(file_path.name, pymupdf_result, llm_result)
    
    def evaluate_batch(self, file_paths: List[str]) -> List[ComparisonResult]:
        """Evaluate multiple documents"""
        results = []
        
        for file_path in file_paths:
            try:
                result = self.evaluate_single_document(file_path)
                results.append(result)
            except Exception as e:
                print(f"❌ Failed to evaluate {Path(file_path).name}: {e}")
        
        return results
    
    def _compare_results(self, filename: str, pymupdf_result, llm_result) -> ComparisonResult:
        """Compare results from both parsers"""
        
        # PyMuPDF metrics
        if pymupdf_result:
            pymupdf_metrics = EvaluationMetrics(
                parsing_time=pymupdf_result.parsing_time,
                text_length=len(pymupdf_result.text),
                table_count=len(pymupdf_result.tables),
                image_count=len(pymupdf_result.images),
                file_size=pymupdf_result.file_size,
                pages=pymupdf_result.page_count,
                chars_per_second=len(pymupdf_result.text) / max(pymupdf_result.parsing_time, 0.001),
                pages_per_second=pymupdf_result.page_count / max(pymupdf_result.parsing_time, 0.001)
            )
        else:
            pymupdf_metrics = EvaluationMetrics(
                parsing_time=float('inf'), text_length=0, table_count=0,
                image_count=0, file_size=0, pages=0, chars_per_second=0, pages_per_second=0
            )
        
        # LLM OCR metrics
        if llm_result:
            llm_metrics = EvaluationMetrics(
                parsing_time=llm_result.parsing_time,
                text_length=len(llm_result.text),
                table_count=len(llm_result.tables),
                image_count=0,  # LLM doesn't extract images
                file_size=llm_result.file_size,
                pages=llm_result.page_count,
                chars_per_second=len(llm_result.text) / max(llm_result.parsing_time, 0.001),
                pages_per_second=llm_result.page_count / max(llm_result.parsing_time, 0.001),
                api_cost=llm_result.api_cost,
                structured_data_quality=len(llm_result.structured_data)
            )
        else:
            llm_metrics = EvaluationMetrics(
                parsing_time=float('inf'), text_length=0, table_count=0,
                image_count=0, file_size=0, pages=0, chars_per_second=0, pages_per_second=0
            )
        
        # Text similarity
        text_similarity = 0.0
        if pymupdf_result and llm_result and pymupdf_result.text and llm_result.text:
            text_similarity = SequenceMatcher(None, 
                                            pymupdf_result.text.lower(),
                                            llm_result.text.lower()).ratio()
        
        # Table comparison
        table_comparison = self._compare_tables(pymupdf_result, llm_result)
        
        # Quality scores
        quality_score = {
            'pymupdf_completeness': self._calculate_completeness_score(pymupdf_result),
            'llm_completeness': self._calculate_completeness_score(llm_result),
            'pymupdf_structure': self._calculate_structure_score(pymupdf_result),
            'llm_structure': self._calculate_structure_score(llm_result)
        }
        
        # Determine advantages
        speed_advantage = "PyMuPDF" if pymupdf_metrics.parsing_time < llm_metrics.parsing_time else "LLM OCR"
        accuracy_advantage = "LLM OCR" if llm_metrics.structured_data_quality > 0 else "PyMuPDF"
        
        return ComparisonResult(
            filename=filename,
            pymupdf_metrics=pymupdf_metrics,
            llm_ocr_metrics=llm_metrics,
            text_similarity=text_similarity,
            table_comparison=table_comparison,
            quality_score=quality_score,
            speed_advantage=speed_advantage,
            accuracy_advantage=accuracy_advantage
        )
    
    def _compare_tables(self, pymupdf_result, llm_result) -> Dict[str, Any]:
        """Compare table extraction quality"""
        comparison = {
            'pymupdf_tables': len(pymupdf_result.tables) if pymupdf_result else 0,
            'llm_tables': len(llm_result.tables) if llm_result else 0,
            'table_similarity': 0.0
        }
        
        if pymupdf_result and llm_result and pymupdf_result.tables and llm_result.tables:
            # Compare first table as sample
            try:
                pymupdf_table_str = pymupdf_result.tables[0].to_string()
                llm_table_str = llm_result.tables[0].to_string()
                comparison['table_similarity'] = SequenceMatcher(
                    None, pymupdf_table_str, llm_table_str
                ).ratio()
            except:
                comparison['table_similarity'] = 0.0
        
        return comparison
    
    def _calculate_completeness_score(self, result) -> float:
        """Calculate completeness score based on extracted content"""
        if not result:
            return 0.0
        
        score = 0.0
        
        # Text length (normalized)
        if hasattr(result, 'text') and result.text:
            score += min(len(result.text) / 10000, 1.0) * 0.4
        
        # Tables
        if hasattr(result, 'tables'):
            score += min(len(result.tables) / 5, 1.0) * 0.3
        
        # Images (for PyMuPDF)
        if hasattr(result, 'images'):
            score += min(len(result.images) / 10, 1.0) * 0.1
        
        # Structured data (for LLM)
        if hasattr(result, 'structured_data') and result.structured_data:
            score += min(len(result.structured_data) / 10, 1.0) * 0.2
        
        return min(score, 1.0)
    
    def _calculate_structure_score(self, result) -> float:
        """Calculate structure preservation score"""
        if not result or not hasattr(result, 'text') or not result.text:
            return 0.0
        
        text = result.text
        score = 0.0
        
        # Paragraph breaks
        paragraphs = text.count('\n\n')
        score += min(paragraphs / 20, 1.0) * 0.3
        
        # Headers (capital letters at line start)
        import re
        headers = len(re.findall(r'^[A-Z][A-Z\s]+$', text, re.MULTILINE))
        score += min(headers / 10, 1.0) * 0.3
        
        # Lists and bullets
        lists = text.count('•') + text.count('-') + len(re.findall(r'^\d+\.', text, re.MULTILINE))
        score += min(lists / 20, 1.0) * 0.2
        
        # Table markers
        table_markers = text.count('[TABLE]') + text.count('|')
        score += min(table_markers / 50, 1.0) * 0.2
        
        return min(score, 1.0)
    
    def generate_report(self, results: List[ComparisonResult]) -> str:
        """Generate comprehensive evaluation report"""
        if not results:
            return "No results to report."
        
        report = []
        report.append("\n" + "="*80)
        report.append("DOCUMENT PARSING EVALUATION REPORT")
        report.append("PyMuPDF vs LLM OCR (Gemini 2.5 Pro)")
        report.append("="*80)
        
        # Summary statistics
        pymupdf_times = [r.pymupdf_metrics.parsing_time for r in results if r.pymupdf_metrics.parsing_time != float('inf')]
        llm_times = [r.llm_ocr_metrics.parsing_time for r in results if r.llm_ocr_metrics.parsing_time != float('inf')]
        
        report.append("\n📊 PERFORMANCE SUMMARY")
        report.append("-" * 40)
        
        if pymupdf_times:
            report.append(f"PyMuPDF Average Time: {statistics.mean(pymupdf_times):.2f}s")
            report.append(f"PyMuPDF Fastest: {min(pymupdf_times):.2f}s")
            report.append(f"PyMuPDF Slowest: {max(pymupdf_times):.2f}s")
        
        if llm_times:
            report.append(f"LLM OCR Average Time: {statistics.mean(llm_times):.2f}s")
            report.append(f"LLM OCR Fastest: {min(llm_times):.2f}s")
            report.append(f"LLM OCR Slowest: {max(llm_times):.2f}s")
            
            total_cost = sum(r.llm_ocr_metrics.api_cost for r in results)
            report.append(f"Total LLM API Cost: ${total_cost:.4f}")
        
        # Speed comparison
        if pymupdf_times and llm_times:
            speed_ratio = statistics.mean(llm_times) / statistics.mean(pymupdf_times)
            report.append(f"\n⚡ Speed Ratio: PyMuPDF is {speed_ratio:.1f}x faster")
        
        # Individual results
        report.append("\n📋 DETAILED RESULTS")
        report.append("-" * 40)
        
        for result in results:
            report.append(f"\n📄 {result.filename}")
            report.append(f"  PyMuPDF: {result.pymupdf_metrics.parsing_time:.2f}s, {result.pymupdf_metrics.text_length:,} chars, {result.pymupdf_metrics.table_count} tables")
            report.append(f"  LLM OCR: {result.llm_ocr_metrics.parsing_time:.2f}s, {result.llm_ocr_metrics.text_length:,} chars, {result.llm_ocr_metrics.table_count} tables (${result.llm_ocr_metrics.api_cost:.4f})")
            report.append(f"  Text Similarity: {result.text_similarity:.2%}")
            report.append(f"  Speed Winner: {result.speed_advantage}")
            report.append(f"  Quality Winner: {result.accuracy_advantage}")
        
        # Recommendations
        report.append("\n🎯 RECOMMENDATIONS")
        report.append("-" * 40)
        
        if pymupdf_times and llm_times:
            avg_pymupdf_time = statistics.mean(pymupdf_times)
            avg_llm_time = statistics.mean(llm_times)
            
            if avg_pymupdf_time < avg_llm_time:
                report.append("• Use PyMuPDF for: High-volume processing, cost-sensitive applications")
                report.append("• Use LLM OCR for: Complex layouts, scanned documents, maximum accuracy")
            else:
                report.append("• Use LLM OCR for: All document types (comparable speed + better accuracy)")
                report.append("• Use PyMuPDF for: Cost-sensitive applications")
        
        return "\n".join(report)


def main():
    """Main evaluation function"""
    # Check for dataset files
    dataset_path = Path("./dataset")
    pdf_files = list(dataset_path.glob("*.pdf"))
    
    if not pdf_files:
        print("❌ No PDF files found in dataset directory")
        return
    
    print(f"🔍 Found {len(pdf_files)} PDF files for evaluation")
    
    # Initialize evaluator
    evaluator = DocumentParsingEvaluator()
    
    # Run evaluation on first 3 files (to manage costs)
    test_files = [str(f) for f in pdf_files[:3]]
    
    print(f"\n🚀 Starting evaluation of {len(test_files)} documents...")
    results = evaluator.evaluate_batch(test_files)
    
    # Generate and display report
    report = evaluator.generate_report(results)
    print(report)
    
    # Save report to file
    with open("parsing_evaluation_report.txt", "w") as f:
        f.write(report)
    
    print(f"\n💾 Report saved to: parsing_evaluation_report.txt")


if __name__ == "__main__":
    main()
