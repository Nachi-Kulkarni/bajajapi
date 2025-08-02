"""
Special Case Handlers for Insurance RAG System
Implements dedicated handlers for high-value query types like policy numbers, dates, amounts, and technical terms.
"""

import re
import logging
from typing import List, Dict, Optional, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpecialCaseHandler:
    """
    Handles special query types for more precise retrieval in the insurance domain.
    """

    def __init__(self, documents: List[Dict]):
        """Initialize with the document set."""
        self.documents = documents
        self.doc_contents = [doc.get('content', '').lower() for doc in documents]

    def handle_policy_number(self, query: str) -> Optional[List[Dict]]:
        """Handle exact policy number lookups."""
        # Very specific regex for policy numbers to avoid false positives
        match = re.fullmatch(r'[A-Z]{2,3}-[A-Z]{3}-[0-9]{4}-[0-9]{3,}', query, re.IGNORECASE)
        if not match:
            return None
        
        logger.info(f"Handling as a policy number lookup: {query}")
        results = []
        for doc in self.documents:
            if query.lower() in doc.get('content', '').lower():
                results.append({
                    'content': doc['content'],
                    'metadata': doc['metadata'],
                    'score': 1.0,  # Max score for direct match
                    'match_type': 'policy_number'
                })
        return results

    def handle_date_amount_query(self, query: str) -> Optional[List[Dict]]:
        """Handle queries with specific dates or amounts."""
        dates = re.findall(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', query)
        amounts = re.findall(r'(?:rs\.?|inr|rupees?)\s*([,\d]+\.?\d*)', query, re.IGNORECASE)

        if not dates and not amounts:
            return None

        logger.info(f"Handling as a date/amount query. Dates: {dates}, Amounts: {amounts}")
        results = []
        for i, content in enumerate(self.doc_contents):
            score = 0
            matched_terms = []
            for date in dates:
                if date in content:
                    score += 1
                    matched_terms.append(date)
            for amount in amounts:
                if amount in content:
                    score += 1
                    matched_terms.append(amount)
            
            if score > 0:
                results.append({
                    'content': self.documents[i]['content'],
                    'metadata': self.documents[i]['metadata'],
                    'score': score,
                    'match_type': 'date_amount',
                    'matched_terms': matched_terms
                })
        
        return sorted(results, key=lambda x: x['score'], reverse=True) if results else None

    def handle_clause_reference(self, query: str) -> Optional[List[Dict]]:
        """Handle queries referring to specific clauses or sections."""
        match = re.search(r'(clause|section|part|article)\s+([A-Z0-9\.]+)', query, re.IGNORECASE)
        if not match:
            return None
        
        ref_type, ref_id = match.groups()
        logger.info(f"Handling as a clause reference: {ref_type} {ref_id}")
        
        results = []
        for i, content in enumerate(self.doc_contents):
            # This regex is more specific to find the exact clause in the document
            pattern = f'{ref_type}\\s+{re.escape(ref_id)}[\\s\\.:]'
            if re.search(pattern, content, re.IGNORECASE):
                results.append({
                    'content': self.documents[i]['content'],
                    'metadata': self.documents[i]['metadata'],
                    'score': 1.0, # Max score for direct match
                    'match_type': 'clause_reference',
                    'reference': f'{ref_type} {ref_id}'
                })
        return results

    def handle_technical_terminology(self, query: str) -> Optional[List[Dict]]:
        """Handle queries with complex insurance terminology that need precise matching."""
        # Dictionary of complex insurance terms and their patterns
        technical_terms = {
            'deductible': ['deductible', 'excess', 'co-payment'],
            'underwriting': ['underwriting', 'risk assessment', 'policy approval'],
            'actuarial': ['actuarial', 'risk calculation', 'premium calculation'],
            'subrogation': ['subrogation', 'recovery rights', 'claim recovery'],
            'reinsurance': ['reinsurance', 'risk transfer', 'insurance of insurance'],
            'endorsement': ['endorsement', 'policy amendment', 'policy modification'],
            'exclusion': ['exclusion', 'policy limitation', 'coverage limitation'],
            'indemnity': ['indemnity', 'compensation', 'loss reimbursement']
        }
        
        query_lower = query.lower()
        matched_terms = []
        
        # Check if query contains technical terms
        for term_group, variations in technical_terms.items():
            for variation in variations:
                if variation in query_lower:
                    matched_terms.append((term_group, variation))
                    break
        
        if not matched_terms:
            return None
            
        logger.info(f"Handling as technical terminology query. Terms: {[t[0] for t in matched_terms]}")
        
        results = []
        for i, content in enumerate(self.doc_contents):
            score = 0
            found_terms = []
            
            for term_group, variation in matched_terms:
                # Look for the term group or any of its variations in the document
                for var in technical_terms[term_group]:
                    if var in content:
                        score += 1
                        found_terms.append(var)
                        break
            
            if score > 0:
                results.append({
                    'content': self.documents[i]['content'],
                    'metadata': self.documents[i]['metadata'],
                    'score': score / len(matched_terms),  # Normalize by number of terms
                    'match_type': 'technical_terminology',
                    'matched_terms': found_terms
                })
        
        return sorted(results, key=lambda x: x['score'], reverse=True) if results else None

    def delegate(self, query: str) -> Optional[List[Dict]]:
        """
        Delegate the query to the appropriate handler.
        Returns a list of documents if a special case is handled, otherwise None.
        """
        # Order is important: more specific handlers first
        handlers = [
            self.handle_policy_number,
            self.handle_clause_reference, 
            self.handle_date_amount_query,
            self.handle_technical_terminology
        ]
        
        for handler in handlers:
            result = handler(query)
            if result:
                return result
        return None

# --- Test Function ---

def test_special_case_handlers():
    """Test the SpecialCaseHandler with various query types."""
    print("\n🧪 Testing Special Case Handlers...")
    
    documents = [
        {'content': 'Policy BA-MOT-2024-1234 covers your vehicle. See Section 4.1 for details on theft.', 'metadata': {'policy_id': 'BA-MOT-2024-1234'}},
        {'content': 'On 12/05/2023, a payment of Rs. 15,000 was made for policy BA-HEA-2023-5678.', 'metadata': {'policy_id': 'BA-HEA-2023-5678'}},
        {'content': 'Refer to Clause B.2 for information on liability. The total liability is limited to Rs. 10,00,000.', 'metadata': {'policy_id': 'BA-LIF-2022-9101'}},
        {'content': 'The deductible amount for this policy is Rs. 5,000. Underwriting approval required for claims above Rs. 1,00,000.', 'metadata': {'policy_id': 'BA-TEC-2024-0001'}}
    ]
    
    handler = SpecialCaseHandler(documents)
    
    test_cases = [
        ("BA-MOT-2024-1234", "Policy Number Lookup"),
        ("what is the payment on 12/05/2023", "Date Query"),
        ("tell me about clause B.2", "Clause Reference"),
        ("what is the deductible amount for my policy", "Technical Terminology Query"),
        ("what is the coverage for my car", "General Query - Should NOT be handled")
    ]
    
    for query, desc in test_cases:
        print(f"\n📊 Testing Case: {desc}")
        print(f"Query: '{query}'")
        print("-" * 50)
        
        results = handler.delegate(query)
        
        if results:
            print(f"✅ Handled successfully! Match type: {results[0]['match_type']}")
            for res in results:
                print(f"  Score: {res['score']} | Content: {res['content'][:70]}...")
        else:
            print("-> Not handled by any special case handler (as expected for general queries).")
            
    print("\n✅ Special case handler testing complete.")

if __name__ == "__main__":
    test_special_case_handlers()
