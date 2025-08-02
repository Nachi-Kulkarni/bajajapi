"""
Insurance-Specific Metadata Extractor
Extracts detailed metadata from insurance document content.
"""

import re
from typing import Dict, Any
from datetime import datetime

class InsuranceMetadataExtractor:
    """
    Extracts detailed insurance metadata from document content
    """
    
    def __init__(self):
        self.policy_type_patterns = {
            'health': r'(?i)(health|medical|hospitalization|illness|disease|treatment)',
            'auto': r'(?i)(auto|vehicle|car|motor|driving|accident)',
            'life': r'(?i)(life|death|mortality|beneficiary|nominee)',
            'home': r'(?i)(home|property|house|dwelling|contents)',
            'travel': r'(?i)(travel|trip|journey|destination|abroad)'
        }

    def extract_metadata(self, content: str) -> Dict[str, Any]:
        metadata = {}
        metadata['policy_type'] = self._detect_policy_type(content)
        metadata.update(self._extract_financial_info(content))
        metadata['dates'] = self._extract_dates(content)
        metadata.update(self._extract_geographic_info(content))
        metadata.update(self._extract_customer_segments(content))
        return metadata

    def _detect_policy_type(self, content: str) -> str:
        """Detect insurance policy type from content."""
        content_lower = content.lower()
        
        scores = {}
        for policy_type, pattern in self.policy_type_patterns.items():
            matches = len(re.findall(pattern, content_lower))
            scores[policy_type] = matches
        
        if scores and max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return 'unknown'

    def _extract_financial_info(self, content: str) -> Dict[str, Any]:
        """Extract financial info with enhanced validation and edge case handling"""
        financial_info = {}
        
        # Enhanced currency patterns with better context
        currency_patterns = [
            # Indian Rupees
            r'₹\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'Rs\.?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'INR\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'Rupees?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            # US Dollars
            r'\$\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'USD\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'Dollars?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            # Generic amounts with context
            r'(?:coverage|amount|sum|premium|limit)\s*:?\s*[₹$]?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            r'(?:up\s+to|maximum|max|minimum|min)\s*[₹$]?\s*(\d+(?:,\d+)*(?:\.\d+)?)',
            # Lakh and Crore notation
            r'(\d+(?:\.\d+)?)\s*(?:lakh|lakhs)',
            r'(\d+(?:\.\d+)?)\s*(?:crore|crores)'
        ]
        
        amounts = []
        for pattern in currency_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            for match in matches:
                try:
                    # Handle string match
                    amount_str = match.replace(',', '').strip()
                    amount = float(amount_str)
                    
                    # Convert lakh/crore to actual numbers
                    if 'lakh' in pattern.lower():
                        amount *= 100000  # 1 lakh = 100,000
                    elif 'crore' in pattern.lower():
                        amount *= 10000000  # 1 crore = 10,000,000
                    
                    # Validate amount range (reasonable insurance coverage)
                    if 1000 <= amount <= 1e12:  # Between 1K and 1 trillion
                        amounts.append(amount)
                        
                except (ValueError, TypeError):
                    continue

        if amounts:
            # Remove outliers (amounts that are too different from the median)
            amounts.sort()
            if len(amounts) > 2:
                # Remove extreme outliers
                q1 = amounts[len(amounts)//4]
                q3 = amounts[3*len(amounts)//4]
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                amounts = [a for a in amounts if lower_bound <= a <= upper_bound]
            
            if amounts:
                financial_info['max_coverage'] = max(amounts)
                financial_info['min_coverage'] = min(amounts)
                
                # Add additional financial metadata
                if len(amounts) > 1:
                    financial_info['coverage_range'] = max(amounts) - min(amounts)
                financial_info['coverage_count'] = len(amounts)

        return financial_info

    def _extract_dates(self, content: str) -> Dict[str, str]:
        date_patterns = [
            r'\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b',
            r'\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b',
            r'\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b'
        ]
        
        dates_found = []
        for pattern in date_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            dates_found.extend(matches)

        # Return the earliest and latest dates found if any
        if dates_found:
            date_objs = []
            for date_str in dates_found:
                parsed_date = self._parse_date_flexible(date_str)
                if parsed_date:
                    date_objs.append(parsed_date)
            
            if date_objs:
                sorted_dates = sorted(date_objs)
                return {
                    'effective_date': sorted_dates[0].strftime("%Y-%m-%d"),
                    'expiration_date': sorted_dates[-1].strftime("%Y-%m-%d")
                }

        return {}
    
    def _parse_date_flexible(self, date_str: str) -> datetime:
        """Parse date string with enhanced format support and validation"""
        if not date_str or not isinstance(date_str, str):
            return None
            
        # Clean the date string
        cleaned_date = date_str.strip().replace(',', '').replace('.', '')
        
        # Extended date formats
        date_formats = [
            # ISO formats (preferred)
            "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
            # European formats (day first)
            "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y",
            "%d %m %Y", "%d-%m-%y", "%d/%m/%y",
            # US formats (month first)
            "%m-%d-%Y", "%m/%d/%Y", "%m.%d.%Y",
            "%m %d %Y", "%m-%d-%y", "%m/%d/%y",
            # Text formats
            "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y",
            "%d-%B-%Y", "%d-%b-%Y", "%B-%d-%Y", "%b-%d-%Y",
            "%d/%B/%Y", "%d/%b/%Y", "%B/%d/%Y", "%b/%d/%Y",
            # Compact formats
            "%Y%m%d", "%d%m%Y", "%m%d%Y"
        ]
        
        for fmt in date_formats:
            try:
                parsed_date = datetime.strptime(cleaned_date, fmt)
                # Validate reasonable date range
                if 1900 <= parsed_date.year <= 2100:
                    return parsed_date
            except ValueError:
                continue
        
        # Try fuzzy parsing as fallback
        try:
            from dateutil import parser
            parsed_date = parser.parse(cleaned_date, fuzzy=True)
            if 1900 <= parsed_date.year <= 2100:
                return parsed_date
        except (ImportError, ValueError, TypeError):
            pass
        
        return None

    def _extract_geographic_info(self, content: str) -> Dict[str, str]:
        """Extract geographic applicability info."""
        geographic_patterns = {
            'india': r'\b(india|indian subcontinent)\b',
            'usa': r'\b(usa|united states|america)\b'
        }
        
        geo_info = {}
        for region, pattern in geographic_patterns.items():
            if re.search(pattern, content, re.IGNORECASE):
                geo_info['region'] = region

        return geo_info

    def _extract_customer_segments(self, content: str) -> Dict[str, Any]:
        """Identify customer segments from content."""
        segments = {}
        segments['senior_citizen'] = bool(re.search(r'\bsenior citizen\b', content, re.IGNORECASE))
        segments['family_plan'] = bool(re.search(r'\bfamily plan\b', content, re.IGNORECASE))
        return segments

