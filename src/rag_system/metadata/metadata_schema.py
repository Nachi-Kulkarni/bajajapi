"""
Metadata Schema and Validation for Insurance Documents
Defines the structure and validation rules for document metadata
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from enum import Enum

class PolicyType(str, Enum):
    """Enumeration of insurance policy types"""
    HEALTH = "health"
    AUTO = "auto"
    LIFE = "life"
    HOME = "home"
    TRAVEL = "travel"
    UNKNOWN = "unknown"

class CustomerSegment(str, Enum):
    """Customer segment types"""
    INDIVIDUAL = "individual"
    FAMILY = "family"
    SENIOR_CITIZEN = "senior_citizen"
    CORPORATE = "corporate"
    UNKNOWN = "unknown"

class Region(str, Enum):
    """Geographic regions"""
    INDIA = "india"
    USA = "usa"
    GLOBAL = "global"
    UNKNOWN = "unknown"

class InsuranceMetadataSchema(BaseModel):
    """Pydantic schema for insurance document metadata"""
    
    # Document identification
    document_id: str
    filename: str
    source: str = "parsed_pdf"
    language: str = "en"
    
    # Policy information
    policy_type: PolicyType = PolicyType.UNKNOWN
    policy_number: Optional[str] = None
    
    # Coverage information
    coverage_info: Dict[str, Any] = Field(default_factory=dict)
    max_coverage: Optional[float] = None
    min_coverage: Optional[float] = None
    
    # Dates
    effective_date: Optional[str] = None
    expiration_date: Optional[str] = None
    processing_date: datetime = Field(default_factory=datetime.now)
    
    # Geographic and customer info
    region: Region = Region.UNKNOWN
    customer_segment: CustomerSegment = CustomerSegment.UNKNOWN
    
    # Document structure
    page_count: Optional[int] = None
    table_count: Optional[int] = 0
    image_count: Optional[int] = 0
    chunk_count: Optional[int] = 0
    
    # Processing metadata
    parser_info: Dict[str, str] = Field(default_factory=dict)
    file_size: Optional[int] = None
    processing_time: Optional[float] = None
    
    # Content quality metrics
    text_quality_score: Optional[float] = None
    extraction_confidence: Optional[float] = None
    
    # Additional metadata
    tags: List[str] = Field(default_factory=list)
    custom_fields: Dict[str, Any] = Field(default_factory=dict)
    
    @field_validator('policy_type', mode='before')
    @classmethod
    def validate_policy_type(cls, v):
        if isinstance(v, str):
            try:
                return PolicyType(v.lower())
            except ValueError:
                return PolicyType.UNKNOWN
        return v
    
    @field_validator('region', mode='before')
    @classmethod
    def validate_region(cls, v):
        if isinstance(v, str):
            try:
                return Region(v.lower())
            except ValueError:
                return Region.UNKNOWN
        return v
    
    @field_validator('customer_segment', mode='before')
    @classmethod
    def validate_customer_segment(cls, v):
        if isinstance(v, str):
            try:
                return CustomerSegment(v.lower())
            except ValueError:
                return CustomerSegment.UNKNOWN
        return v

class MetadataValidator:
    """Validates and normalizes metadata"""
    
    def __init__(self):
        self.required_fields = ['document_id', 'filename', 'policy_type']
        self.numeric_fields = ['max_coverage', 'min_coverage', 'file_size', 'page_count']
        self.date_fields = ['effective_date', 'expiration_date']
    
    def validate_metadata(self, metadata: Dict[str, Any]) -> InsuranceMetadataSchema:
        """
        Validate and normalize metadata using Pydantic schema
        
        Args:
            metadata: Raw metadata dictionary
            
        Returns:
            Validated InsuranceMetadataSchema instance
        """
        try:
            # Normalize the metadata
            normalized = self._normalize_metadata(metadata)
            
            # Create and validate schema
            validated_metadata = InsuranceMetadataSchema(**normalized)
            
            return validated_metadata
            
        except Exception as e:
            raise ValueError(f"Metadata validation failed: {str(e)}")
    
    def _normalize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize metadata values with robust validation"""
        normalized = metadata.copy()
        
        # Normalize numeric fields with edge case handling
        for field in self.numeric_fields:
            if field in normalized and normalized[field] is not None:
                try:
                    value = float(normalized[field])
                    # Validate coverage amounts
                    if field in ['max_coverage', 'min_coverage']:
                        if value < 0:
                            normalized[field] = None  # Invalid negative coverage
                        elif value > 1e12:  # Unreasonably high coverage
                            normalized[field] = None
                        else:
                            normalized[field] = value
                    # Validate file size
                    elif field == 'file_size':
                        if value < 0:
                            normalized[field] = None
                        else:
                            normalized[field] = int(value)
                    # Validate page count
                    elif field == 'page_count':
                        if value < 0 or value > 10000:  # Reasonable page limit
                            normalized[field] = None
                        else:
                            normalized[field] = int(value)
                    else:
                        normalized[field] = value
                except (ValueError, TypeError, OverflowError):
                    normalized[field] = None
        
        # Normalize date fields with enhanced validation
        for field in self.date_fields:
            if field in normalized and normalized[field]:
                normalized_date = self._normalize_date(normalized[field])
                if normalized_date:
                    # Additional date validation
                    try:
                        date_obj = datetime.strptime(normalized_date, "%Y-%m-%d")
                        # Ensure effective date is before expiration date
                        if field == 'effective_date':
                            normalized[field] = normalized_date
                        elif field == 'expiration_date':
                            if 'effective_date' in normalized and normalized['effective_date']:
                                effective = datetime.strptime(normalized['effective_date'], "%Y-%m-%d")
                                if date_obj <= effective:
                                    normalized[field] = None  # Invalid: expiration before effective
                                else:
                                    normalized[field] = normalized_date
                            else:
                                normalized[field] = normalized_date
                    except ValueError:
                        normalized[field] = None
                else:
                    normalized[field] = None
        
        # Normalize policy type with validation
        if 'policy_type' in normalized:
            policy_type = str(normalized['policy_type']).lower().strip()
            # Map common variations
            policy_mappings = {
                'medical': 'health',
                'hospitalization': 'health',
                'vehicle': 'auto',
                'car': 'auto',
                'motor': 'auto',
                'property': 'home',
                'house': 'home',
                'dwelling': 'home',
                'trip': 'travel',
                'journey': 'travel'
            }
            normalized['policy_type'] = policy_mappings.get(policy_type, policy_type)
        
        # Add default values for missing required fields
        if 'document_id' not in normalized:
            normalized['document_id'] = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Validate coverage consistency
        if 'max_coverage' in normalized and 'min_coverage' in normalized:
            if (normalized['max_coverage'] is not None and 
                normalized['min_coverage'] is not None and
                normalized['min_coverage'] > normalized['max_coverage']):
                # Swap if min > max
                normalized['max_coverage'], normalized['min_coverage'] = \
                    normalized['min_coverage'], normalized['max_coverage']
        
        return normalized
    
    def _normalize_date(self, date_value: Any) -> Optional[str]:
        """Normalize date to standard format with robust handling"""
        if not date_value:
            return None
            
        if isinstance(date_value, datetime):
            return date_value.strftime("%Y-%m-%d")
        
        if isinstance(date_value, str):
            # Clean the date string
            date_str = date_value.strip().replace(',', '').replace('.', '')
            
            # Extended date formats with ambiguity resolution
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
                # Additional formats
                "%Y%m%d", "%d%m%Y", "%m%d%Y"
            ]
            
            # Try parsing with each format
            for fmt in date_formats:
                try:
                    parsed_date = datetime.strptime(date_str, fmt)
                    # Validate reasonable date range (1900-2100)
                    if 1900 <= parsed_date.year <= 2100:
                        return parsed_date.strftime("%Y-%m-%d")
                except ValueError:
                    continue
            
            # Try fuzzy date parsing for ambiguous formats
            try:
                from dateutil import parser
                parsed_date = parser.parse(date_str, fuzzy=True)
                if 1900 <= parsed_date.year <= 2100:
                    return parsed_date.strftime("%Y-%m-%d")
            except (ImportError, ValueError, TypeError):
                pass
        
        return None

class MetadataFilter:
    """Provides filtering capabilities for metadata"""
    
    def __init__(self):
        pass
    
    def create_filter_query(self, 
                          policy_types: Optional[List[PolicyType]] = None,
                          date_range: Optional[tuple] = None,
                          coverage_range: Optional[tuple] = None,
                          regions: Optional[List[Region]] = None,
                          customer_segments: Optional[List[CustomerSegment]] = None,
                          tags: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Create a filter query for metadata-based search
        
        Args:
            policy_types: List of policy types to filter by
            date_range: Tuple of (start_date, end_date) strings
            coverage_range: Tuple of (min_coverage, max_coverage) floats
            regions: List of regions to filter by
            customer_segments: List of customer segments to filter by
            tags: List of tags to filter by
            
        Returns:
            Filter query dictionary
        """
        filter_query = {}
        
        if policy_types:
            filter_query['policy_type'] = [pt.value if hasattr(pt, 'value') else str(pt) for pt in policy_types]
        
        if date_range:
            filter_query['date_range'] = {
                'start': date_range[0],
                'end': date_range[1]
            }
        
        if coverage_range:
            filter_query['coverage_range'] = {
                'min': coverage_range[0],
                'max': coverage_range[1]
            }
        
        if regions:
            filter_query['region'] = [r.value if hasattr(r, 'value') else str(r) for r in regions]
        
        if customer_segments:
            filter_query['customer_segment'] = [cs.value if hasattr(cs, 'value') else str(cs) for cs in customer_segments]
        
        if tags:
            filter_query['tags'] = tags
        
        return filter_query
    
    def match_metadata(self, metadata: InsuranceMetadataSchema, 
                      filter_query: Dict[str, Any]) -> bool:
        """
        Check if metadata matches the filter query
        
        Args:
            metadata: Metadata to check
            filter_query: Filter criteria
            
        Returns:
            True if metadata matches all filter criteria
        """
        # Check policy type
        if 'policy_type' in filter_query:
            policy_type_value = metadata.policy_type.value if hasattr(metadata.policy_type, 'value') else str(metadata.policy_type)
            if policy_type_value not in filter_query['policy_type']:
                return False
        
        # Check date range
        if 'date_range' in filter_query:
            if not self._check_date_range(metadata, filter_query['date_range']):
                return False
        
        # Check coverage range
        if 'coverage_range' in filter_query:
            if not self._check_coverage_range(metadata, filter_query['coverage_range']):
                return False
        
        # Check region
        if 'region' in filter_query:
            region_value = metadata.region.value if hasattr(metadata.region, 'value') else str(metadata.region)
            if region_value not in filter_query['region']:
                return False
        
        # Check customer segment
        if 'customer_segment' in filter_query:
            customer_segment_value = metadata.customer_segment.value if hasattr(metadata.customer_segment, 'value') else str(metadata.customer_segment)
            if customer_segment_value not in filter_query['customer_segment']:
                return False
        
        # Check tags
        if 'tags' in filter_query:
            if not any(tag in metadata.tags for tag in filter_query['tags']):
                return False
        
        return True
    
    def _check_date_range(self, metadata: InsuranceMetadataSchema, 
                         date_range: Dict[str, str]) -> bool:
        """Check if metadata falls within date range"""
        try:
            start_date_str = date_range.get('start')
            end_date_str = date_range.get('end')
            
            if not start_date_str and not end_date_str:
                return True
            
            # Check effective date
            if metadata.effective_date:
                effective_date = datetime.strptime(metadata.effective_date, "%Y-%m-%d")
                
                if start_date_str:
                    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
                    if effective_date < start_date:
                        return False
                
                if end_date_str:
                    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
                    if effective_date > end_date:
                        return False
            
            # Check expiration date
            if metadata.expiration_date:
                expiration_date = datetime.strptime(metadata.expiration_date, "%Y-%m-%d")
                
                if start_date_str:
                    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
                    if expiration_date < start_date:
                        return False
                
                if end_date_str:
                    end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
                    if expiration_date > end_date:
                        return False
            
            return True
            
        except (ValueError, TypeError):
            # If date parsing fails, don't filter out the document
            return True
    
    def _check_coverage_range(self, metadata: InsuranceMetadataSchema, 
                            coverage_range: Dict[str, float]) -> bool:
        """Check if metadata falls within coverage range"""
        if metadata.max_coverage is None:
            return True
        
        min_cov = coverage_range.get('min', 0)
        max_cov = coverage_range.get('max', float('inf'))
        
        return min_cov <= metadata.max_coverage <= max_cov


# Example usage
if __name__ == "__main__":
    # Test the metadata schema
    sample_metadata = {
        "document_id": "test_doc_001",
        "filename": "health_policy.md",
        "policy_type": "health",
        "max_coverage": 500000.0,
        "region": "india",
        "page_count": 25,
        "tags": ["premium", "family"]
    }
    
    validator = MetadataValidator()
    try:
        validated = validator.validate_metadata(sample_metadata)
        print("✅ Metadata validation successful!")
        print(f"Policy Type: {validated.policy_type}")
        print(f"Coverage: {validated.max_coverage}")
        print(f"Region: {validated.region}")
    except Exception as e:
        print(f"❌ Validation failed: {e}")
    
    # Test filtering
    filter_obj = MetadataFilter()
    filter_query = filter_obj.create_filter_query(
        policy_types=[PolicyType.HEALTH],
        coverage_range=(100000, 1000000)
    )
    print(f"\n🔍 Filter Query: {filter_query}")
