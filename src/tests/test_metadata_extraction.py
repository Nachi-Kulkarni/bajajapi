"""
Test script for insurance metadata extraction and validation
"""

from src.rag_system.pipeline.metadata_extractor import InsuranceMetadataExtractor
from src.rag_system.metadata.metadata_schema import MetadataValidator, InsuranceMetadataSchema

# Sample markdown content
sample_content = """
# Policy Information
## Policy Details
- Type: Health
- Coverage: ₹500,000
- Effective Date: 01-01-2024
- Expiration Date: 01-01-2025

## Geographic Applicability
- Region: India

## Customer Segments
- Eligible: Senior Citizen

## Financial Information
- Max Coverage: ₹500,000
- Min Coverage: ₹100,000
"""

# Initialize extractor and validator
extractor = InsuranceMetadataExtractor()
validator = MetadataValidator()

# Extract metadata
extracted_metadata = extractor.extract_metadata(sample_content)

# Validate metadata
try:
    validated_metadata = validator.validate_metadata(extracted_metadata)
    print("✅ Metadata extraction and validation successful!")
    print("Extracted Metadata:")
    print(f"Policy Type: {validated_metadata.policy_type}")
    print(f"Max Coverage: {validated_metadata.max_coverage}")
    print(f"Effective Date: {validated_metadata.effective_date}")
    print(f"Region: {validated_metadata.region}")
    print(f"Customer Segment: {validated_metadata.customer_segment}")
except Exception as e:
    print(f"❌ Validation failed: {e}")
