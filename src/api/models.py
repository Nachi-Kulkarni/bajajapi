"""Pydantic models for FastAPI request/response handling"""

from pydantic import BaseModel, HttpUrl, Field, field_validator, ConfigDict
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
from urllib.parse import urlparse

class MetadataFilters(BaseModel):
    """Metadata filters for enhanced retrieval"""
    policy_types: Optional[List[str]] = Field(
        None,
        description="Filter by policy types (e.g., health, auto, life)",
        json_schema_extra={"example": ["health", "auto"]}
    )
    date_range: Optional[Dict[str, str]] = Field(
        None,
        description="Filter by date range with 'start' and 'end' keys (YYYY-MM-DD format)",
        json_schema_extra={"example": {"start": "2023-01-01", "end": "2024-12-31"}}
    )
    coverage_range: Optional[Dict[str, float]] = Field(
        None,
        description="Filter by coverage amount range with 'min' and 'max' keys",
        json_schema_extra={"example": {"min": 100000, "max": 1000000}}
    )
    regions: Optional[List[str]] = Field(
        None,
        description="Filter by regions",
        json_schema_extra={"example": ["Mumbai", "Delhi", "Bangalore"]}
    )
    customer_segments: Optional[List[str]] = Field(
        None,
        description="Filter by customer segments",
        json_schema_extra={"example": ["individual", "family", "corporate"]}
    )
    tags: Optional[List[str]] = Field(
        None,
        description="Filter by tags",
        json_schema_extra={"example": ["premium", "basic", "comprehensive"]}
    )

class HackRXRequest(BaseModel):
    """Request model for /hackrx/run endpoint"""
    documents: str = Field(
        ..., 
        description="URL to the PDF document to process (supports HTTP, HTTPS, and file:// URLs)",
        json_schema_extra={"example": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D"}
    )
    
    @field_validator('documents')
    @classmethod
    def validate_document_url(cls, v):
        """Validate that the URL is either HTTP/HTTPS or file:// scheme"""
        if isinstance(v, str):
            parsed = urlparse(v)
            if parsed.scheme not in ['http', 'https', 'file']:
                raise ValueError('URL must use http, https, or file scheme')
            if parsed.scheme == 'file':
                if not parsed.path:
                    raise ValueError('File URLs must include a valid path')
                # Convert relative paths to absolute paths
                import os
                if not os.path.isabs(parsed.path):
                    # Handle relative paths by making them absolute
                    abs_path = os.path.abspath(parsed.path)
                    return f"file://{abs_path}"
            return v
        raise ValueError('Document URL must be a string')
    questions: List[str] = Field(
        ..., 
        description="List of questions to answer based on the document",
        min_length=1,
        max_length=50,
        examples=[
            "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
            "What is the waiting period for pre-existing diseases (PED) to be covered?"
        ]
    )
    metadata_filters: Optional[MetadataFilters] = Field(
        None,
        description="Optional metadata filters for enhanced retrieval"
    )
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
                "questions": [
                    "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
                    "What is the waiting period for pre-existing diseases (PED) to be covered?",
                    "Does this policy cover maternity expenses, and what are the conditions?"
                ]
            }
        }
    )

class HackRXResponse(BaseModel):
    """Response model for /hackrx/run endpoint"""
    answers: List[str] = Field(
        ..., 
        description="List of answers corresponding to the input questions"
    )
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answers": [
                    "A grace period of thirty days is provided for premium payment after the due date to renew or continue the policy without losing continuity benefits.",
                    "There is a waiting period of thirty-six (36) months of continuous coverage from the first policy inception for pre-existing diseases and their direct complications to be covered.",
                    "Yes, the policy covers maternity expenses, including childbirth and lawful medical termination of pregnancy. To be eligible, the female insured person must have been continuously covered for at least 24 months."
                ]
            }
        }
    )

class DetailedHackRXResponse(BaseModel):
    """Detailed response model with additional metadata and vectorization info"""
    answers: List[str] = Field(..., description="List of answers")
    confidence_scores: Optional[List[float]] = Field(None, description="Confidence scores for each answer")
    processing_time: Optional[float] = Field(None, description="Total processing time in seconds")
    document_metadata: Optional[Dict[str, Any]] = Field(None, description="Metadata about the processed document")
    citations: Optional[List[Dict[str, Any]]] = Field(None, description="Source citations for answers")
    vectorization_stats: Optional[Dict[str, Any]] = Field(None, description="Document vectorization statistics")
    vector_db_stats: Optional[Dict[str, Any]] = Field(None, description="Vector database statistics")
    query_understanding_data: Optional[List[Dict[str, Any]]] = Field(None, description="Query understanding metadata")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Summary metadata for the response")
    timestamp: Optional[str] = Field(None, description="Response timestamp in ISO format")

class HealthCheckResponse(BaseModel):
    """Health check response model"""
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Current timestamp in ISO format")
    version: str = Field(..., description="API version")
    components: Dict[str, str] = Field(..., description="Component status")

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    timestamp: str = Field(..., description="Error timestamp in ISO format")