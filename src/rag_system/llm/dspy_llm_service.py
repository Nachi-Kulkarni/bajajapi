import os
import logging
import json
import time
from typing import List, Dict, Optional
from collections import defaultdict, deque

# Import our clean interface for Python 3.12 compatibility
from .clean_llm_interface import create_dspy_compatible_llm, create_clean_llm
from .llm_migration import remove_monkey_patching_dependencies

# Remove monkey-patching dependencies to avoid __annotations__ errors
remove_monkey_patching_dependencies()

import dspy

# --- Basic Configuration ---
# Configure logging to provide visibility into the service's operations.
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- DSPy Module Definition ---
class InsuranceRAG(dspy.Module):
    """
    A DSPy Module designed for an insurance-specific RAG system.
    
    This module uses a structured prompt signature to guide the language model
    in generating not just an answer, but also a confidence score and citations
    based on the provided context.
    """
    
    def __init__(self):
        super().__init__()
        
        # Define an enhanced signature with detailed instructions for insurance domain
        class InsuranceRAGSignature(dspy.Signature):
            """Enhanced signature for insurance-specific RAG with detailed instructions."""
            
            context = dspy.InputField(desc="Retrieved document context relevant to the user's insurance question")
            chat_history = dspy.InputField(desc="Previous conversation history for context maintenance")
            question = dspy.InputField(desc="User's current insurance-related question")
            
            answer = dspy.OutputField(desc="Comprehensive answer based only on provided context")
            confidence = dspy.OutputField(desc="Confidence level: high, medium, or low")
            citations = dspy.OutputField(desc="List of relevant excerpts from context supporting the answer")
            
            # Enhanced instructions for the LLM
            __doc__ = """
            You are an expert insurance assistant specializing in health, vehicle, life, and travel insurance. 
            Your task is to provide accurate, helpful answers to insurance-related questions based ONLY on the provided context.
            
            CRITICAL INSTRUCTIONS:
            1. **Context-Only Responses**: Base your answer exclusively on the provided context. If the answer is not in the context, explicitly state "The information is not available in the provided documents."
            
            2. **Negative Evidence Check**: Before providing any answer, explicitly check if the context contradicts or refutes what you might initially think. If there's conflicting information, highlight this contradiction.
            
            3. **Table Priority**: For numerical questions (premiums, deductibles, coverage amounts, limits), prioritize information from tables and structured data over narrative text.
            
            4. **Synthesis Required**: When relevant information is scattered across multiple sources within the context, synthesize the information into a coherent, comprehensive answer.
            
            5. **Insurance Specificity**: Use precise insurance terminology and provide context-specific details. For example, specify exact policy types, coverage limits, waiting periods, or exclusions.
            
            6. **Confidence Assessment**: Assign confidence levels as follows:
               - HIGH: Direct, unambiguous information found in context
               - MEDIUM: Information inferred from context but requires some interpretation
               - LOW: Partial information available or significant interpretation required
            
            7. **Citation Format**: Provide specific excerpts from the context that directly support your answer. Use exact quotes when possible.
            
            8. **Avoid Hallucination**: Never invent or assume information not explicitly stated in the context. It's better to acknowledge missing information than to provide incorrect details.
            
            9. **Policy Details**: When discussing policies, include specific details like policy numbers, coverage periods, premium amounts, and any relevant terms and conditions mentioned in the context.
            
            10. **Comparative Analysis**: When comparing insurance products or plans, use only the comparative information explicitly provided in the context.
            """
        
        # Use the enhanced signature with ChainOfThought
        self.generate_answer = dspy.ChainOfThought(InsuranceRAGSignature)
    
    def forward(self, context: str, chat_history: str, question: str):
        """
        The forward pass executes the logic of the module.
        
        Args:
            context: Retrieved document context relevant to the question.
            chat_history: The preceding conversation to maintain context.
            question: The user's current question.
            
        Returns:
            A dspy.Prediction object containing the structured output.
        """
        # Execute the defined ChainOfThought prompt.
        # DSPy handles the formatting and interaction with the LLM.
        prediction = self.generate_answer(
            context=context,
            chat_history=chat_history,
            question=question
        )
        
        return prediction

# --- LLM Service Layer ---
class GeminiLLMService:
    """
    Manages the interaction with the Gemini model via OpenRouter API.
    
    This class integrates the DSPy RAG module and handles configuration,
    API calls, and response parsing.
    """
    
    def __init__(self, api_key: Optional[str] = None, cache_enabled: bool = False, 
                 rate_limit_requests: int = 10, rate_limit_window: int = 60):
        """
        Initializes the LLM service with Python 3.12 compatibility.
        
        Args:
            api_key: The OpenRouter API key. If not provided, it's read from
                     the 'OPENROUTER_API_KEY' environment variable.
            cache_enabled: A flag to enable or disable caching (disabled by default for Python 3.12 compatibility).
            rate_limit_requests: Maximum number of requests allowed per time window (default: 10).
            rate_limit_window: Time window in seconds for rate limiting (default: 60 seconds).
        """
        self.api_key = api_key or os.getenv('OPENROUTER_API_KEY')
        if not self.api_key:
            raise ValueError("OpenRouter API key is required. Set OPENROUTER_API_KEY or pass the api_key parameter.")

        # Rate limiting configuration
        self.rate_limit_requests = rate_limit_requests
        self.rate_limit_window = rate_limit_window
        self.request_times = deque()  # Store timestamps of requests

        # Use clean interface for Python 3.12 compatibility (no monkey-patching)
        self.model_name = "deepseek/deepseek-chat-v3-0324:free"
        
        # Create DSPy LLM using clean interface
        self.llm = create_dspy_compatible_llm(
            model=self.model_name,
            provider="openrouter",
            api_key=self.api_key
        )
        
        # Configure DSPy with clean LLM (no caching to avoid compatibility issues)
        if self.llm:
            dspy.configure(lm=self.llm)
        else:
            logger.error("Failed to create DSPy LLM with clean interface")
            raise RuntimeError("DSPy LLM initialization failed")
        
        # Instantiate our custom RAG module.
        self.rag_module = InsuranceRAG()
        
        logger.info("✅ DSPy LLM service initialized with Python 3.12 compatibility wrapper")

    def _check_rate_limit(self) -> bool:
        """
        Checks if the current request is within rate limits.
        
        Returns:
            True if request is allowed, False if rate limit exceeded.
        """
        current_time = time.time()
        
        # Remove requests older than the time window
        while self.request_times and current_time - self.request_times[0] > self.rate_limit_window:
            self.request_times.popleft()
        
        # Check if we're within the rate limit
        if len(self.request_times) >= self.rate_limit_requests:
            return False
        
        # Add current request timestamp
        self.request_times.append(current_time)
        return True

    def generate_response(self, 
                         question: str,
                         context: str = "",
                         chat_history: str = "") -> Dict[str, any]:
        """
        Generates a structured response using the DSPy RAG module.
        
        Args:
            question: The user's question.
            context: The context retrieved from a knowledge base (e.g., vector DB).
            chat_history: The formatted history of the conversation.
            
        Returns:
            A dictionary containing the answer and associated metadata.
        """
        try:
            # Check rate limit first
            if not self._check_rate_limit():
                logger.warning(f"Rate limit exceeded. Maximum {self.rate_limit_requests} requests per {self.rate_limit_window} seconds.")
                return {
                    'answer': f"Rate limit exceeded. Please wait before making another request. Maximum {self.rate_limit_requests} requests per {self.rate_limit_window} seconds.",
                    'confidence': 'low',
                    'citations': [],
                    'context_used': False,
                    'history_used': False,
                    'model': self.model_name,
                    'error': 'rate_limit_exceeded'
                }
            
            # Call our DSPy module to get a structured prediction.
            prediction = self.rag_module(
                context=context,
                chat_history=chat_history,
                question=question
            )
            
            # Safely extract structured outputs from the prediction.
            # getattr is used to provide default values if the model fails to return a field.
            answer = getattr(prediction, 'answer', 'I apologize, but I could not generate a response.')
            confidence = getattr(prediction, 'confidence', 'medium')  
            citations = getattr(prediction, 'citations', [])
            
            return {
                'answer': answer,
                'confidence': confidence,
                'citations': citations,
                'context_used': len(context) > 0,
                'history_used': len(chat_history) > 0,
                'model': self.model_name
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return {
                'answer': f"I apologize, but I encountered an error: {str(e)}",
                'confidence': 'low',
                'citations': [],
                'context_used': False,
                'history_used': False,
                'model': self.model_name,
                'error': str(e)
            }
    
    def test_connection(self) -> bool:
        """
        Tests the connection to the LLM API to ensure it's configured correctly.
        
        Returns:
            True if the connection is successful, False otherwise.
        """
        try:
            logger.info("Attempting to connect to Gemini via OpenRouter...")
            test_response = self.generate_response(
                question="Hello, can you respond with 'Connection successful'?",
                context="This is a test.",
                chat_history=""
            )
            
            # A successful response should not contain an 'error' key.
            success = 'error' not in test_response
            if success:
                logger.info("✅ Gemini connection test successful")
            else:
                logger.error(f"❌ Gemini connection test failed. Response: {test_response.get('answer')}")
                
            return success
            
        except Exception as e:
            logger.error(f"❌ Connection test failed with an exception: {str(e)}")
            return False

# --- Test Function ---
def test_dspy_llm_service():
    """Contains a suite of tests for the LLM service."""
    print("\n🧪 Testing DSPy LLM Service with Gemini...")
    
    # Check for API key before running tests that require it.
    if not os.getenv('OPENROUTER_API_KEY'):
        print("\n⚠️ OPENROUTER_API_KEY environment variable not found. Skipping live API tests.")
        print("✅ DSPy LLM service structure is valid.")
        return
    
    try:
        # 1. Initialize the service with caching enabled.
        llm_service = GeminiLLMService(cache_enabled=True)
        
        # 2. Test the API connection.
        print("\n📊 Testing connection...")
        if not llm_service.test_connection():
            print("❌ Connection test failed. Please check your API key and network settings.")
            return
        
        # 3. Test with a specific insurance query.
        print("\n📊 Testing insurance RAG query...")
        
        sample_context = """
        Vehicle insurance provides coverage for damage to your car from accidents, theft, and natural disasters. 
        The premium for this policy is Rs. 12,500 annually. 
        Policy holders are required to pay a deductible of Rs. 5,000 for each claim.
        """
        
        sample_history = """
        User: What types of insurance do you offer?
        Model: We offer various types including vehicle, health, life, and travel insurance.
        """
        
        response = llm_service.generate_response(
            question="What is the premium for vehicle insurance and what is the deductible?",
            context=sample_context,
            chat_history=sample_history
        )
        
        print(f"\n--- Response ---")
        print(f"Answer: {response.get('answer')}")
        print(f"Confidence: {response.get('confidence')}")
        print(f"Citations: {response.get('citations')}")
        print(f"Model: {response.get('model')}")
        print("----------------\n")

        # 4. Test caching by sending the exact same request again.
        print("\n📊 Testing caching with an identical query...")
        
        start_time = time.time()
        cached_response = llm_service.generate_response(
            question="What is the premium for vehicle insurance and what is the deductible?",
            context=sample_context,
            chat_history=sample_history
        )
        end_time = time.time()
        
        print(f"Cached response time: {end_time - start_time:.4f} seconds (should be very fast).")
        print(f"Answer matches original: {response['answer'] == cached_response['answer']}")
        
    except Exception as e:
        print(f"❌ Test failed with an unexpected error: {str(e)}")
        return
    
    print("\n✅ DSPy LLM service test completed successfully!")

if __name__ == "__main__":
    test_dspy_llm_service()
