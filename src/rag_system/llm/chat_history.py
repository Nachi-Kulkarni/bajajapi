"""
Chat History Management
Provides a simple and effective way to manage conversation history for the RAG chatbot.
"""

from collections import deque
from typing import List, Dict, Tuple

class ChatHistoryManager:
    """
    Manages conversation history, including adding messages and formatting for the LLM.
    """
    
    def __init__(self, max_history_tokens: int = 2048, max_turns: int = 10):
        """
        Initialize the chat history manager.

        Args:
            max_history_tokens (int): Maximum number of tokens to preserve in the history.
            max_turns (int): Maximum number of conversation turns (user + model) to keep.
        """
        self.history = deque(maxlen=max_turns * 2) # Store user and model messages
        self.max_history_tokens = max_history_tokens

    def add_message(self, role: str, content: str):
        """
        Add a new message to the history.

        Args:
            role (str): The role of the speaker ('user' or 'model').
            content (str): The message content.
        """
        if role not in ['user', 'model']:
            raise ValueError("Role must be either 'user' or 'model'")
        
        self.history.append({'role': role, 'content': content})

    def get_formatted_history(self) -> str:
        """
        Get the chat history formatted as a string, respecting token limits.

        Returns:
            str: A formatted string of the chat history.
        """
        if not self.history:
            return "No history available."

        formatted_history = ""
        current_tokens = 0
        
        # Iterate from the most recent messages backwards
        for message in reversed(self.history):
            message_str = f"{message['role'].capitalize()}: {message['content']}\n"
            message_tokens = len(message_str.split()) # Simple token estimation
            
            if current_tokens + message_tokens > self.max_history_tokens:
                break # Stop if adding the next message exceeds the token limit
            
            formatted_history = message_str + formatted_history
            current_tokens += message_tokens
            
        return formatted_history.strip()

    def clear(self):
        """Clear the entire chat history."""
        self.history.clear()

# --- Test Function ---

def test_chat_history_manager():
    """Test the ChatHistoryManager functionality."""
    print("\n🧪 Testing Chat History Manager...")
    
    # Initialize with a small token limit for testing
    history_manager = ChatHistoryManager(max_history_tokens=50)
    
    # Add some messages
    history_manager.add_message('user', 'What is a policy premium?')
    history_manager.add_message('model', 'A policy premium is the amount you pay for your insurance policy.')
    history_manager.add_message('user', 'And what is a deductible?')
    history_manager.add_message('model', 'A deductible is the amount you pay out of pocket before the insurance company pays a claim.')
    
    # Check formatted history
    formatted_history = history_manager.get_formatted_history()
    print("\n📊 Full Formatted History (within token limit):")
    print(formatted_history)
    assert 'policy premium' in formatted_history
    assert 'deductible' in formatted_history

    # Add more messages to exceed the token limit
    history_manager.add_message('user', 'What about subrogation? This is a longer message to test token trimming.')
    history_manager.add_message('model', 'Subrogation allows your insurer to recover the amount of a claim payment from a third party that caused the loss.')
    
    # Check trimmed history
    trimmed_history = history_manager.get_formatted_history()
    print("\n📊 Trimmed Formatted History (respecting token limit):")
    print(trimmed_history)
    assert 'subrogation' in trimmed_history  # Most recent message should be present
    assert 'policy premium' not in trimmed_history # Oldest message should be trimmed
    
    # Clear history
    history_manager.clear()
    assert not history_manager.history
    print("\n✅ Chat history cleared successfully.")
    
    print("\n✅ Chat History Manager test completed.")

if __name__ == "__main__":
    test_chat_history_manager()

