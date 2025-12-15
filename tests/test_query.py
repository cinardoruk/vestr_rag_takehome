import pytest
from src.query import generate_response
from langchain_ollama import ChatOllama


def test_generate_response_basic():
    """Test that generate_response returns a string."""
    llm = ChatOllama(model="llama3.2", temperature=0.3)
    query = "What is the capital of France?"
    context = "France is a country in Europe. Paris is the capital city of France."

    result = generate_response(llm, query, context)

    assert isinstance(result, str)
    assert len(result) > 0
