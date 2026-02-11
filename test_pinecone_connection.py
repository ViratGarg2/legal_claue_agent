#!/usr/bin/env python3
"""
Test Pinecone Connection Script
Simple script to verify Pinecone API connectivity before running full indexing
"""

import os
import dotenv
import logging
from pinecone import Pinecone

dotenv.load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_pinecone_connection():
    """Test basic Pinecone connectivity"""
    
    # Check API key
    api_key = os.getenv('PINECONE_API_KEY')
    if not api_key:
        print("❌ PINECONE_API_KEY not found in environment variables")
        print("Please set your Pinecone API key:")
        print("export PINECONE_API_KEY='your-api-key-here'")
        return False
    
    print("✅ Found Pinecone API key")
    
    # Test connection
    try:
        print("🔌 Testing Pinecone connection...")
        pc = Pinecone(api_key=api_key)
        
        # List indexes to test connectivity
        indexes = pc.list_indexes()
        print(f"✅ Connection successful!")
        print(f"📊 Found {len(indexes)} existing indexes:")
        
        for idx in indexes:
            print(f"   - {idx.name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Connection failed: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check your API key is correct")
        print("2. Verify internet connection")
        print("3. Check Pinecone service status")
        return False

def test_embedding_model():
    """Test sentence transformer model loading"""
    try:
        print("🤖 Testing embedding model...")
        from sentence_transformers import SentenceTransformer
        
        model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Test encoding
        test_text = "This is a test sentence"
        embedding = model.encode([test_text])
        
        print(f"✅ Embedding model loaded successfully")
        print(f"📐 Embedding dimension: {len(embedding[0])}")
        
        return True, len(embedding[0])
        
    except Exception as e:
        print(f"❌ Embedding model failed: {str(e)}")
        return False, None

if __name__ == "__main__":
    print("🧪 Running Pinecone Connection Tests\n")
    
    # Test Pinecone connection
    pinecone_ok = test_pinecone_connection()
    print()
    
    # Test embedding model
    embedding_ok, dim = test_embedding_model()
    print()
    
    if pinecone_ok and embedding_ok:
        print("🎉 All tests passed! Ready to run indexing.")
        print(f"💡 Use dimension={dim} in your indexing script")
    else:
        print("❌ Some tests failed. Please fix issues before running indexing.")