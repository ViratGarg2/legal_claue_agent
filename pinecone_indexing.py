#!/usr/bin/env python3
"""
Pinecone Document Indexing Script for Legal Documents
Indexes documents from legal_docs.csv into Pinecone using transformers embeddings
"""

import argparse
import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import logging
from tqdm import tqdm
import json
import dotenv

from config import CLAUSE_INDEX_NAME, LEGAL_DOCS_INDEX_NAME

dotenv.load_dotenv()

# Pinecone and embedding imports
import pinecone
from pinecone import Pinecone, ServerlessSpec

from sentence_transformers import SentenceTransformer


# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PineconeDocumentIndexer:
    def __init__(self, 
                 api_key: str = None, 
                 index_name: str = "legal",
                 model_name: str = "all-MiniLM-L6-v2",
                 dimension: int = 384):
        """
        Initialize the Pinecone Document Indexer
        
        Args:
            api_key: Pinecone API key (will try to get from env if not provided)
            index_name: Name of the Pinecone index
            model_name: SentenceTransformer model name
            dimension: Embedding dimension (384 for all-MiniLM-L6-v2)
        """
        self.index_name = index_name
        self.model_name = model_name
        self.dimension = dimension
        
        # Initialize Pinecone
        self.api_key = api_key or os.getenv('PINECONE_API_KEY')
        if not self.api_key:
            raise ValueError("Pinecone API key not found. Set PINECONE_API_KEY environment variable or pass api_key parameter.")
        
        logger.info("Initializing Pinecone client...")
        try:
            self.pc = Pinecone(api_key=self.api_key)
            logger.info("Pinecone client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone client: {str(e)}")
            raise
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.model_name}")
        self.embedding_model = SentenceTransformer(self.model_name)
        logger.info(f"Embedding model loaded. Dimension: {self.embedding_model.get_sentence_embedding_dimension()}")
        
        # Update dimension based on actual model
        actual_dim = self.embedding_model.get_sentence_embedding_dimension()
        if actual_dim != self.dimension:
            logger.warning(f"Updating dimension from {self.dimension} to {actual_dim}")
            self.dimension = actual_dim
        
        # Initialize or connect to index
        self._setup_index()
    
    def _setup_index(self):
        """Set up Pinecone index"""
        try:
            logger.info("Checking existing indexes...")
            # Check if index exists
            existing_indexes = []
            try:
                index_list = self.pc.list_indexes()
                existing_indexes = [index.name for index in index_list]
                logger.info(f"Found existing indexes: {existing_indexes}")
            except Exception as e:
                logger.warning(f"Could not list indexes: {str(e)}")
                existing_indexes = []
            
            if self.index_name not in existing_indexes:
                logger.info(f"Creating new index: {self.index_name} with dimension {self.dimension}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud='aws',
                        region='us-east-1'
                    )
                )
                logger.info(f"Index {self.index_name} created successfully")
                
                # Wait for index to be ready
                import time
                logger.info("Waiting for index to be ready...")
                time.sleep(10)
            else:
                logger.info(f"Using existing index: {self.index_name}")
            
            # Connect to index with timeout handling
            logger.info(f"Connecting to index: {self.index_name}")
            self.index = self.pc.Index(self.index_name)
            
            # Test connection with a simple describe call
            try:
                stats = self.index.describe_index_stats()
                logger.info(f"Successfully connected to index. Current stats: {stats}")
            except Exception as e:
                logger.warning(f"Could not get index stats (may be normal for new index): {str(e)}")
            
        except Exception as e:
            logger.error(f"Error setting up index: {str(e)}")
            raise
    
    def load_documents(self, csv_path: str) -> pd.DataFrame:
        """Load documents from CSV file"""
        logger.info(f"Loading documents from: {csv_path}")
        
        try:
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} documents")
            logger.info(f"Columns: {list(df.columns)}")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV: {str(e)}")
            raise
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        logger.info(f"Generating embeddings for {len(texts)} texts")
        
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(batch, convert_to_numpy=True)
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)
    
    def prepare_documents_for_indexing(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Prepare documents for Pinecone indexing"""
        logger.info("Preparing documents for indexing...")
        
        documents = []
        texts = []
        
        for idx, row in df.iterrows():
            # Create text for embedding (combine clause_text and clause_type)
            text = f"{row['clause_text']} [Type: {row['clause_type']}]"
            texts.append(text)
            
            # Prepare metadata
            metadata = {
                'clause_text': str(row['clause_text']),
                'clause_type': str(row['clause_type']),
                'source': 'legal_docs',
            }
            
            documents.append({
                'id': f"doc_{idx}",
                'text': text,
                'metadata': metadata
            })
        
        # Generate embeddings
        embeddings = self.generate_embeddings(texts)
        
        # Add embeddings to documents
        for i, doc in enumerate(documents):
            doc['values'] = embeddings[i].tolist()
        
        return documents

    def prepare_clause_library_for_indexing(self, clauses_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare clauses.json for Pinecone indexing"""
        logger.info("Preparing clause library for indexing...")

        documents: List[Dict[str, Any]] = []
        texts: List[str] = []

        doc_id = 0
        for entry in clauses_data:
            contract_type = str(entry.get("contract_type", "")).strip()
            for clause in entry.get("clauses", []):
                clause_title = str(clause.get("clause_title", "")).strip()
                clause_text = str(clause.get("clause_text", "")).strip()

                text = f"{clause_title}. {clause_text} [Contract Type: {contract_type}]"
                texts.append(text)

                metadata = {
                    "clause_title": clause_title,
                    "clause_text": clause_text,
                    "contract_type": contract_type,
                    "source": "clauses_json",
                }

                documents.append({
                    "id": f"clause_{doc_id}",
                    "text": text,
                    "metadata": metadata,
                })
                doc_id += 1

        embeddings = self.generate_embeddings(texts)
        for i, doc in enumerate(documents):
            doc["values"] = embeddings[i].tolist()

        return documents
    
    def index_documents(self, documents: List[Dict[str, Any]], batch_size: int = 50):
        """Index documents in Pinecone"""
        logger.info(f"Indexing {len(documents)} documents in batches of {batch_size}")
        
        try:
            successful_batches = 0
            failed_batches = 0
            
            for i in tqdm(range(0, len(documents), batch_size), desc="Indexing documents"):
                batch = documents[i:i + batch_size]
                
                try:
                    # Prepare vectors for upsert
                    vectors = []
                    for doc in batch:
                        vectors.append({
                            'id': doc['id'],
                            'values': doc['values'],
                            'metadata': doc['metadata']
                        })
                    
                    # Upsert to Pinecone with retry logic
                    retry_count = 0
                    max_retries = 3
                    
                    while retry_count < max_retries:
                        try:
                            self.index.upsert(vectors=vectors, timeout=30)
                            successful_batches += 1
                            break
                        except Exception as batch_error:
                            retry_count += 1
                            if retry_count < max_retries:
                                logger.warning(f"Batch {i//batch_size + 1} failed, retrying ({retry_count}/{max_retries}): {str(batch_error)}")
                                import time
                                time.sleep(2 ** retry_count)  # Exponential backoff
                            else:
                                logger.error(f"Batch {i//batch_size + 1} failed after {max_retries} retries: {str(batch_error)}")
                                failed_batches += 1
                                break
                    
                except Exception as e:
                    logger.error(f"Error preparing batch {i//batch_size + 1}: {str(e)}")
                    failed_batches += 1
            
            logger.info(f"Indexing completed. Successful batches: {successful_batches}, Failed batches: {failed_batches}")
            
            # Get index stats if possible
            try:
                stats = self.index.describe_index_stats()
                logger.info(f"Index stats: {stats}")
            except Exception as e:
                logger.warning(f"Could not retrieve index stats: {str(e)}")
            
        except Exception as e:
            logger.error(f"Error during indexing: {str(e)}")
            raise
    
    def search_documents(self, query: str, top_k: int = 5, filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        logger.info(f"Searching for: '{query}'")
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])[0].tolist()
            
            # Search in Pinecone with timeout
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                filter=filter,
                timeout=30
            )
            
            return results['matches']
        except Exception as e:
            logger.error(f"Error during search: {str(e)}")
            return []

    def index_clause_library(self, json_path: str, batch_size: int = 50):
        """Index clauses.json into Pinecone"""
        logger.info(f"Loading clause library from: {json_path}")
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                clauses_data = json.load(f)

            documents = self.prepare_clause_library_for_indexing(clauses_data)
            self.index_documents(documents, batch_size=batch_size)
            logger.info("Clause library indexing completed successfully!")
        except Exception as e:
            logger.error(f"Error indexing clause library: {str(e)}")
            raise
    
    def run_indexing(self, csv_path: str):
        """Main method to run the complete indexing process"""
        try:
            # Load documents
            df = self.load_documents(csv_path)
            
            # Prepare documents
            documents = self.prepare_documents_for_indexing(df)
            
            # Index documents
            self.index_documents(documents)
            
            logger.info("Document indexing completed successfully!")
            
        except Exception as e:
            logger.error(f"Error in indexing process: {str(e)}")
            raise

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Index legal documents and clause library into Pinecone")
    parser.add_argument("--index-legal-docs", action="store_true", help="Index legal_docs.csv")
    parser.add_argument("--index-clauses", action="store_true", help="Index clauses.json")
    parser.add_argument("--test-query", action="append", default=[], help="Optional query to test the index (repeatable)")
    parser.add_argument("--test-top-k", type=int, default=5, help="Top-K results for test queries")
    args = parser.parse_args()

    csv_path = "/Users/virat_garg/Documents/Research/Agents/legal_assistant/legal_docs.csv"
    clauses_path = "/Users/virat_garg/Documents/Research/Agents/legal_assistant/clauses.json"

    if not args.index_legal_docs and not args.index_clauses:
        args.index_legal_docs = True

    try:
        if args.index_legal_docs:
            indexer = PineconeDocumentIndexer(index_name=LEGAL_DOCS_INDEX_NAME)
            indexer.run_indexing(csv_path)

        if args.index_clauses:
            clause_indexer = PineconeDocumentIndexer(index_name=CLAUSE_INDEX_NAME)
            clause_indexer.index_clause_library(clauses_path)

        if args.test_query:
            test_indexer = PineconeDocumentIndexer(index_name=LEGAL_DOCS_INDEX_NAME)
            logger.info("\n=== Testing Search ===")
            for query in args.test_query:
                results = test_indexer.search_documents(query, top_k=args.test_top_k)
                logger.info(f"\nQuery: '{query}'")
                for i, match in enumerate(results[:args.test_top_k]):
                    logger.info(f"  {i+1}. Score: {match['score']:.4f}")
                    metadata = match.get('metadata', {})
                    clause_type = metadata.get('clause_type', metadata.get('clause_title', 'Unknown'))
                    text_preview = metadata.get('clause_text', '')[:100]
                    logger.info(f"     Type: {clause_type}")
                    logger.info(f"     Text: {text_preview}...")

    except Exception as e:
        logger.error(f"Failed to complete indexing: {str(e)}")

if __name__ == "__main__":
    main()
