"""
FILE 2: EMBEDDING CREATOR (On-Demand Version)
Purpose: Create embeddings ONLY when needed for a specific user
"""

import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from typing import Dict, List


class EmbeddingCreator:
    """Creates embeddings on-demand for specific users only"""
    
    def __init__(self):
        """Initialize the embedding model and vector database"""
        print("🔧 Initializing Embedding Creator (On-Demand Mode)...")
        
        # Load the embedding model
        print("   Loading embedding model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Setup vector database
        print("   Setting up vector database...")
        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True
        ))
        
        # Create/reset the collection
        try:
            self.client.delete_collection("transaction_patterns")
        except:
            pass
        
        self.collection = self.client.create_collection(
            name="transaction_patterns",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Track which users have been embedded
        self.embedded_users = set()
        
        print("✅ On-Demand Embedding Creator ready!\n")
    
    def transaction_to_text(self, row: pd.Series) -> str:
        """Convert a transaction row to text"""
        text = (
            f"User {row['first']} made a purchase at {row['merchant']} "
            f"in category {row['category']} for ${row['amt']:.2f} "
            f"on {row['trans_date_trans_time']} in {row['city']}, {row['state']}"
        )
        return text
    
    def embed_user_if_needed(self, cc_num: str, user_name: str, df: pd.DataFrame):
        """
        Create embeddings for a user ONLY if not already done
        
        Args:
            cc_num: Credit card number (used as unique identifier)
            user_name: User's name
            df: DataFrame with user's transactions
        """
        # Check if already embedded
        if cc_num in self.embedded_users:
            print(f"   ✅ User {user_name} already embedded (using cache)")
            return
        
        print(f"   🔄 Creating embeddings for {user_name} ({len(df)} transactions)...")
        
        documents = []
        metadatas = []
        ids = []
        
        # Process each transaction
        for idx, row in df.iterrows():
            text = self.transaction_to_text(row)
            documents.append(text)
            
            metadata = {
                'user': user_name,
                'cc_num': str(row['cc_num']),
                'merchant': row['merchant'],
                'category': row['category'],
                'amount': float(row['amt']),
                'date': row['trans_date_trans_time'],
                'city': row['city'],
                'state': row['state']
            }
            metadatas.append(metadata)
            ids.append(f"{cc_num}_transaction_{idx}")
        
        # Add to vector database
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        # Mark as embedded
        self.embedded_users.add(cc_num)
        print(f"   ✅ Embedded {len(documents)} transactions for {user_name}")
    
    def search_similar_transactions(self, 
                                    query_text: str, 
                                    cc_num: str = None, 
                                    n_results: int = 5) -> Dict:
        """
        Search for similar transactions
        
        Args:
            query_text: Description of transaction
            cc_num: Credit card number to filter
            n_results: Number of results
            
        Returns:
            Search results
        """
        where_filter = {'cc_num': str(cc_num)} if cc_num else None
        
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_filter
        )
        
        return results
    
    def get_stats(self):
        """Get database statistics"""
        return {
            'total_embeddings': self.collection.count(),
            'users_embedded': len(self.embedded_users)
        }