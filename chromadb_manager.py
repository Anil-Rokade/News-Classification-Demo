import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Tuple
import os
from config import Config


class ChromaDBManager:
    """Manages ChromaDB for storing and retrieving news article embeddings"""
    
    def __init__(self):
        Config.ensure_directories()
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=Config.CHROMADB_DIR,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Initialize embedding model
        print("📦 Loading embedding model...")
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
        print("✓ Embedding model loaded")
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(
                name=Config.CHROMA_COLLECTION_NAME
            )
            print(f"✓ Loaded existing collection: {Config.CHROMA_COLLECTION_NAME}")
        except:
            self.collection = self.client.create_collection(
                name=Config.CHROMA_COLLECTION_NAME,
                metadata={"description": "News article embeddings for classification"}
            )
            print(f"✓ Created new collection: {Config.CHROMA_COLLECTION_NAME}")
    
    def add_documents(self, texts: List[str], labels: List[str], 
                     metadata_list: List[Dict] = None, batch_size: int = 100):
        """
        Add documents to ChromaDB with their embeddings
        
        Args:
            texts: List of text documents
            labels: List of corresponding labels
            metadata_list: Optional list of metadata dictionaries
            batch_size: Batch size for processing
        """
        print(f"\n📝 Adding {len(texts)} documents to ChromaDB...")
        
        total_docs = len(texts)
        
        for i in range(0, total_docs, batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_labels = labels[i:i + batch_size]
            
            # Generate embeddings
            embeddings = self.embedding_model.encode(
                batch_texts,
                show_progress_bar=True,
                batch_size=32
            ).tolist()
            
            # Prepare metadata
            if metadata_list:
                batch_metadata = metadata_list[i:i + batch_size]
            else:
                batch_metadata = [
                    {'label': label, 'index': i + j}
                    for j, label in enumerate(batch_labels)
                ]
            
            # Generate IDs
            ids = [f"doc_{i + j}" for j in range(len(batch_texts))]
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=batch_texts,
                metadatas=batch_metadata,
                ids=ids
            )
            
            if (i + batch_size) % 1000 == 0 or (i + batch_size) >= total_docs:
                print(f"  ✓ Processed {min(i + batch_size, total_docs)}/{total_docs} documents")
        
        print(f"✓ All documents added to ChromaDB")
    
    def search_similar(self, query_text: str, n_results: int = 5) -> Dict:
        """
        Search for similar documents
        
        Args:
            query_text: Query text to search for
            n_results: Number of results to return
        
        Returns:
            Dictionary with search results
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query_text]).tolist()
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )
        
        return {
            'documents': results['documents'][0] if results['documents'] else [],
            'distances': results['distances'][0] if results['distances'] else [],
            'metadatas': results['metadatas'][0] if results['metadatas'] else [],
            'ids': results['ids'][0] if results['ids'] else []
        }
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection"""
        count = self.collection.count()
        
        return {
            'total_documents': count,
            'collection_name': Config.CHROMA_COLLECTION_NAME,
            'embedding_model': Config.EMBEDDING_MODEL
        }
    
    def enhance_prediction(self, text: str, predicted_label: str, 
                          confidence: float, n_similar: int = 3) -> Dict:
        """
        Enhance prediction with similar documents from ChromaDB
        
        Args:
            text: Input text
            predicted_label: Predicted label
            confidence: Prediction confidence
            n_similar: Number of similar documents to retrieve
        
        Returns:
            Enhanced prediction with similar documents
        """
        # Search for similar documents
        similar_docs = self.search_similar(text, n_results=n_similar)
        
        # Calculate label agreement
        similar_labels = [
            meta.get('label', '') 
            for meta in similar_docs['metadatas']
        ]
        
        label_agreement = sum(
            1 for label in similar_labels if label == predicted_label
        ) / len(similar_labels) if similar_labels else 0
        
        # Adjust confidence based on similarity
        avg_distance = np.mean(similar_docs['distances']) if similar_docs['distances'] else 1.0
        similarity_score = 1 - avg_distance  # Convert distance to similarity
        
        # Enhanced confidence (weighted combination)
        enhanced_confidence = (
            0.7 * confidence + 
            0.2 * label_agreement + 
            0.1 * similarity_score
        )
        
        return {
            'original_confidence': confidence,
            'enhanced_confidence': enhanced_confidence,
            'label_agreement': label_agreement,
            'avg_similarity': similarity_score,
            'similar_documents': [
                {
                    'text': doc[:200] + '...' if len(doc) > 200 else doc,
                    'label': meta.get('label', 'Unknown'),
                    'distance': dist
                }
                for doc, meta, dist in zip(
                    similar_docs['documents'],
                    similar_docs['metadatas'],
                    similar_docs['distances']
                )
            ]
        }
    
    def reset_collection(self):
        """Reset the collection (delete all data)"""
        self.client.delete_collection(Config.CHROMA_COLLECTION_NAME)
        self.collection = self.client.create_collection(
            name=Config.CHROMA_COLLECTION_NAME,
            metadata={"description": "News article embeddings for classification"}
        )
        print("✓ Collection reset")
    
    def populate_from_dataset(self, csv_path: str, max_docs: int = 10000):
        """
        Populate ChromaDB from a CSV dataset
        
        Args:
            csv_path: Path to CSV file
            max_docs: Maximum number of documents to add
        """
        import pandas as pd
        
        print(f"\n📊 Loading dataset from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Limit number of documents
        if len(df) > max_docs:
            df = df.sample(n=max_docs, random_state=42)
            print(f"  Sampled {max_docs} documents")
        
        texts = df['text'].astype(str).tolist()
        labels = df['topic'].astype(str).tolist()
        
        # Add to ChromaDB
        self.add_documents(texts, labels)
        
        # Print stats
        stats = self.get_collection_stats()
        print(f"\n✓ ChromaDB populated with {stats['total_documents']} documents")


# Utility function for vector similarity search
def find_similar_articles(chromadb_manager: ChromaDBManager, 
                         query: str, 
                         top_k: int = 5) -> List[Tuple[str, float, str]]:
    """
    Find similar articles using vector search
    
    Args:
        chromadb_manager: ChromaDB manager instance
        query: Query text
        top_k: Number of results
    
    Returns:
        List of (text, similarity, label) tuples
    """
    results = chromadb_manager.search_similar(query, n_results=top_k)
    
    similar_articles = []
    for doc, dist, meta in zip(
        results['documents'],
        results['distances'],
        results['metadatas']
    ):
        similarity = 1 - dist  # Convert distance to similarity
        label = meta.get('label', 'Unknown')
        similar_articles.append((doc, similarity, label))
    
    return similar_articles