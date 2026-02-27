#!/usr/bin/env python3
"""
Test script for News Classifier
Run this after training to verify the system works
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import PDFProcessor, AdaptiveClassifier, ChromaDBManager
from transformers import DistilBertTokenizer
import torch


def test_pdf_processing():
    """Test PDF processing utilities"""
    print("\n" + "="*70)
    print("TEST 1: PDF Processing")
    print("="*70)
    
    # Test text cleaning
    raw_text = "This   is  a    test\n\nwith   extra    spaces   !!!"
    clean_text = PDFProcessor.clean_text(raw_text)
    
    print(f"Raw text: {repr(raw_text)}")
    print(f"Clean text: {repr(clean_text)}")
    
    assert len(clean_text) < len(raw_text), "Text cleaning failed"
    print("✓ Text cleaning works")
    
    # Test structure detection
    test_article = """
    Technology News Today
    
    Apple announces new iPhone with advanced AI features. The device includes
    improved camera and longer battery life.
    
    In other news, Microsoft releases new Windows update with security patches.
    """
    
    structure = PDFProcessor.detect_structure(test_article)
    print(f"\nStructure analysis:")
    print(f"  Type: {structure['suggested_type']}")
    print(f"  Sections: {structure['num_sections']}")
    print(f"  Reason: {structure['reason']}")
    print("✓ Structure detection works")


def test_model_loading():
    """Test model loading"""
    print("\n" + "="*70)
    print("TEST 2: Model Loading")
    print("="*70)
    
    model_path = os.path.join(Config.MODELS_DIR, 'best_model_multiclass.pt')
    
    if not os.path.exists(model_path):
        print("❌ Model not found. Please train first: python train_model.py")
        return False
    
    try:
        classifier = AdaptiveClassifier()
        classifier.load_models(model_path)
        print("✓ Model loaded successfully")
        return True
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False


def test_classification():
    """Test classification"""
    print("\n" + "="*70)
    print("TEST 3: Classification")
    print("="*70)
    
    # Load model
    model_path = os.path.join(Config.MODELS_DIR, 'best_model_multiclass.pt')
    
    if not os.path.exists(model_path):
        print("❌ Skipping: Model not trained")
        return
    
    classifier = AdaptiveClassifier()
    classifier.load_models(model_path)
    tokenizer = DistilBertTokenizer.from_pretrained(Config.MODEL_NAME)
    
    # Test articles
    test_cases = [
        {
            'text': "Apple announces new iPhone with revolutionary AI chip and improved camera technology.",
            'expected': 'TECHNOLOGY'
        },
        {
            'text': "Lakers defeat Warriors in overtime thriller, LeBron James scores 45 points.",
            'expected': 'SPORTS'
        },
        {
            'text': "Stock market reaches all-time high as tech companies report strong earnings.",
            'expected': 'BUSINESS'
        },
        {
            'text': "New study shows coffee may reduce risk of heart disease.",
            'expected': 'HEALTH'
        }
    ]
    
    correct = 0
    total = len(test_cases)
    
    for i, case in enumerate(test_cases, 1):
        result = classifier.predict(case['text'], tokenizer)
        
        from utils.data_preprocessing import DataPreprocessor
        label_mapping = DataPreprocessor.load_label_encoder()
        classes = label_mapping['classes']
        
        probs = result['probabilities'][0]
        predicted_idx = probs.argmax()
        predicted_label = classes[predicted_idx]
        confidence = probs[predicted_idx]
        
        print(f"\nTest {i}:")
        print(f"  Text: {case['text'][:60]}...")
        print(f"  Expected: {case['expected']}")
        print(f"  Predicted: {predicted_label} ({confidence*100:.2f}%)")
        
        if predicted_label == case['expected']:
            print("  ✓ Correct!")
            correct += 1
        else:
            print("  ✗ Incorrect")
    
    accuracy = correct / total
    print(f"\n{'='*70}")
    print(f"Test Accuracy: {correct}/{total} ({accuracy*100:.2f}%)")
    print(f"{'='*70}")


def test_chromadb():
    """Test ChromaDB"""
    print("\n" + "="*70)
    print("TEST 4: ChromaDB")
    print("="*70)
    
    try:
        chromadb_manager = ChromaDBManager()
        stats = chromadb_manager.get_collection_stats()
        
        print(f"Collection: {stats['collection_name']}")
        print(f"Documents: {stats['total_documents']}")
        print(f"Embedding Model: {stats['embedding_model']}")
        
        if stats['total_documents'] > 0:
            # Test similarity search
            query = "technology innovation artificial intelligence"
            results = chromadb_manager.search_similar(query, n_results=3)
            
            print(f"\nSimilarity search for: '{query}'")
            for i, (doc, dist, meta) in enumerate(zip(
                results['documents'],
                results['distances'],
                results['metadatas']
            ), 1):
                print(f"\n  Result {i}:")
                print(f"    Label: {meta.get('label', 'Unknown')}")
                print(f"    Distance: {dist:.4f}")
                print(f"    Text: {doc[:100]}...")
            
            print("\n✓ ChromaDB works")
        else:
            print("⚠️  ChromaDB is empty. Populate with: python train_model.py")
    
    except Exception as e:
        print(f"❌ ChromaDB test failed: {e}")


def main():
    """Run all tests"""
    print("\n" + "🧪 "*20)
    print("NEWS CLASSIFIER - SYSTEM TESTS")
    print("🧪 "*20)
    
    Config.ensure_directories()
    
    # Run tests
    test_pdf_processing()
    
    if test_model_loading():
        test_classification()
    
    test_chromadb()
    
    print("\n" + "="*70)
    print("✅ ALL TESTS COMPLETED")
    print("="*70)
    print("\nIf all tests passed, your system is ready to use!")
    print("Start the Flask app with: python app.py")


if __name__ == "__main__":
    main()