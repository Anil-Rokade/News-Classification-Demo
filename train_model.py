#!/usr/bin/env python3
"""
Train the DistilBERT classifier on news dataset
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from utils import DataPreprocessor, ModelTrainer, ChromaDBManager
import torch
import json


def train_multiclass_model(csv_path):
    """Train multi-class classification model"""

    print("=" * 70)
    print("🎯 TRAINING MULTI-CLASS CLASSIFICATION MODEL")
    print("=" * 70)

    # Initialize preprocessor
    preprocessor = DataPreprocessor()

    # Load and prepare data
    train_dataset, val_dataset, test_dataset = preprocessor.load_and_prepare_data(csv_path)

    # Initialize trainer
    num_classes = len(Config.LABELS)
    trainer = ModelTrainer(num_classes=num_classes, is_multilabel=False)

    # Train model
    train_losses, val_losses, val_accuracies = trainer.train(
        train_dataset,
        val_dataset,
        num_epochs=Config.NUM_EPOCHS,
        batch_size=Config.BATCH_SIZE
    )

    # Evaluate on test set
    label_names = Config.LABELS
    results = trainer.evaluate(test_dataset, label_names)

    # Save results
    results_dict = {
        "test_accuracy": float(results["accuracy"]),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "best_val_accuracy": float(trainer.best_val_accuracy)
    }

    results_path = Path(Config.MODELS_DIR) / "multiclass_results.json"
    with open(results_path, "w") as f:
        json.dump(results_dict, f, indent=2)

    print(f"\n✓ Results saved to {results_path}")

    return trainer, results


def populate_chromadb(csv_path):
    """Populate ChromaDB with news articles"""

    print("\n" + "=" * 70)
    print("🗄️  POPULATING CHROMADB")
    print("=" * 70)

    chromadb_manager = ChromaDBManager()

    stats = chromadb_manager.get_collection_stats()

    if stats["total_documents"] > 0:
        print(f"\n⚠️  Collection already has {stats['total_documents']} documents")
        response = input("Do you want to reset and repopulate? (yes/no): ")

        if response.lower() == "yes":
            chromadb_manager.reset_collection()
        else:
            print("Skipping ChromaDB population")
            return chromadb_manager

    chromadb_manager.populate_from_dataset(csv_path, max_docs=10000)

    return chromadb_manager


def main():
    """Main training pipeline"""

    print("\n" + "🚀 " * 20)
    print("NEWS CLASSIFIER TRAINING PIPELINE")
    print("🚀 " * 20 + "\n")

    # Ensure directories exist
    Config.ensure_directories()

    # ✅ CORRECT DATASET PATH (portable)
    BASE_DIR = Path(__file__).resolve().parent
    csv_path = BASE_DIR / "data" / "news_dataset.csv"

    if not csv_path.exists():
        print(f"❌ Dataset not found at {csv_path}")
        print("Please ensure the dataset is available")
        return

    print(f"📁 Using dataset: {csv_path}")
    print(f"🖥️  Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    print(f"📊 Number of classes: {len(Config.LABELS)}")
    print(f"🏷️  Labels: {', '.join(Config.LABELS)}")

    # Train multi-class model
    try:
        trainer, results = train_multiclass_model(str(csv_path))
        print("\n✅ Multi-class model training completed!")
        print(f"   Test Accuracy: {results['accuracy']:.4f}")
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        return

    # Populate ChromaDB
    try:
        chromadb_manager = populate_chromadb(str(csv_path))
        stats = chromadb_manager.get_collection_stats()
        print(f"\n✅ ChromaDB populated with {stats['total_documents']} documents")
    except Exception as e:
        print(f"\n⚠️  Warning: ChromaDB population failed: {str(e)}")

    print("\n" + "=" * 70)
    print("🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Run the Flask app: python app.py")
    print("2. Upload a PDF to classify news articles")
    print("3. Get predictions with confidence scores!")


if __name__ == "__main__":
    main()
