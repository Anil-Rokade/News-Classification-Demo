import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer
from config import Config
import json
import os


class NewsDataset(Dataset):
    """Custom Dataset for News Classification"""
    
    def __init__(self, texts, labels, tokenizer, max_length, is_multilabel=False):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_multilabel = is_multilabel
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # FIXED: Use __call__ instead of encode_plus
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.float if self.is_multilabel else torch.long)
        }


class DataPreprocessor:
    """Handles data loading and preprocessing"""
    
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.tokenizer = DistilBertTokenizer.from_pretrained(Config.MODEL_NAME)
        Config.ensure_directories()
    
    def load_and_prepare_data(self, csv_path):
        """Load dataset and prepare train/val/test splits"""
        print("📊 Loading dataset...")
        
        # Try different separators and encodings
        try:
            df = pd.read_csv(csv_path, sep='\t', encoding='latin-1')
        except:
            try:
                df = pd.read_csv(csv_path, encoding='latin-1')
            except:
                df = pd.read_csv(csv_path)
        
        print(f"  Raw columns: {df.columns.tolist()}")
        
        # Clean column names (remove extra whitespace/tabs)
        df.columns = df.columns.str.strip()
        
        print(f"  Cleaned columns: {df.columns.tolist()}")
        
        # CRITICAL FIX: Only keep the 8 main categories
        valid_topics = ['BUSINESS', 'ENTERTAINMENT', 'HEALTH', 'NATION', 
                       'SCIENCE', 'SPORTS', 'TECHNOLOGY', 'WORLD']
        
        # Clean data - FIX: columns are swapped in this CSV!
        df = df.dropna(subset=['text', 'topic'])
        
        # The CSV has columns swapped: 'text' has categories, 'topic' has article text
        actual_text = df['topic'].astype(str).str.strip()
        actual_topic = df['text'].astype(str).str.strip().str.upper()
        
        # Reassign to correct columns
        df['text'] = actual_text
        df['topic'] = actual_topic
        
        # Filter to only valid topics
        df = df[df['topic'].isin(valid_topics)]
        
        print(f"✓ Loaded {len(df)} articles")
        print(f"✓ Topics: {sorted(df['topic'].unique().tolist())}")
        print(f"\n📊 Topic distribution:")
        print(df['topic'].value_counts().sort_index())
        
        # Encode labels
        labels = self.label_encoder.fit_transform(df['topic'])
        
        # Check label distribution
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        print(f"\n✓ Found {len(unique_labels)} unique classes (should be 8)")
        print(f"  Label distribution: min={label_counts.min()}, max={label_counts.max()}, mean={label_counts.mean():.0f}")
        
        # Split data with stratification
        X_train, X_temp, y_train, y_temp = train_test_split(
            df['text'].values, labels,
            test_size=0.2,
            random_state=Config.RANDOM_STATE,
            stratify=labels
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            random_state=Config.RANDOM_STATE,
            stratify=y_temp
        )
        
        print(f"\n📈 Data splits:")
        print(f"  Train: {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
        print(f"  Test: {len(X_test)} samples")
        
        # Create datasets
        train_dataset = NewsDataset(
            X_train, y_train, self.tokenizer, Config.MAX_LENGTH
        )
        val_dataset = NewsDataset(
            X_val, y_val, self.tokenizer, Config.MAX_LENGTH
        )
        test_dataset = NewsDataset(
            X_test, y_test, self.tokenizer, Config.MAX_LENGTH
        )
        
        # Save label encoder
        self.save_label_encoder()
        
        return train_dataset, val_dataset, test_dataset
    
    def save_label_encoder(self):
        """Save label encoder for later use"""
        label_mapping = {
            'classes': self.label_encoder.classes_.tolist(),
            'num_classes': len(self.label_encoder.classes_)
        }
        
        path = os.path.join(Config.MODELS_DIR, 'label_encoder.json')
        with open(path, 'w') as f:
            json.dump(label_mapping, f, indent=2)
        
        print(f"✓ Label encoder saved to {path}")
    
    @staticmethod
    def load_label_encoder():
        """Load saved label encoder"""
        path = os.path.join(Config.MODELS_DIR, 'label_encoder.json')
        with open(path, 'r') as f:
            label_mapping = json.load(f)
        return label_mapping


def create_multilabel_data(texts, single_labels, similarity_threshold=0.7):
    """
    Create synthetic multi-label data by combining similar articles
    This is for demonstration purposes
    """
    # In production, you'd have actual multi-label annotations
    # For now, we'll create a small synthetic multi-label dataset
    
    multilabel_samples = []
    
    # Group by label
    label_groups = {}
    for text, label in zip(texts[:1000], single_labels[:1000]):  # Use subset
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(text)
    
    # Create multi-label combinations
    labels_list = list(label_groups.keys())
    for i in range(min(100, len(texts))):  # Create 100 multi-label samples
        # Randomly select 2-3 labels
        num_labels = np.random.choice([2, 3], p=[0.7, 0.3])
        selected_labels = np.random.choice(labels_list, size=num_labels, replace=False)
        
        # Combine texts from different categories
        combined_text = " ".join([
            label_groups[label][np.random.randint(len(label_groups[label]))]
            for label in selected_labels
        ])
        
        multilabel_samples.append({
            'text': combined_text,
            'labels': selected_labels.tolist()
        })
    
    return multilabel_samples