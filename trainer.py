import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os
import json
from config import Config
from utils.model import DistilBERTClassifier


class ModelTrainer:
    """Handles model training and evaluation"""
    
    def __init__(self, num_classes, is_multilabel=False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        self.num_classes = num_classes
        self.is_multilabel = is_multilabel
        
        # Initialize model
        self.model = DistilBERTClassifier(
            num_classes=num_classes,
            is_multilabel=is_multilabel
        )
        self.model.to(self.device)
        
        # Loss function
        if is_multilabel:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Training metrics
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        self.best_val_accuracy = 0.0
    
    def train(self, train_dataset, val_dataset, num_epochs=None, batch_size=None):
        """Train the model"""
        
        if num_epochs is None:
            num_epochs = Config.NUM_EPOCHS
        if batch_size is None:
            batch_size = Config.BATCH_SIZE
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2
        )
        
        # Optimizer and scheduler
        optimizer = AdamW(
            self.model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=0.01
        )
        
        total_steps = len(train_loader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        print(f"\n🚀 Starting training for {num_epochs} epochs...")
        print(f"   Total training steps: {total_steps}")
        
        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")
            
            # Training phase
            train_loss = self._train_epoch(train_loader, optimizer, scheduler)
            self.train_losses.append(train_loss)
            
            # Validation phase
            val_loss, val_accuracy, val_f1 = self._validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            # Print metrics
            print(f"\n📊 Epoch {epoch + 1} Results:")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"   Val Loss: {val_loss:.4f}")
            print(f"   Val Accuracy: {val_accuracy:.4f}")
            print(f"   Val F1 Score: {val_f1:.4f}")
            
            # Save best model
            if val_accuracy > self.best_val_accuracy:
                self.best_val_accuracy = val_accuracy
                self.save_model(epoch, val_accuracy, is_best=True)
                print(f"   ✓ New best model saved! (Accuracy: {val_accuracy:.4f})")
        
        print(f"\n{'='*60}")
        print(f"🎉 Training completed!")
        print(f"   Best validation accuracy: {self.best_val_accuracy:.4f}")
        print(f"{'='*60}")
        
        return self.train_losses, self.val_losses, self.val_accuracies
    
    def _train_epoch(self, train_loader, optimizer, scheduler):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = self.model(input_ids, attention_mask)
            
            # Calculate loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(train_loader)
    
    def _validate(self, val_loader):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # Get predictions
                if self.is_multilabel:
                    probs = torch.sigmoid(logits)
                    preds = (probs > Config.MULTILABEL_THRESHOLD).int()
                else:
                    preds = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        
        if self.is_multilabel:
            # Multi-label metrics
            accuracy = accuracy_score(all_labels, all_predictions)
            f1 = f1_score(all_labels, all_predictions, average='weighted')
        else:
            # Multi-class metrics
            accuracy = accuracy_score(all_labels, all_predictions)
            f1 = f1_score(all_labels, all_predictions, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def evaluate(self, test_dataset, label_names):
        """Detailed evaluation on test set"""
        print("\n📈 Evaluating on test set...")
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False
        )
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                logits = self.model(input_ids, attention_mask)
                
                if self.is_multilabel:
                    probs = torch.sigmoid(logits)
                    preds = (probs > Config.MULTILABEL_THRESHOLD).int()
                else:
                    probs = torch.softmax(logits, dim=-1)
                    preds = torch.argmax(probs, dim=-1)
                
                all_predictions.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        
        if not self.is_multilabel:
            # Multi-class report
            report = classification_report(
                all_labels,
                all_predictions,
                target_names=label_names,
                digits=4
            )
            print("\n" + report)
        
        print(f"\n✓ Test Accuracy: {accuracy:.4f}")
        
        return {
            'accuracy': accuracy,
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probs
        }
    
    def save_model(self, epoch, accuracy, is_best=False):
        """Save model checkpoint"""
        Config.ensure_directories()
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'accuracy': accuracy,
            'num_classes': self.num_classes,
            'is_multilabel': self.is_multilabel,
            'config': {
                'model_name': Config.MODEL_NAME,
                'max_length': Config.MAX_LENGTH,
                'labels': Config.LABELS
            }
        }
        
        if is_best:
            filename = 'best_model_multiclass.pt' if not self.is_multilabel else 'best_model_multilabel.pt'
        else:
            filename = f'checkpoint_epoch_{epoch}.pt'
        
        path = os.path.join(Config.MODELS_DIR, filename)
        torch.save(checkpoint, path)
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies
        }
        
        history_path = os.path.join(Config.MODELS_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)