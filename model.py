import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertConfig
from config import Config


class DistilBERTClassifier(nn.Module):
    """
    DistilBERT-based classifier that can handle both multi-class 
    and multi-label classification
    """
    
    def __init__(self, num_classes, is_multilabel=False, dropout=0.3):
        super(DistilBERTClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.is_multilabel = is_multilabel
        
        # Load pre-trained DistilBERT
        self.distilbert = DistilBertModel.from_pretrained(Config.MODEL_NAME)
        
        # Freeze early layers for faster training
        for param in self.distilbert.embeddings.parameters():
            param.requires_grad = False
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.distilbert.config.hidden_size, num_classes)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize the weights of the classifier layer"""
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask):
        """
        Forward pass
        
        Args:
            input_ids: Tensor of token ids
            attention_mask: Tensor of attention masks
        
        Returns:
            logits: Model predictions
        """
        # Get DistilBERT outputs
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation (first token)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout
        pooled_output = self.dropout(pooled_output)
        
        # Get logits
        logits = self.classifier(pooled_output)
        
        return logits
    
    def predict(self, input_ids, attention_mask, threshold=None):
        """
        Make predictions with confidence scores
        
        Args:
            input_ids: Tensor of token ids
            attention_mask: Tensor of attention masks
            threshold: Threshold for multi-label classification
        
        Returns:
            predictions: Predicted classes
            confidences: Confidence scores
        """
        self.eval()
        
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask)
            
            if self.is_multilabel:
                # Multi-label: apply sigmoid
                probs = torch.sigmoid(logits)
                
                if threshold is None:
                    threshold = Config.MULTILABEL_THRESHOLD
                
                predictions = (probs > threshold).int()
                confidences = probs
            else:
                # Multi-class: apply softmax
                probs = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(probs, dim=-1)
                confidences = torch.max(probs, dim=-1)[0]
        
        return predictions, confidences, probs


class AdaptiveClassifier:
    """
    Wrapper that can use either multi-class or multi-label model
    based on input characteristics
    """
    
    def __init__(self):
        self.multiclass_model = None
        self.multilabel_model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_models(self, multiclass_path, multilabel_path=None):
        """Load trained models"""
        # Load multi-class model
        checkpoint = torch.load(multiclass_path, map_location=self.device)
        num_classes = checkpoint.get('num_classes', len(Config.LABELS))
        
        self.multiclass_model = DistilBERTClassifier(
            num_classes=num_classes,
            is_multilabel=False
        )
        self.multiclass_model.load_state_dict(checkpoint['model_state_dict'])
        self.multiclass_model.to(self.device)
        self.multiclass_model.eval()
        
        print(f"✓ Multi-class model loaded from {multiclass_path}")
        
        # Load multi-label model if available
        if multilabel_path and os.path.exists(multilabel_path):
            checkpoint = torch.load(multilabel_path, map_location=self.device)
            self.multilabel_model = DistilBERTClassifier(
                num_classes=num_classes,
                is_multilabel=True
            )
            self.multilabel_model.load_state_dict(checkpoint['model_state_dict'])
            self.multilabel_model.to(self.device)
            self.multilabel_model.eval()
            print(f"✓ Multi-label model loaded from {multilabel_path}")
    
    def detect_classification_type(self, text):
        """
        Detect if text should use multi-class or multi-label classification
        Based on text characteristics
        """
        # Simple heuristic: longer texts or texts with multiple topics
        # might need multi-label classification
        
        words = text.split()
        
        # Check for multiple topic indicators
        topic_indicators = [
            'also', 'moreover', 'additionally', 'furthermore',
            'in other news', 'separately', 'meanwhile'
        ]
        
        indicator_count = sum(1 for indicator in topic_indicators if indicator in text.lower())
        
        # Decision logic
        is_multilabel = (
            len(words) > 200 or  # Long text
            indicator_count >= 2  # Multiple topic indicators
        )
        
        return is_multilabel
    
    def predict(self, text, tokenizer, force_type=None):
        """
        Predict using appropriate model
        
        Args:
            text: Input text
            tokenizer: DistilBERT tokenizer
            force_type: 'multiclass' or 'multilabel' to force a specific model
        
        Returns:
            predictions: Dictionary with results
        """
        # Determine which model to use
        if force_type == 'multilabel' and self.multilabel_model:
            model = self.multilabel_model
            is_multilabel = True
        elif force_type == 'multiclass':
            model = self.multiclass_model
            is_multilabel = False
        else:
            # Auto-detect
            is_multilabel = self.detect_classification_type(text)
            model = self.multilabel_model if (is_multilabel and self.multilabel_model) else self.multiclass_model
        
        # Tokenize
        encoding = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=Config.MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Get predictions
        predictions, confidences, probs = model.predict(input_ids, attention_mask)
        
        return {
            'is_multilabel': is_multilabel,
            'predictions': predictions.cpu().numpy(),
            'confidences': confidences.cpu().numpy() if confidences.dim() > 0 else confidences.cpu().item(),
            'probabilities': probs.cpu().numpy()
        }


import os