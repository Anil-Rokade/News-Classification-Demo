#!/usr/bin/env python3
"""
Flask application for News Classification
"""

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
import json
import torch
from transformers import DistilBertTokenizer

from config import Config
from utils import (
    AdaptiveClassifier, 
    ChromaDBManager, 
    PDFProcessor,
    DataPreprocessor
)

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = Config.SECRET_KEY
app.config['UPLOAD_FOLDER'] = Config.UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = Config.MAX_CONTENT_LENGTH

# Ensure directories exist
Config.ensure_directories()

# Global variables for models
classifier = None
tokenizer = None
chromadb_manager = None
label_mapping = None


def initialize_models():
    """Initialize models and ChromaDB"""
    global classifier, tokenizer, chromadb_manager, label_mapping
    
    print("🔄 Initializing models...")
    
    # Load tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(Config.MODEL_NAME)
    print("✓ Tokenizer loaded")
    
    # Load label mapping
    try:
        label_mapping = DataPreprocessor.load_label_encoder()
        print(f"✓ Label mapping loaded: {label_mapping['classes']}")
    except Exception as e:
        print(f"⚠️  Could not load label mapping: {e}")
        label_mapping = {'classes': Config.LABELS, 'num_classes': len(Config.LABELS)}
    
    # Load classifier
    try:
        classifier = AdaptiveClassifier()
        multiclass_path = os.path.join(Config.MODELS_DIR, 'best_model_multiclass.pt')
        multilabel_path = os.path.join(Config.MODELS_DIR, 'best_model_multilabel.pt')
        
        if os.path.exists(multiclass_path):
            classifier.load_models(multiclass_path, multilabel_path)
            print("✓ Classifier loaded")
        else:
            print("⚠️  No trained model found. Please run train_model.py first")
            classifier = None
    except Exception as e:
        print(f"⚠️  Error loading classifier: {e}")
        classifier = None
    
    # Initialize ChromaDB
    try:
        chromadb_manager = ChromaDBManager()
        stats = chromadb_manager.get_collection_stats()
        print(f"✓ ChromaDB loaded with {stats['total_documents']} documents")
    except Exception as e:
        print(f"⚠️  Error initializing ChromaDB: {e}")
        chromadb_manager = None
    
    print("✅ Initialization complete!\n")


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': classifier is not None,
        'chromadb_loaded': chromadb_manager is not None,
        'labels': label_mapping['classes'] if label_mapping else []
    })


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle PDF upload and classification"""
    
    # Check if model is loaded
    if classifier is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    # Check if file is in request
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No file uploaded'
        }), 400
    
    file = request.files['file']
    
    # Check if file is selected
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'No file selected'
        }), 400
    
    # Check file type
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': 'Only PDF files are allowed'
        }), 400
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Validate PDF
        validation = PDFProcessor.validate_pdf(filepath)
        if not validation['valid']:
            os.remove(filepath)
            return jsonify({
                'success': False,
                'error': f"Invalid PDF: {', '.join(validation['errors'])}"
            }), 400
        
        # Extract text
        text = PDFProcessor.extract_text_from_pdf(filepath)
        
        if not text or len(text) < 50:
            os.remove(filepath)
            return jsonify({
                'success': False,
                'error': 'Could not extract sufficient text from PDF'
            }), 400
        
        # Detect structure
        structure = PDFProcessor.detect_structure(text)
        
        # Extract metadata
        metadata = PDFProcessor.extract_metadata(text)
        
        # Classify
        results = classify_text(text, structure)
        
        # Clean up
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'results': results,
            'metadata': metadata,
            'structure': {
                'type': structure['suggested_type'],
                'reason': structure['reason'],
                'num_sections': structure['num_sections']
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


def classify_text(text, structure):
    """Classify text and return results"""
    
    # Determine classification type
    is_multilabel = structure['suggested_type'] == 'multilabel'
    
    # Get predictions
    prediction_result = classifier.predict(
        text,
        tokenizer,
        force_type='multilabel' if is_multilabel else 'multiclass'
    )
    
    # Process results
    classes = label_mapping['classes']
    probabilities = prediction_result['probabilities'][0]
    
    if prediction_result['is_multilabel']:
        # Multi-label results
        predictions = prediction_result['predictions'][0]
        
        predicted_labels = []
        for idx, (pred, prob) in enumerate(zip(predictions, probabilities)):
            if pred == 1 or prob > Config.MIN_CONFIDENCE:
                predicted_labels.append({
                    'label': classes[idx],
                    'confidence': float(prob),
                    'percentage': f"{float(prob) * 100:.2f}%"
                })
        
        # Sort by confidence
        predicted_labels.sort(key=lambda x: x['confidence'], reverse=True)
        
        # If no predictions meet threshold, show top prediction
        if not predicted_labels:
            top_idx = probabilities.argmax()
            predicted_labels = [{
                'label': classes[top_idx],
                'confidence': float(probabilities[top_idx]),
                'percentage': f"{float(probabilities[top_idx]) * 100:.2f}%"
            }]
    else:
        # Multi-class results
        top_idx = probabilities.argmax()
        
        predicted_labels = [{
            'label': classes[top_idx],
            'confidence': float(probabilities[top_idx]),
            'percentage': f"{float(probabilities[top_idx]) * 100:.2f}%",
            'is_primary': True
        }]
    
    # Get all class probabilities
    all_probabilities = [
        {
            'label': classes[idx],
            'confidence': float(prob),
            'percentage': f"{float(prob) * 100:.2f}%"
        }
        for idx, prob in enumerate(probabilities)
    ]
    all_probabilities.sort(key=lambda x: x['confidence'], reverse=True)
    
    # Enhance with ChromaDB if available
    enhanced_info = None
    if chromadb_manager and predicted_labels:
        primary_label = predicted_labels[0]['label']
        primary_confidence = predicted_labels[0]['confidence']
        
        enhanced = chromadb_manager.enhance_prediction(
            text[:1000],  # Use first 1000 chars for similarity search
            primary_label,
            primary_confidence,
            n_similar=3
        )
        
        enhanced_info = {
            'enhanced_confidence': f"{enhanced['enhanced_confidence'] * 100:.2f}%",
            'label_agreement': f"{enhanced['label_agreement'] * 100:.0f}%",
            'similarity_score': f"{enhanced['avg_similarity'] * 100:.2f}%",
            'similar_articles': enhanced['similar_documents']
        }
    
    return {
        'classification_type': 'Multi-Label' if prediction_result['is_multilabel'] else 'Multi-Class',
        'predicted_labels': predicted_labels,
        'all_probabilities': all_probabilities[:8],  # Top 8
        'enhanced_info': enhanced_info,
        'text_preview': text[:300] + '...' if len(text) > 300 else text
    }


@app.route('/api/classify-text', methods=['POST'])
def classify_text_endpoint():
    """Classify text directly without PDF upload"""
    
    if classifier is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500
    
    data = request.get_json()
    text = data.get('text', '')
    
    if not text or len(text) < 10:
        return jsonify({
            'success': False,
            'error': 'Text is too short'
        }), 400
    
    try:
        # Detect structure
        structure = PDFProcessor.detect_structure(text)
        
        # Classify
        results = classify_text(text, structure)
        
        return jsonify({
            'success': True,
            'results': results
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get system statistics"""
    
    stats = {
        'model_status': 'Loaded' if classifier else 'Not Loaded',
        'num_classes': len(Config.LABELS),
        'labels': Config.LABELS,
        'chromadb_status': 'Connected' if chromadb_manager else 'Not Connected'
    }
    
    if chromadb_manager:
        chromadb_stats = chromadb_manager.get_collection_stats()
        stats['chromadb_documents'] = chromadb_stats['total_documents']
    
    return jsonify(stats)


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 NEWS CLASSIFIER API")
    print("="*70 + "\n")
    
    # Initialize models
    initialize_models()
    
    # Run app
    print("🌐 Starting Flask server...")
    print("📍 URL: http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)