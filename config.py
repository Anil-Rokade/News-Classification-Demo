import os

class Config:
    """Configuration class for the News Classifier application"""
    
    # Base paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    CHROMADB_DIR = os.path.join(BASE_DIR, 'chromadb_store')
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    
    # Model configuration
    MODEL_NAME = 'distilbert-base-uncased'
    MAX_LENGTH = 512
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 3
    
    # Class labels
    LABELS = [
        'BUSINESS', 'ENTERTAINMENT', 'HEALTH', 'NATION', 
        'SCIENCE', 'SPORTS', 'TECHNOLOGY', 'WORLD'
    ]
    
    # Multi-label threshold
    MULTILABEL_THRESHOLD = 0.3
    
    # Confidence threshold for predictions
    MIN_CONFIDENCE = 0.15
    
    # ChromaDB configuration
    CHROMA_COLLECTION_NAME = 'news_embeddings'
    EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
    
    # Flask configuration
    SECRET_KEY = 'your-secret-key-change-in-production'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'pdf'}
    
    # Training configuration
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.1
    TEST_SPLIT = 0.1
    RANDOM_STATE = 42
    
    @staticmethod
    def ensure_directories():
        """Create necessary directories if they don't exist"""
        for directory in [Config.DATA_DIR, Config.MODELS_DIR, 
                         Config.CHROMADB_DIR, Config.UPLOAD_FOLDER]:
            os.makedirs(directory, exist_ok=True)