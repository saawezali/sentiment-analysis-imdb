"""
Professional sentiment analysis API for IMDB movie reviews.
Provides REST endpoints for single and batch sentiment prediction.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch
import joblib
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
import time
from contextlib import asynccontextmanager

# Our custom modules
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.preprocessor import TextPreprocessor
from src.models.bert_model import BERTSentimentClassifier

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model loading
models = {}
preprocessor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup"""
    logger.info("Starting sentiment analysis API...")
    await load_models()
    yield
    logger.info("Shutting down API...")

app = FastAPI(
    title="IMDB Sentiment Analysis API",
    description="Professional sentiment analysis API for movie reviews using machine learning models",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for API
class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, 
                     description="The movie review text to analyze")
    model_name: Optional[str] = Field("bert", description="Which model to use for prediction")

class BatchTextInput(BaseModel):
    texts: List[str] = Field(..., max_items=100, description="List of texts to analyze")
    model_name: Optional[str] = Field("bert", description="Which model to use for prediction")

class PredictionOutput(BaseModel):
    sentiment: str = Field(..., description="Predicted sentiment (positive/negative)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    processing_time: float = Field(..., description="Processing time in seconds")
    model_used: str = Field(..., description="Model used for prediction")

class BatchPredictionOutput(BaseModel):
    predictions: List[PredictionOutput]
    total_processing_time: float
    average_confidence: float

class ModelInfo(BaseModel):
    name: str
    type: str
    status: str
    description: str

async def load_models():
    """Load all available models on startup"""
    global models, preprocessor
    
    # Look for saved_models in parent directory (project root)
    models_dir = Path("../saved_models")
    if not models_dir.exists():
        models_dir = Path("saved_models")  # Fallback to current directory
    
    try:
        # Initialize preprocessor
        preprocessor = TextPreprocessor()
        logger.info("Text preprocessor loaded")
        
        # Try to load BERT model
        bert_path = models_dir / "best_bert_model.pt"
        if bert_path.exists():
            try:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                checkpoint = torch.load(bert_path, map_location=device)
                
                bert_model = BERTSentimentClassifier(
                    model_name=checkpoint['model_config']['model_name'],
                    num_classes=checkpoint['model_config']['num_classes']
                )
                bert_model.load_state_dict(checkpoint['model_state_dict'])
                bert_model.eval()
                bert_model.to(device)
                
                models['bert'] = {
                    'model': bert_model,
                    'type': 'neural',
                    'device': device,
                    'accuracy': checkpoint.get('best_val_accuracy', 'Unknown')
                }
                logger.info(f"BERT model loaded (accuracy: {models['bert']['accuracy']:.4f})")
            except Exception as e:
                logger.error(f"Failed to load BERT model: {e}")
        
        # Automatically load all .joblib model files
        if models_dir.exists():
            model_files = list(models_dir.glob("*.joblib"))
            logger.info(f"Found {len(model_files)} model files in {models_dir}")
            
            for model_path in model_files:
                try:
                    # Extract model name from filename
                    model_name = model_path.stem.replace('best_', '').replace('_model', '')
                    
                    loaded_model = joblib.load(model_path)
                    models[model_name] = {
                        'model': loaded_model,
                        'type': 'traditional',
                        'device': 'cpu'
                    }
                    logger.info(f"{model_name} model loaded from {model_path.name}")
                except Exception as e:
                    logger.error(f"Failed to load {model_path.name}: {e}")
        else:
            logger.warning(f"Models directory {models_dir} not found")
        
        if not models:
            logger.warning("No models loaded. API will use dummy predictions.")
        else:
            logger.info(f"Successfully loaded {len(models)} models")
            
    except Exception as e:
        logger.error(f"Error during model loading: {e}")

def predict_with_bert(text: str, model_info: Dict) -> Dict[str, Any]:
    """Make prediction using BERT model"""
    start_time = time.time()
    
    # Preprocess text
    clean_text = preprocessor.clean_text(text)
    encoded = preprocessor.tokenize_for_bert([clean_text])
    
    # Move to device
    device = model_info['device']
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    
    # Predict
    with torch.no_grad():
        result = model_info['model'].predict_sentiment(input_ids, attention_mask)
        
    prediction = result['predictions'][0].item()
    confidence = result['confidence'][0].item()
    
    sentiment = "positive" if prediction == 1 else "negative"
    processing_time = time.time() - start_time
    
    return {
        'sentiment': sentiment,
        'confidence': confidence,
        'processing_time': processing_time,
        'model_used': 'bert'
    }

def predict_with_traditional(text: str, model_info: Dict, model_name: str) -> Dict[str, Any]:
    """Make prediction using traditional ML model"""
    start_time = time.time()
    
    # Preprocess text
    clean_text = preprocessor.clean_text(text)
    
    # Predict
    prediction = model_info['model'].predict([clean_text])[0]
    
    # Get confidence if available
    try:
        probabilities = model_info['model'].predict_proba([clean_text])[0]
        confidence = max(probabilities)
    except:
        confidence = 0.8  # Default confidence for models without probability
    
    sentiment = "positive" if prediction == 1 else "negative"
    processing_time = time.time() - start_time
    
    return {
        'sentiment': sentiment,
        'confidence': confidence,
        'processing_time': processing_time,
        'model_used': model_name
    }

def make_dummy_prediction(text: str) -> Dict[str, Any]:
    """Fallback dummy prediction when no models are loaded"""
    start_time = time.time()
    
    # Simple heuristic based on text length and positive words
    positive_words = ['good', 'great', 'excellent', 'amazing', 'fantastic', 'love', 'best']
    negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 'horrible']
    
    text_lower = text.lower()
    positive_count = sum(1 for word in positive_words if word in text_lower)
    negative_count = sum(1 for word in negative_words if word in text_lower)
    
    if positive_count > negative_count:
        sentiment = "positive"
        confidence = 0.6 + min(0.3, positive_count * 0.1)
    elif negative_count > positive_count:
        sentiment = "negative"
        confidence = 0.6 + min(0.3, negative_count * 0.1)
    else:
        sentiment = "positive" if len(text) > 100 else "negative"
        confidence = 0.5
    
    processing_time = time.time() - start_time
    
    return {
        'sentiment': sentiment,
        'confidence': confidence,
        'processing_time': processing_time,
        'model_used': 'dummy'
    }

@app.get("/", tags=["Info"])
async def root():
    """API information and available endpoints"""
    return {
        "message": "IMDB Sentiment Analysis API",
        "description": "Professional sentiment analysis API for movie reviews",
        "version": "1.0.0",
        "available_models": list(models.keys()) if models else ["dummy"],
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", tags=["Info"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(models),
        "available_models": list(models.keys()) if models else ["dummy"],
        "timestamp": time.time()
    }

@app.get("/models", response_model=List[ModelInfo], tags=["Models"])
async def get_available_models():
    """Get information about available models"""
    model_info = []
    
    for name, info in models.items():
        model_info.append(ModelInfo(
            name=name,
            type=info['type'],
            status="loaded",
            description=f"Sentiment analysis model ({info['type']})"
        ))
    
    if not models:
        model_info.append(ModelInfo(
            name="dummy",
            type="heuristic",
            status="available",
            description="Fallback heuristic model"
        ))
    
    return model_info

@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict_sentiment(input_data: TextInput):
    """
    Predict sentiment for a single text input.
    
    Returns the predicted sentiment (positive/negative) with confidence score.
    """
    try:
        model_name = input_data.model_name.lower()
        
        # Check if requested model is available
        if model_name in models:
            model_info = models[model_name]
            
            if model_info['type'] == 'neural':
                result = predict_with_bert(input_data.text, model_info)
            else:
                result = predict_with_traditional(input_data.text, model_info, model_name)
        else:
            # Use dummy prediction if no models available
            if models:
                logger.warning(f"Model '{model_name}' not found, using BERT as default")
                model_info = models.get('bert', list(models.values())[0])
                if model_info['type'] == 'neural':
                    result = predict_with_bert(input_data.text, model_info)
                else:
                    result = predict_with_traditional(input_data.text, model_info, list(models.keys())[0])
            else:
                logger.warning("No models loaded, using dummy prediction")
                result = make_dummy_prediction(input_data.text)
        
        return PredictionOutput(**result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Prediction"])
async def predict_batch(input_data: BatchTextInput):
    """
    Predict sentiment for multiple texts efficiently.
    
    Processes multiple movie reviews in a single request.
    """
    try:
        start_time = time.time()
        predictions = []
        confidences = []
        
        for text in input_data.texts:
            # Create individual prediction
            single_input = TextInput(text=text, model_name=input_data.model_name)
            result = await predict_sentiment(single_input)
            predictions.append(result)
            confidences.append(result.confidence)
        
        total_time = time.time() - start_time
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return BatchPredictionOutput(
            predictions=predictions,
            total_processing_time=total_time,
            average_confidence=avg_confidence
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/analyze", tags=["Analysis"])
async def analyze_text(input_data: TextInput):
    """
    Comprehensive text analysis with detailed insights.
    
    Returns sentiment prediction plus text statistics and keyword analysis.
    """
    try:
        # Get basic prediction
        prediction = await predict_sentiment(input_data)
        
        # Add text analysis
        text = input_data.text
        word_count = len(text.split())
        char_count = len(text)
        
        # Simple keyword analysis
        positive_keywords = ['good', 'great', 'excellent', 'amazing', 'fantastic', 'love', 'best', 'wonderful']
        negative_keywords = ['bad', 'terrible', 'awful', 'hate', 'worst', 'horrible', 'disappointing']
        
        text_lower = text.lower()
        found_positive = [word for word in positive_keywords if word in text_lower]
        found_negative = [word for word in negative_keywords if word in text_lower]
        
        return {
            "prediction": prediction,
            "text_analysis": {
                "word_count": word_count,
                "character_count": char_count,
                "positive_keywords_found": found_positive,
                "negative_keywords_found": found_negative,
                "text_length_category": "short" if word_count < 50 else "medium" if word_count < 200 else "long"
            },
            "insights": {
                "keyword_sentiment_alignment": (
                    "aligned" if (prediction.sentiment == "positive" and len(found_positive) > len(found_negative)) or
                                (prediction.sentiment == "negative" and len(found_negative) > len(found_positive))
                    else "mixed"
                ),
                "confidence_level": "high" if prediction.confidence > 0.8 else "medium" if prediction.confidence > 0.6 else "low"
            }
        }
        
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting IMDB Sentiment Analysis API...")
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )