"""
Prediction script for sentiment analysis inference.
Provides command-line interface for making predictions with trained models.
"""
import argparse
import torch
import joblib
from pathlib import Path
import logging

from data.preprocessor import TextPreprocessor
from models.bert_model import BERTSentimentClassifier
from models.traditional_models import TraditionalModels

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentPredictor:
    """
    Sentiment prediction interface for trained models.
    Supports both BERT-based and traditional ML models.
    """
    
    def __init__(self, model_dir: str = "saved_models"):
        self.model_dir = Path(model_dir)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.preprocessor = TextPreprocessor()
        
    def load_bert_model(self, model_path: str = "best_bert_model.pt"):
        """Load trained BERT model from checkpoint."""
        model_path = self.model_dir / model_path
        
        if not model_path.exists():
            raise FileNotFoundError(f"BERT model not found at {model_path}")
        
        logger.info(f"Loading BERT model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        model = BERTSentimentClassifier(
            model_name=checkpoint['model_config']['model_name'],
            num_classes=checkpoint['model_config']['num_classes']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(self.device)
        
        return model
    
    def load_traditional_model(self, model_name: str):
        """Load trained traditional ML model."""
        model_path = self.model_dir / f"best_{model_name}_model.joblib"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Traditional model not found at {model_path}")
        
        logger.info(f"Loading {model_name} model from {model_path}")
        return joblib.load(model_path)
    
    def predict_with_bert(self, text: str, model) -> dict:
        """Make prediction using BERT model."""
        # Preprocess text
        clean_text = self.preprocessor.clean_text(text)
        encoded = self.preprocessor.tokenize_for_bert([clean_text])
        
        # Move to device
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            result = model.predict_sentiment(input_ids, attention_mask)
        
        prediction = result['predictions'][0].item()
        confidence = result['confidence'][0].item()
        
        return {
            'text': text,
            'sentiment': 'positive' if prediction == 1 else 'negative',
            'confidence': confidence,
            'model_type': 'BERT'
        }
    
    def predict_with_traditional(self, text: str, model, model_name: str) -> dict:
        """Make prediction using traditional ML model."""
        # Preprocess text
        clean_text = self.preprocessor.clean_text(text)
        
        # Predict
        prediction = model.predict([clean_text])[0]
        
        # Get confidence if available
        try:
            probabilities = model.predict_proba([clean_text])[0]
            confidence = max(probabilities)
        except:
            confidence = 0.8  # Default confidence
        
        return {
            'text': text,
            'sentiment': 'positive' if prediction == 1 else 'negative',
            'confidence': confidence,
            'model_type': model_name
        }
    
    def predict(self, text: str, model_type: str = 'bert') -> dict:
        """
        Make sentiment prediction for given text.
        
        Args:
            text: Input text to analyze
            model_type: Type of model to use ('bert' or traditional model name)
            
        Returns:
            Dictionary with prediction results
        """
        try:
            if model_type == 'bert':
                model = self.load_bert_model()
                return self.predict_with_bert(text, model)
            else:
                model = self.load_traditional_model(model_type)
                return self.predict_with_traditional(text, model, model_type)
                
        except FileNotFoundError as e:
            logger.error(f"Model not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise

def main():
    parser = argparse.ArgumentParser(description="Predict sentiment for movie reviews")
    parser.add_argument('--text', type=str, required=True, help='Text to analyze')
    parser.add_argument('--model', type=str, default='bert', 
                       choices=['bert', 'logistic_regression', 'svm_linear', 'naive_bayes', 'random_forest'],
                       help='Model to use for prediction')
    parser.add_argument('--model_dir', type=str, default='saved_models', 
                       help='Directory containing saved models')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = SentimentPredictor(model_dir=args.model_dir)
    
    try:
        # Make prediction
        result = predictor.predict(args.text, args.model)
        
        # Display results
        print("\n" + "="*60)
        print("SENTIMENT ANALYSIS RESULT")
        print("="*60)
        print(f"Text: {result['text']}")
        print(f"Sentiment: {result['sentiment'].upper()}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Model: {result['model_type']}")
        print("="*60 + "\n")
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())