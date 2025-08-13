"""
Professional training script for sentiment analysis models.
Supports both BERT-based and traditional machine learning approaches.
"""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import logging
import time
from pathlib import Path
import json
from typing import Dict, Any
import numpy as np
from tqdm import tqdm

# Our custom modules
from data.data_loader import IMDBDataLoader
from data.preprocessor import TextPreprocessor
from models.bert_model import BERTSentimentClassifier
from models.traditional_models import TraditionalModels
from evaluation.metrics import evaluate_model, plot_training_history

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Professional model trainer for sentiment analysis.
    Handles both BERT-based neural networks and traditional ML models.
    """
    
    def __init__(self, model_save_dir: str = "saved_models"):
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
    
    def train_bert_model(self, train_data, val_data, 
                        model_name: str = "bert-base-uncased",
                        epochs: int = 3, 
                        batch_size: int = 16,
                        learning_rate: float = 2e-5,
                        warmup_steps: int = 500) -> BERTSentimentClassifier:
        """
        Train a BERT-based sentiment classification model.
        
        Args:
            train_data: Training dataset
            val_data: Validation dataset
            model_name: Pre-trained BERT model name
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate for optimization
            warmup_steps: Number of warmup steps for learning rate scheduler
            
        Returns:
            Trained BERT sentiment classifier
        """
        logger.info(f"Starting BERT training with {model_name}")
        logger.info(f"Training samples: {len(train_data)}, Validation: {len(val_data)}")
        
        # Initialize model and preprocessor
        model = BERTSentimentClassifier(model_name=model_name)
        model.to(self.device)
        preprocessor = TextPreprocessor(model_name=model_name)
        
        # Prepare data
        logger.info("Preprocessing training data...")
        train_texts = preprocessor.preprocess_batch(train_data['text'].tolist(), clean=True)
        val_texts = preprocessor.preprocess_batch(val_data['text'].tolist(), clean=True)
        
        # Tokenize
        train_encodings = preprocessor.tokenize_for_bert(train_texts, max_length=512)
        val_encodings = preprocessor.tokenize_for_bert(val_texts, max_length=512)
        
        # Create datasets
        train_dataset = TensorDataset(
            train_encodings['input_ids'],
            train_encodings['attention_mask'],
            torch.tensor(train_data['label'].values, dtype=torch.long)
        )
        
        val_dataset = TensorDataset(
            val_encodings['input_ids'],
            val_encodings['attention_mask'],
            torch.tensor(val_data['label'].values, dtype=torch.long)
        )
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Set up optimizer and scheduler
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        total_steps = len(train_loader) * epochs
        scheduler = optim.lr_scheduler.LinearLR(
            optimizer, 
            start_factor=0.1, 
            total_iters=warmup_steps
        )
        
        criterion = nn.CrossEntropyLoss()
        
        # Training history
        history = {'train_loss': [], 'val_loss': [], 'val_accuracy': []}
        best_val_accuracy = 0.0
        
        # Training loop
        logger.info("Starting training...")
        for epoch in range(epochs):
            # Training phase
            model.train()
            total_train_loss = 0
            train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
            
            for batch in train_progress:
                input_ids, attention_mask, labels = [b.to(self.device) for b in batch]
                
                optimizer.zero_grad()
                
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs['logits'], labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_train_loss += loss.item()
                train_progress.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train_loss = total_train_loss / len(train_loader)
            
            # Validation phase
            model.eval()
            total_val_loss = 0
            correct_predictions = 0
            total_predictions = 0
            
            val_progress = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            
            with torch.no_grad():
                for batch in val_progress:
                    input_ids, attention_mask, labels = [b.to(self.device) for b in batch]
                    
                    outputs = model(input_ids, attention_mask)
                    loss = criterion(outputs['logits'], labels)
                    
                    total_val_loss += loss.item()
                    
                    predictions = torch.argmax(outputs['logits'], dim=-1)
                    correct_predictions += (predictions == labels).sum().item()
                    total_predictions += labels.size(0)
            
            avg_val_loss = total_val_loss / len(val_loader)
            val_accuracy = correct_predictions / total_predictions
            
            # Update history
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_accuracy'].append(val_accuracy)
            
            logger.info(f"Epoch {epoch+1}/{epochs}:")
            logger.info(f"  Train Loss: {avg_train_loss:.4f}")
            logger.info(f"  Val Loss: {avg_val_loss:.4f}")
            logger.info(f"  Val Accuracy: {val_accuracy:.4f}")
            
            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                model_path = self.model_save_dir / f"best_bert_model.pt"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'model_config': {
                        'model_name': model_name,
                        'num_classes': 2,
                        'pooling_strategy': model.pooling_strategy
                    },
                    'training_history': history,
                    'best_val_accuracy': best_val_accuracy
                }, model_path)
                logger.info(f"New best model saved. Accuracy: {best_val_accuracy:.4f}")
        
        logger.info(f"BERT training completed. Best validation accuracy: {best_val_accuracy:.4f}")
        
        # Plot training history
        plot_training_history(history)
        
        return model
    
    def train_traditional_model(self, train_data, val_data, model_name: str = 'logistic_regression'):
        """
        Train traditional machine learning models.
        
        Args:
            train_data: Training dataset
            val_data: Validation dataset  
            model_name: Traditional model name to train
            
        Returns:
            Trained traditional ML model
        """
        logger.info(f"Training traditional model: {model_name}")
        
        # Initialize models
        traditional_models = TraditionalModels()
        model = traditional_models.get_model(model_name)
        
        if model is None:
            available_models = list(traditional_models.get_all_models().keys())
            raise ValueError(f"Model '{model_name}' not found. Available: {available_models}")
        
        # Prepare data
        preprocessor = TextPreprocessor(load_tokenizer=False)
        train_texts = preprocessor.preprocess_batch(
            train_data['text'].tolist(), 
            clean=True, 
            remove_stops=False
        )
        
        # Train model
        logger.info("Training model...")
        start_time = time.time()
        
        model.fit(train_texts, train_data['label'])
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Evaluate on validation set
        val_texts = preprocessor.preprocess_batch(val_data['text'].tolist(), clean=True)
        val_predictions = model.predict(val_texts)
        val_accuracy = (val_predictions == val_data['label']).mean()
        
        logger.info(f"Validation accuracy: {val_accuracy:.4f}")
        
        # Save model
        model_path = self.model_save_dir / f"best_{model_name}_model.joblib"
        traditional_models.save_model(model, str(model_path))
        
        # Get feature importance if available
        try:
            feature_importance = traditional_models.get_feature_importance(model_name, model)
            if feature_importance:
                logger.info("Top 10 most important features:")
                for i, (feature, importance) in enumerate(list(feature_importance.items())[:10]):
                    logger.info(f"  {i+1}. {feature}: {importance:.4f}")
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")
        
        return model
    
    def train_ensemble(self, train_data, val_data, model_names: list = None):
        """
        Train an ensemble of traditional models.
        
        Args:
            train_data: Training dataset
            val_data: Validation dataset
            model_names: List of model names to include in ensemble
            
        Returns:
            Trained ensemble model
        """
        if model_names is None:
            model_names = ['logistic_regression', 'svm_linear', 'naive_bayes']
        
        logger.info(f"Training ensemble with models: {model_names}")
        
        traditional_models = TraditionalModels()
        ensemble = traditional_models.create_ensemble(model_names)
        
        # Prepare data
        preprocessor = TextPreprocessor()
        train_texts = preprocessor.preprocess_batch(train_data['text'].tolist(), clean=True)
        
        # Train ensemble
        logger.info("Training ensemble...")
        start_time = time.time()
        
        ensemble.fit(train_texts, train_data['label'])
        
        training_time = time.time() - start_time
        logger.info(f"Ensemble training completed in {training_time:.2f} seconds")
        
        # Evaluate
        val_texts = preprocessor.preprocess_batch(val_data['text'].tolist(), clean=True)
        val_predictions = ensemble.predict(val_texts)
        val_accuracy = (val_predictions == val_data['label']).mean()
        
        logger.info(f"Ensemble validation accuracy: {val_accuracy:.4f}")
        
        # Save ensemble
        model_path = self.model_save_dir / "ensemble_model.joblib"
        traditional_models.save_model(ensemble, str(model_path))
        
        return ensemble

def main():
    parser = argparse.ArgumentParser(description="Train sentiment analysis models")
    parser.add_argument('--model', 
                       choices=['bert', 'logistic_regression', 'svm_linear', 'svm_rbf', 
                               'naive_bayes', 'random_forest', 'ensemble'], 
                       default='bert', 
                       help='Model type to train')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs for BERT')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for BERT')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate for BERT')
    parser.add_argument('--sample_size', type=int, default=None, help='Use subset for experiments')
    parser.add_argument('--bert_model', default='bert-base-uncased', help='BERT model variant')
    
    args = parser.parse_args()
    
    logger.info("Starting IMDB Sentiment Analysis Training")
    logger.info(f"Model: {args.model}")
    
    # Load data
    logger.info("Loading IMDB dataset...")
    data_loader = IMDBDataLoader()
    train_data, val_data, test_data = data_loader.prepare_data(sample_size=args.sample_size)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train model based on choice
    if args.model == 'bert':
        model = trainer.train_bert_model(
            train_data, val_data,
            model_name=args.bert_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )
    elif args.model == 'ensemble':
        model = trainer.train_ensemble(train_data, val_data)
    else:
        model = trainer.train_traditional_model(train_data, val_data, args.model)
    
    logger.info("Training completed successfully")
    logger.info(f"Models saved in: {trainer.model_save_dir}")
    
    # Quick test sample
    sample_text = "This movie was absolutely fantastic! Great acting and storyline."
    logger.info(f"Sample test text: '{sample_text}'")
    
    logger.info("Model training complete and ready for inference")

if __name__ == "__main__":
    main()