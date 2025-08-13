"""
Traditional machine learning models for sentiment analysis.
Provides implementations of classical ML algorithms with optimized hyperparameters.
"""
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import logging
from typing import Dict, Any, Optional
import joblib
import numpy as np

logger = logging.getLogger(__name__)

class TraditionalModels:
    """
    Collection of traditional machine learning models for sentiment analysis.
    
    Provides fast, interpretable models that serve as effective baselines
    and are suitable for production deployment with limited computational resources.
    """
    
    def __init__(self, max_features: int = 15000, use_bigrams: bool = True):
        """
        Initialize the traditional ML models collection.
        
        Args:
            max_features: Maximum number of features for TF-IDF vectorization
            use_bigrams: Whether to include bigram features
        """
        logger.info(f"Initializing traditional ML models with {max_features} features")
        
        self.max_features = max_features
        self.use_bigrams = use_bigrams
        
        # Configure n-gram range
        ngram_range = (1, 2) if use_bigrams else (1, 1)
        
        # Initialize vectorizers
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents='unicode'
        )
        
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95
        )
        
        # Build model collection
        self.models = self._build_models()
        
        logger.info(f"Initialized {len(self.models)} models successfully")
    
    def _build_models(self) -> Dict[str, Pipeline]:
        """Build collection of ML models with optimized hyperparameters."""
        
        models = {
            'logistic_regression': Pipeline([
                ('tfidf', self.tfidf_vectorizer),
                ('classifier', LogisticRegression(
                    random_state=42,
                    max_iter=1000,
                    C=1.0,
                    solver='liblinear'
                ))
            ]),
            
            'svm_linear': Pipeline([
                ('tfidf', self.tfidf_vectorizer),
                ('classifier', SVC(
                    kernel='linear',
                    random_state=42,
                    C=1.0,
                    probability=True
                ))
            ]),
            
            'svm_rbf': Pipeline([
                ('tfidf', self.tfidf_vectorizer),
                ('classifier', SVC(
                    kernel='rbf',
                    random_state=42,
                    C=1.0,
                    gamma='scale',
                    probability=True
                ))
            ]),
            
            'naive_bayes': Pipeline([
                ('tfidf', self.tfidf_vectorizer),
                ('classifier', MultinomialNB(
                    alpha=1.0
                ))
            ]),
            
            'random_forest': Pipeline([
                ('tfidf', self.tfidf_vectorizer),
                ('classifier', RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    max_depth=None,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    n_jobs=-1
                ))
            ]),
            
            # Count-based Naive Bayes variant
            'naive_bayes_count': Pipeline([
                ('count', self.count_vectorizer),
                ('classifier', MultinomialNB(alpha=1.0))
            ])
        }
        
        return models
    
    def get_model(self, model_name: str) -> Optional[Pipeline]:
        """
        Get a specific model by name
        
        Args:
            model_name: Name of the model to retrieve
        
        Returns:
            The requested model pipeline or None if not found
        """
        if model_name not in self.models:
            available = list(self.models.keys())
            logger.warning(f"Model '{model_name}' not found. Available: {available}")
            return None
        
        logger.info(f"Retrieved {model_name} model")
        return self.models[model_name]
    
    def get_all_models(self) -> Dict[str, Pipeline]:
        """Get all available models for comparison and evaluation."""
        return self.models.copy()
    
    def create_ensemble(self, model_names: list = None) -> VotingClassifier:
        """
        Create an ensemble classifier from multiple models.
        
        Args:
            model_names: List of model names to include in ensemble
        
        Returns:
            VotingClassifier ensemble model
        """
        if model_names is None:
            # Default ensemble configuration
            model_names = ['logistic_regression', 'svm_linear', 'naive_bayes']
        
        logger.info(f"Creating ensemble with models: {model_names}")
        
        estimators = []
        for name in model_names:
            if name in self.models:
                estimators.append((name, self.models[name]))
            else:
                logger.warning(f"Model '{name}' not found, skipping")
        
        if not estimators:
            raise ValueError("No valid models found for ensemble")
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )
        
        logger.info(f"Ensemble created with {len(estimators)} models")
        return ensemble
    
    def get_hyperparameter_grids(self) -> Dict[str, Dict[str, Any]]:
        """
        Get hyperparameter grids for GridSearchCV optimization.
        
        Returns:
            Dictionary of hyperparameter grids for each model
        """
        grids = {
            'logistic_regression': {
                'classifier__C': [0.1, 1.0, 10.0],
                'classifier__solver': ['liblinear', 'lbfgs'],
                'tfidf__max_features': [10000, 15000, 20000]
            },
            
            'svm_linear': {
                'classifier__C': [0.1, 1.0, 10.0],
                'tfidf__max_features': [10000, 15000]
            },
            
            'naive_bayes': {
                'classifier__alpha': [0.1, 1.0, 10.0],
                'tfidf__max_features': [10000, 15000, 20000]
            },
            
            'random_forest': {
                'classifier__n_estimators': [50, 100, 200],
                'classifier__max_depth': [None, 10, 20],
                'classifier__min_samples_split': [2, 5, 10]
            }
        }
        
        return grids
    
    def optimize_model(self, model_name: str, X_train, y_train, cv: int = 5) -> GridSearchCV:
        """
        Optimize model hyperparameters using GridSearchCV.
        
        Args:
            model_name: Name of the model to optimize
            X_train: Training features
            y_train: Training labels
            cv: Number of cross-validation folds
        
        Returns:
            Fitted GridSearchCV object
        """
        model = self.get_model(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not found")
        
        param_grid = self.get_hyperparameter_grids().get(model_name, {})
        if not param_grid:
            logger.warning(f"No hyperparameter grid found for {model_name}")
            return model.fit(X_train, y_train)
        
        logger.info(f"Optimizing {model_name} with {cv}-fold cross-validation...")
        
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best score: {grid_search.best_score_:.4f}")
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        return grid_search
    
    def save_model(self, model, filepath: str):
        """Save a trained model to disk."""
        joblib.dump(model, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model from disk."""
        model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model
    
    def get_feature_importance(self, model_name: str, model, top_n: int = 20) -> Dict[str, float]:
        """
        Get feature importance for interpretable models
        
        Args:
            model_name: Name of the model
            model: Trained model
            top_n: Number of top features to return
        
        Returns:
            Dictionary of feature names and their importance scores
        """
        if not hasattr(model, 'named_steps'):
            logger.warning("Model doesn't have named_steps, can't extract features")
            return {}
        
        # Get the vectorizer and classifier
        if 'tfidf' in model.named_steps:
            vectorizer = model.named_steps['tfidf']
        elif 'count' in model.named_steps:
            vectorizer = model.named_steps['count']
        else:
            logger.warning("No vectorizer found in model")
            return {}
        
        classifier = model.named_steps['classifier']
        feature_names = vectorizer.get_feature_names_out()
        
        # Extract importance scores based on model type
        if hasattr(classifier, 'coef_'):
            # Linear models (Logistic Regression, SVM)
            if len(classifier.coef_.shape) > 1:
                importance_scores = np.abs(classifier.coef_[0])
            else:
                importance_scores = np.abs(classifier.coef_)
        elif hasattr(classifier, 'feature_importances_'):
            # Tree-based models (Random Forest)
            importance_scores = classifier.feature_importances_
        else:
            logger.warning(f"Cannot extract feature importance for {model_name}")
            return {}
        
        # Get top features
        top_indices = np.argsort(importance_scores)[-top_n:][::-1]
        top_features = {
            feature_names[i]: float(importance_scores[i]) 
            for i in top_indices
        }
        
        return top_features