"""
Comprehensive evaluation toolkit for sentiment analysis models.
Provides metrics calculation, visualization, and model comparison utilities.
"""
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    classification_report, roc_auc_score, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# Configure plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ModelEvaluator:
    """
    Comprehensive model evaluation toolkit for sentiment analysis.
    
    Provides metrics calculation, visualization, and comparison utilities
    for both traditional ML and deep learning models.
    """
    
    def __init__(self, class_names: List[str] = ['Negative', 'Positive']):
        self.class_names = class_names
        
    def evaluate_model(self, model, X_test, y_test, model_name: str = "Model") -> Dict:
        """
        Comprehensive model evaluation with multiple metrics.
        
        Args:
            model: Trained model instance
            X_test: Test features
            y_test: True labels
            model_name: Model name for reporting
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Get predictions
        predictions = model.predict(X_test)
        
        # Extract probabilities if available
        try:
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X_test)
            elif hasattr(model, 'decision_function'):
                decision_scores = model.decision_function(X_test)
                probabilities = self._scores_to_probabilities(decision_scores)
            else:
                probabilities = None
        except:
            probabilities = None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, predictions, average=None
        )
        
        # Weighted averages
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, predictions, average='weighted'
        )
        
        # Macro averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_test, predictions, average='macro'
        )
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision_per_class': precision.tolist(),
            'recall_per_class': recall.tolist(),
            'f1_per_class': f1.tolist(),
            'support_per_class': support.tolist(),
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'predictions': predictions,
            'probabilities': probabilities
        }
        
        # Calculate AUC for binary classification
        if probabilities is not None and len(self.class_names) == 2:
            try:
                auc_score = roc_auc_score(y_test, probabilities[:, 1])
                results['auc_score'] = auc_score
                logger.info(f"AUC Score: {auc_score:.4f}")
            except:
                logger.warning("Could not calculate AUC score")
        
        # Print summary
        self._print_evaluation_summary(results)
        
        return results
    
    def _scores_to_probabilities(self, scores):
        """Convert decision function scores to probabilities using sigmoid transformation."""
        exp_scores = np.exp(scores)
        probabilities = np.column_stack([1 / (1 + exp_scores), exp_scores / (1 + exp_scores)])
        return probabilities
    
    def _print_evaluation_summary(self, results: Dict):
        """Print comprehensive evaluation summary."""
        print("\n" + "="*60)
        print(f"EVALUATION RESULTS FOR {results['model_name'].upper()}")
        print("="*60)
        print(f"Overall Accuracy: {results['accuracy']:.4f}")
        print(f"Weighted F1-Score: {results['f1_weighted']:.4f}")
        print(f"Macro F1-Score: {results['f1_macro']:.4f}")
        
        if 'auc_score' in results:
            print(f"AUC Score: {results['auc_score']:.4f}")
        
        print("\nPer-Class Metrics:")
        for i, class_name in enumerate(self.class_names):
            print(f"  {class_name}:")
            print(f"    Precision: {results['precision_per_class'][i]:.4f}")
            print(f"    Recall: {results['recall_per_class'][i]:.4f}")
            print(f"    F1-Score: {results['f1_per_class'][i]:.4f}")
            print(f"    Support: {results['support_per_class'][i]}")
        print("="*60 + "\n")
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name: str = "Model", 
                            normalize: bool = False, figsize: Tuple[int, int] = (8, 6)):
        """
        Plot confusion matrix with professional styling.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Model name for title
            normalize: Whether to normalize the matrix
            figsize: Figure size tuple
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
            title = f'Normalized Confusion Matrix - {model_name}'
        else:
            fmt = 'd'
            title = f'Confusion Matrix - {model_name}'
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, y_true, y_proba, model_name: str = "Model", 
                      figsize: Tuple[int, int] = (8, 6)):
        """
        Plot ROC curve for binary classification tasks.
        
        Args:
            y_true: True binary labels
            y_proba: Predicted probabilities
            model_name: Model name for legend
            figsize: Figure size tuple
        """
        if len(self.class_names) != 2:
            logger.warning("ROC curve only available for binary classification")
            return
        
        if y_proba is None:
            logger.warning("Probabilities not available for ROC curve")
            return
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
        auc_score = roc_auc_score(y_true, y_proba[:, 1])
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_proba, model_name: str = "Model",
                                   figsize: Tuple[int, int] = (8, 6)):
        """
        Plot Precision-Recall curve for binary classification.
        
        Args:
            y_true: True binary labels
            y_proba: Predicted probabilities
            model_name: Model name for legend
            figsize: Figure size tuple
        """
        if len(self.class_names) != 2:
            logger.warning("PR curve only available for binary classification")
            return
        
        if y_proba is None:
            logger.warning("Probabilities not available for PR curve")
            return
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba[:, 1])
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, linewidth=2, label=f'{model_name}')
        
        # Random classifier baseline
        baseline = np.sum(y_true) / len(y_true)
        plt.axhline(y=baseline, color='k', linestyle='--', linewidth=1, 
                   label=f'Random Classifier (AP = {baseline:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def compare_models(self, results_list: List[Dict], metrics: List[str] = None):
        """
        Compare multiple models across various metrics.
        
        Args:
            results_list: List of evaluation results from different models
            metrics: List of metrics to compare
            
        Returns:
            DataFrame with comparison results
        """
        if metrics is None:
            metrics = ['accuracy', 'f1_weighted', 'precision_weighted', 'recall_weighted']
        
        # Create comparison DataFrame
        comparison_data = []
        for results in results_list:
            row = {'Model': results['model_name']}
            for metric in metrics:
                if metric in results:
                    row[metric.replace('_', ' ').title()] = results[metric]
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Print comparison table
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        print(df.to_string(index=False, float_format='%.4f'))
        print("="*80 + "\n")
        
        # Plot comparison
        if len(results_list) > 1:
            self._plot_model_comparison(df, metrics)
        
        return df
    
    def _plot_model_comparison(self, df: pd.DataFrame, metrics: List[str]):
        """Plot model comparison bar chart."""
        plot_metrics = [col for col in df.columns if col != 'Model']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(plot_metrics))
        width = 0.8 / len(df)
        
        for i, (_, row) in enumerate(df.iterrows()):
            values = [row[metric] for metric in plot_metrics]
            ax.bar(x + i * width, values, width, label=row['Model'], alpha=0.8)
        
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * (len(df) - 1) / 2)
        ax.set_xticklabels(plot_metrics, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.show()
    
    def analyze_errors(self, y_true, y_pred, X_test, text_data: Optional[List[str]] = None, 
                      top_n: int = 10):
        """
        Analyze model prediction errors for insights.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            X_test: Test features (not used if text_data provided)
            text_data: Original text data for analysis
            top_n: Number of error examples to display
        """
        # Identify misclassified examples
        errors = y_true != y_pred
        error_indices = np.where(errors)[0]
        
        if len(error_indices) == 0:
            print("Perfect predictions! No errors to analyze.")
            return
        
        print(f"\nFound {len(error_indices)} misclassified examples ({len(error_indices)/len(y_true)*100:.1f}%)")
        
        if text_data is not None:
            print(f"\nTop {min(top_n, len(error_indices))} Misclassified Examples:")
            print("-" * 80)
            
            for i, idx in enumerate(error_indices[:top_n]):
                true_label = self.class_names[y_true[idx]]
                pred_label = self.class_names[y_pred[idx]]
                text = text_data[idx][:200] + "..." if len(text_data[idx]) > 200 else text_data[idx]
                
                print(f"\nExample {i+1}:")
                print(f"Text: {text}")
                print(f"True: {true_label} | Predicted: {pred_label}")
                print("-" * 40)
        
        # Calculate error rates by class
        error_by_class = {}
        for class_idx, class_name in enumerate(self.class_names):
            class_mask = y_true == class_idx
            class_errors = errors[class_mask]
            error_rate = np.sum(class_errors) / len(class_errors) if len(class_errors) > 0 else 0
            error_by_class[class_name] = error_rate
        
        print(f"\nError Rate by Class:")
        for class_name, error_rate in error_by_class.items():
            print(f"  {class_name}: {error_rate:.1%}")

def plot_training_history(history: Dict, figsize: Tuple[int, int] = (12, 4)):
    """
    Plot training history for neural networks
    
    Args:
        history: Dictionary with training history
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Plot loss
    if 'train_loss' in history and 'val_loss' in history:
        axes[0].plot(history['train_loss'], label='Training Loss', linewidth=2)
        axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Model Loss', fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    # Plot accuracy
    if 'val_accuracy' in history:
        axes[1].plot(history['val_accuracy'], label='Validation Accuracy', 
                    linewidth=2, color='green')
        axes[1].set_title('Model Accuracy', fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Convenience functions for backward compatibility
def evaluate_model(model, X_test, y_test):
    """Simple evaluation function for backward compatibility"""
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_model(model, X_test, y_test)
    return results, results['predictions']

def plot_confusion_matrix(y_true, y_pred, labels=['Negative', 'Positive']):
    """Simple confusion matrix plot for backward compatibility"""
    evaluator = ModelEvaluator(class_names=labels)
    evaluator.plot_confusion_matrix(y_true, y_pred)