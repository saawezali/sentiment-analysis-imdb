"""
BERT-based sentiment classification model.
Implements a transformer-based architecture for sentiment analysis tasks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

class BERTSentimentClassifier(nn.Module):
    """
    BERT-based sentiment classifier with advanced features.
    
    Features:
    - Configurable pooling strategies for sequence representation
    - Dropout regularization for improved generalization
    - Support for attention weight extraction for interpretability
    """
    
    def __init__(self, 
                 model_name: str = "bert-base-uncased", 
                 num_classes: int = 2, 
                 dropout_rate: float = 0.3,
                 pooling_strategy: str = "cls",
                 freeze_bert: bool = False):
        """
        Initialize the BERT sentiment classifier.
        
        Args:
            model_name: Pre-trained BERT model name
            num_classes: Number of sentiment classes (2 for binary classification)
            dropout_rate: Dropout rate for regularization
            pooling_strategy: Strategy for pooling BERT outputs ('cls', 'mean', 'max')
            freeze_bert: Whether to freeze BERT parameters during training
        """
        super(BERTSentimentClassifier, self).__init__()
        
        logger.info(f"Initializing BERT classifier with {model_name}")
        
        # Load BERT configuration and model
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        
        # Freeze BERT parameters if requested
        if freeze_bert:
            logger.info("Freezing BERT weights - training classifier head only")
            for param in self.bert.parameters():
                param.requires_grad = False
        
        self.pooling_strategy = pooling_strategy
        self.num_classes = num_classes
        
        # Dropout layers for regularization
        self.dropout = nn.Dropout(dropout_rate)
        self.feature_dropout = nn.Dropout(dropout_rate * 0.5)
        
        # Classification head
        hidden_size = self.config.hidden_size
        
        # Two-layer classification head
        self.pre_classifier = nn.Linear(hidden_size, hidden_size // 2)
        self.classifier = nn.Linear(hidden_size // 2, num_classes)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Model initialized. Hidden size: {hidden_size}, Classes: {num_classes}")
    
    def _init_weights(self):
        """Initialize classification head weights using Xavier uniform initialization."""
        nn.init.xavier_uniform_(self.pre_classifier.weight)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.pre_classifier.bias)
        nn.init.zeros_(self.classifier.bias)
    
    def _pool_outputs(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Apply pooling strategy to BERT hidden states.
        
        Args:
            last_hidden_state: BERT's last hidden state
            attention_mask: Attention mask for the input
            
        Returns:
            Pooled representation tensor
        """
        if self.pooling_strategy == "cls":
            # Use the [CLS] token (first token)
            return last_hidden_state[:, 0]
        
        elif self.pooling_strategy == "mean":
            # Mean pooling with attention mask
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask
        
        elif self.pooling_strategy == "max":
            # Max pooling with masking
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            last_hidden_state[mask_expanded == 0] = -1e9
            return torch.max(last_hidden_state, 1)[0]
        
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, 
                return_attention: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional attention weights for interpretability
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            return_attention: Whether to return attention weights for visualization
        
        Returns:
            Dictionary with logits and optionally attention weights
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=return_attention
        )
        
        # Apply pooling strategy
        pooled_output = self._pool_outputs(outputs.last_hidden_state, attention_mask)
        
        # Apply feature dropout
        pooled_output = self.feature_dropout(pooled_output)
        
        # Pass through pre-classifier with GELU activation
        hidden = self.pre_classifier(pooled_output)
        hidden = F.gelu(hidden)
        hidden = self.dropout(hidden)
        
        # Final classification layer
        logits = self.classifier(hidden)
        
        result = {"logits": logits}
        
        # Include attention weights if requested
        if return_attention and outputs.attentions is not None:
            result["attentions"] = outputs.attentions
        
        return result
    
    def predict_sentiment(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Generate sentiment predictions with confidence scores.
        
        Args:
            input_ids: Tokenized input IDs
            attention_mask: Attention mask for input
            
        Returns:
            Dictionary containing predictions, probabilities, and confidence scores
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
            logits = outputs["logits"]
            
            # Get probabilities
            probabilities = F.softmax(logits, dim=-1)
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            
            # Get confidence (max probability)
            confidence = torch.max(probabilities, dim=-1)[0]
            
            return {
                "predictions": predictions,
                "probabilities": probabilities,
                "confidence": confidence,
                "logits": logits
            }
    
    def get_model_size(self) -> Dict[str, int]:
        """
        Get model parameter information for deployment planning.
        
        Returns:
            Dictionary containing parameter counts
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": total_params - trainable_params
        }