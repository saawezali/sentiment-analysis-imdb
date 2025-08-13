"""
Professional text preprocessing utilities for sentiment analysis.
Provides comprehensive text cleaning, tokenization, and feature extraction.
"""
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer
import logging
from typing import List, Union
import pandas as pd

logger = logging.getLogger(__name__)

class TextPreprocessor:
    """
    Text preprocessing pipeline for sentiment analysis.
    Handles text cleaning, tokenization, and feature extraction for movie reviews.
    """
    
    def __init__(self, model_name="bert-base-uncased", download_nltk=True, load_tokenizer=True):
        """
        Initialize the text preprocessor.
        
        Args:
            model_name: Transformer model name for tokenization
            download_nltk: Whether to download NLTK data automatically
            load_tokenizer: Whether to load the transformer tokenizer
        """
        logger.info(f"Initializing text preprocessor with {model_name}")
        
        self.tokenizer = None
        if load_tokenizer:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                logger.info("Tokenizer loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load tokenizer: {e}")
                logger.info("Continuing without tokenizer (fine for traditional ML)")
        
        if download_nltk:
            logger.info("Downloading NLTK resources...")
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            
        self.stop_words = set(stopwords.words('english'))
        self.model_name = model_name
    
    def clean_text(self, text: str, aggressive_cleaning=False) -> str:
        """
        Clean and normalize text for sentiment analysis.
        
        Args:
            text: Input text to clean
            aggressive_cleaning: Apply more aggressive cleaning (removes numbers, short words)
        
        Returns:
            Cleaned and normalized text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Expand contractions
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will", "'d": " would",
            "'m": " am"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        if aggressive_cleaning:
            # Remove numbers and special characters
            text = re.sub(r'[^a-zA-Z\s]', ' ', text)
            # Remove single characters and short words
            text = re.sub(r'\b\w{1,2}\b', ' ', text)
        else:
            # Keep meaningful punctuation for sentiment
            text = re.sub(r'[^\w\s!?.,]', ' ', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def remove_stopwords(self, text: str) -> str:
        """
        Remove common English stopwords while preserving sentiment-critical words.
        
        Args:
            text: Input text
            
        Returns:
            Text with stopwords removed
        """
        # Preserve sentiment-critical stopwords
        sentiment_stopwords = {'not', 'no', 'never', 'nothing', 'neither', 'nobody', 'none'}
        filtered_stopwords = self.stop_words - sentiment_stopwords
        
        words = text.split()
        filtered_words = [word for word in words if word not in filtered_stopwords]
        return ' '.join(filtered_words)
    
    def preprocess_batch(self, texts: List[str], clean=True, remove_stops=False) -> List[str]:
        """
        Process a batch of texts efficiently.
        
        Args:
            texts: List of texts to process
            clean: Whether to apply text cleaning
            remove_stops: Whether to remove stopwords
        
        Returns:
            List of processed texts
        """
        logger.info(f"Processing batch of {len(texts)} texts...")
        
        processed_texts = []
        for text in texts:
            if clean:
                text = self.clean_text(text)
            if remove_stops:
                text = self.remove_stopwords(text)
            processed_texts.append(text)
        
        logger.info("Batch processing complete")
        return processed_texts
    
    def tokenize_for_bert(self, texts: Union[str, List[str]], max_length=512, padding=True):
        """
        Tokenize texts for BERT-based models.
        
        Args:
            texts: Single text or list of texts to tokenize
            max_length: Maximum sequence length for tokenization
            padding: Whether to pad sequences to max_length
        
        Returns:
            Dictionary containing tokenized inputs (input_ids, attention_mask)
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not loaded. Initialize with load_tokenizer=True for BERT models.")
            
        if isinstance(texts, str):
            texts = [texts]
        
        logger.info(f"Tokenizing {len(texts)} texts for {self.model_name}...")
        
        try:
            encoded = self.tokenizer(
                texts,
                padding=padding,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_attention_mask=True
            )
            
            logger.info(f"Tokenization complete. Shape: {encoded['input_ids'].shape}")
            return encoded
            
        except Exception as e:
            logger.error(f"Tokenization failed: {e}")
            raise
    
    def get_text_stats(self, texts: List[str]) -> dict:
        """
        Calculate statistical information about text data.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            Dictionary containing text statistics
        """
        if not texts:
            return {}
        
        lengths = [len(text.split()) for text in texts]
        char_lengths = [len(text) for text in texts]
        
        stats = {
            'total_texts': len(texts),
            'avg_word_length': sum(lengths) / len(lengths),
            'max_word_length': max(lengths),
            'min_word_length': min(lengths),
            'avg_char_length': sum(char_lengths) / len(char_lengths),
            'total_words': sum(lengths)
        }
        
        return stats