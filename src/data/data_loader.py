"""
Professional data loader for IMDB movie reviews dataset.
Works with downloaded CSV files from Kaggle or other sources.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IMDBDataLoader:
    """
    Data loader for IMDB movie reviews dataset.
    Expects a downloaded CSV file in the data directory.
    """
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.dataset = None
    def _create_comprehensive_sample(self):
        """Create a comprehensive sample dataset with realistic movie reviews."""
        
        positive_reviews = [
            "This movie was absolutely fantastic! The acting was superb and the storyline kept me engaged throughout.",
            "Amazing cinematography and brilliant performances by all actors. A true masterpiece of modern cinema.",
            "One of the best films I've ever seen. Highly recommended for anyone who appreciates great storytelling.",
            "Excellent direction and outstanding visual effects. The plot was compelling and well-executed.",
            "Brilliant acting and emotional depth throughout. This film really touched my heart and made me think.",
            "Masterpiece of cinema with stunning visuals and incredible attention to detail in every scene.",
            "Outstanding film that exceeded all my expectations. The character development was phenomenal.",
            "Incredible story with perfect execution. Every scene was beautifully crafted and meaningful.",
            "Wonderful movie with great character development and an engaging plot that keeps you guessing.",
            "Superb acting and amazing plot twists. This film is a perfect example of excellent filmmaking.",
            "Fantastic film with excellent cinematography and a soundtrack that perfectly complements the story.",
            "Great movie with outstanding performances from the entire cast. Truly a work of art.",
            "Brilliant direction and superb acting make this one of the most memorable films of the year.",
            "Amazing story with perfect casting. Every actor brought their character to life beautifully.",
            "Excellent film with great visual effects and a compelling narrative that stays with you long after.",
            "This is cinema at its finest. Beautiful storytelling combined with exceptional performances.",
            "Remarkable film with outstanding direction and cinematography. A true feast for the eyes and mind.",
            "Incredible movie that perfectly balances drama, emotion, and entertainment. Absolutely loved it.",
            "Phenomenal acting and a gripping storyline make this a must-watch film for everyone.",
            "Extraordinary film with beautiful visuals and a powerful message. Highly recommended viewing."
        ]
        
        negative_reviews = [
            "Terrible movie. Complete waste of time and money. The plot made no sense whatsoever.",
            "Boring plot with poor character development. I couldn't wait for it to end.",
            "Disappointing sequel that doesn't live up to the original. Lacks creativity and originality.",
            "Confusing storyline that makes no sense. The director clearly had no vision for this film.",
            "Poorly written script with terrible dialogue. The actors seemed uncomfortable with their roles.",
            "Not worth watching. Very disappointing and fails to deliver on its promises.",
            "Boring and predictable plot with no surprises. I've seen this story a hundred times before.",
            "Awful acting and terrible direction. This film is an insult to the intelligence of viewers.",
            "Waste of time with a poor storyline that goes nowhere. Completely forgettable experience.",
            "Disappointing film with bad acting and a confusing plot that never comes together.",
            "Terrible script and poor execution throughout. Even good actors couldn't save this mess.",
            "Boring movie with no redeeming qualities. I regret spending money on this disaster.",
            "Poor acting and a confusing plot that makes no logical sense. Avoid at all costs.",
            "Disappointing film that fails to deliver anything meaningful or entertaining.",
            "Terrible movie with awful dialogue and wooden performances from the entire cast.",
            "Completely boring and uninspired. This film lacks any creativity or original thought.",
            "Poorly made film with terrible pacing and a story that drags on forever without purpose.",
            "Awful movie that wastes the talent of its actors with a ridiculous and poorly written script.",
            "Disappointing and forgettable film that brings nothing new to the table. Skip this one.",
            "Terrible direction and poor storytelling make this one of the worst films I've ever seen."
        ]
        
        # Create dataset with labels
        dataset = []
        
        # Add positive reviews (label = 1)
        for review in positive_reviews * 25:  # Multiply to get more samples
            dataset.append({
                'review': review,
                'sentiment': 'positive',
                'label': 1
            })
        
        # Add negative reviews (label = 0)  
        for review in negative_reviews * 25:  # Multiply to get more samples
            dataset.append({
                'review': review,
                'sentiment': 'negative', 
                'label': 0
            })
        
        # Shuffle the dataset
        import numpy as np
        np.random.seed(42)
        np.random.shuffle(dataset)
        
        logger.info(f"Created comprehensive sample dataset with {len(dataset)} reviews")
        return dataset
        
    def load_imdb_dataset(self):
        """
        Load IMDB dataset from downloaded CSV file.
        
        Expected file formats:
        1. Pre-split train.csv and test.csv files
        2. Single IMDB Dataset.csv file (from Kaggle)
        
        Returns:
            Dictionary with train and test DataFrames
        """
        logger.info("Loading IMDB dataset from local files...")
        
        train_path = self.data_dir / "train.csv"
        test_path = self.data_dir / "test.csv"
        kaggle_path = self.data_dir / "IMDB Dataset.csv"
        kaggle_path_underscore = self.data_dir / "IMDB_Dataset.csv"
        
        # Option 1: Load pre-split files
        if train_path.exists() and test_path.exists():
            logger.info("Found pre-split train/test files")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            
        # Option 2: Load and split Kaggle file
        elif kaggle_path.exists():
            logger.info("Found IMDB Dataset.csv, splitting into train/test...")
            df = pd.read_csv(kaggle_path)
        elif kaggle_path_underscore.exists():
            logger.info("Found IMDB_Dataset.csv, splitting into train/test...")
            df = pd.read_csv(kaggle_path_underscore)
            
            # Convert sentiment to numeric labels if needed
            if 'sentiment' in df.columns:
                df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})
                df = df.rename(columns={'review': 'text'})
            
            # Split into train and test
            train_df, test_df = train_test_split(
                df, test_size=0.2, random_state=42, stratify=df['label']
            )
            
            # Save the splits for future use
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            logger.info("Saved train/test splits for future use")
            
        else:
            raise FileNotFoundError(
                f"No dataset found in {self.data_dir}. "
                f"Please place 'IMDB Dataset.csv' or 'IMDB_Dataset.csv' in the data folder. "
                f"Download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
            )
        
        # Ensure consistent column names
        if 'review' in train_df.columns:
            train_df = train_df.rename(columns={'review': 'text'})
            test_df = test_df.rename(columns={'review': 'text'})
        
        self.dataset = {
            'train': train_df,
            'test': test_df
        }
        
        logger.info(f"Successfully loaded {len(train_df)} training samples")
        logger.info(f"Successfully loaded {len(test_df)} test samples")
        
        return self.dataset
    
    def prepare_data(self, validation_split=0.2, random_seed=42, sample_size=None):
        """
        Prepare train, validation, and test data splits.
        
        Args:
            validation_split: Proportion of training data to use for validation (default: 0.2)
            random_seed: Random seed for reproducible results (default: 42)
            sample_size: Number of samples to use for quick experiments (optional)
        
        Returns:
            tuple: (train_df, validation_df, test_df) as pandas DataFrames
        """
        if self.dataset is None:
            logger.info("Dataset not loaded. Loading now...")
            self.load_imdb_dataset()
            
        logger.info("Preparing data splits...")
        train_df = self.dataset['train'].copy()
        test_df = self.dataset['test'].copy()
        
        if sample_size:
            logger.info(f"Sampling {sample_size} examples for experimentation")
            train_df = train_df.sample(n=min(sample_size, len(train_df)), random_state=random_seed)
            test_df = test_df.sample(n=min(sample_size//4, len(test_df)), random_state=random_seed)
        
        logger.info(f"Creating {validation_split*100}% validation split...")
        train_df, val_df = train_test_split(
            train_df, 
            test_size=validation_split, 
            random_state=random_seed, 
            stratify=train_df['label']
        )
        
        logger.info("Data splits prepared:")
        logger.info(f"  Training: {len(train_df)} samples")
        logger.info(f"  Validation: {len(val_df)} samples") 
        logger.info(f"  Test: {len(test_df)} samples")
        
        return train_df, val_df, test_df
    
    def get_sample_reviews(self, n=5):
        """
        Get sample reviews for data exploration and analysis.
        
        Args:
            n: Number of sample reviews to return
            
        Returns:
            List of dictionaries containing sample review data
        """
        if self.dataset is None:
            self.load_imdb_dataset()
            
        train_df = self.dataset['train']
        samples = []
        
        for i in range(min(n, len(train_df))):
            row = train_df.iloc[i]
            sentiment = "Positive" if row['label'] == 1 else "Negative"
            text = row['text']
            
            samples.append({
                'text': text[:200] + "..." if len(text) > 200 else text,
                'sentiment': sentiment,
                'length': len(text)
            })
        
        return samples