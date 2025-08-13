"""
Setup script for IMDB Sentiment Analysis project.
Run this after downloading the IMDB dataset.
"""
import subprocess
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_dataset():
    """Check if the IMDB dataset exists."""
    data_dir = Path("data")
    dataset_files = [
        data_dir / "IMDB Dataset.csv",
        data_dir / "IMDB_Dataset.csv"
    ]
    
    for dataset_file in dataset_files:
        if dataset_file.exists():
            logger.info(f"✅ Found dataset: {dataset_file}")
            return True
    
    logger.error("❌ Dataset not found!")
    logger.info("Please download the IMDB dataset from:")
    logger.info("https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
    logger.info("And place 'IMDB Dataset.csv' in the data/ folder")
    return False

def install_requirements():
    """Install required packages."""
    try:
        logger.info("📦 Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        logger.info("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ Failed to install requirements: {e}")
        return False

def train_models():
    """Train the machine learning models."""
    models = ["logistic_regression", "naive_bayes", "random_forest"]
    
    for model in models:
        try:
            logger.info(f"🏋️ Training {model}...")
            result = subprocess.run([
                sys.executable, "src/train.py",
                "--model", model,
                "--sample_size", "5000"
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info(f"✅ {model} trained successfully")
            else:
                logger.error(f"❌ {model} training failed: {result.stderr}")
                return False
        except Exception as e:
            logger.error(f"❌ Error training {model}: {e}")
            return False
    
    return True

def test_system():
    """Test the trained system."""
    try:
        logger.info("🧪 Testing system...")
        result = subprocess.run([
            sys.executable, "src/predict.py",
            "--text", "This movie was fantastic!",
            "--model", "logistic_regression"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ System test passed")
            return True
        else:
            logger.error(f"❌ System test failed: {result.stderr}")
            return False
    except Exception as e:
        logger.error(f"❌ Error testing system: {e}")
        return False

def main():
    print("🎬 IMDB Sentiment Analysis - Setup")
    print("=" * 50)
    
    # Check dataset
    if not check_dataset():
        return 1
    
    # Install requirements
    if not install_requirements():
        return 1
    
    # Train models
    if not train_models():
        return 1
    
    # Test system
    if not test_system():
        return 1
    
    print("\n🎉 Setup completed successfully!")
    print("\n🚀 Next steps:")
    print("1. Start API: python api/main.py")
    print("2. Start Frontend: streamlit run frontend/streamlit_app.py")
    print("3. Visit: http://localhost:8501")
    
    return 0

if __name__ == "__main__":
    exit(main())