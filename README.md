# IMDB Sentiment Analysis

A professional sentiment analysis system for classifying IMDB movie reviews as positive or negative using machine learning techniques. Features multiple trained models, REST API, and interactive web interface.

## 🎯 Project Highlights

- **3 Trained Models**: Logistic Regression (86.6% accuracy), Naive Bayes, Random Forest
- **Full-Stack Implementation**: FastAPI backend + Streamlit frontend
- **Real Dataset**: 50,000 IMDB movie reviews from Kaggle
- **Production Ready**: Professional code architecture with proper error handling
- **Interactive Demo**: Web interface for real-time sentiment prediction

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### 1. Get the Dataset
Download the IMDB dataset from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place `IMDB Dataset.csv` in the `data/` folder.

### 2. Train Models
```bash
# Train all models (recommended)
python src/train.py --model logistic_regression
python src/train.py --model naive_bayes  
python src/train.py --model random_forest

# Or train with sample data for quick testing
python src/train.py --model logistic_regression --sample_size 5000
```

### 3. Test Predictions
```bash
python src/predict.py --text "This movie was amazing!" --model logistic_regression
```

### 4. Run the Web Application

**Terminal 1 - Start API:**
```bash
python api/main.py
```

**Terminal 2 - Start Frontend:**
```bash
streamlit run frontend/streamlit_app.py
```

Then visit:
- **Web Interface**: http://localhost:8501
- **API Documentation**: http://localhost:8000/docs

## 📊 Model Performance

| Model | Accuracy | Speed | Best For |
|-------|----------|-------|----------|
| Logistic Regression | 86.6% | ~1ms | Production use, reliable baseline |
| Naive Bayes | ~85% | ~1ms | Fast training, good with text |
| Random Forest | ~87% | ~50ms | Ensemble method, robust predictions |

## 🏗️ Project Structure

```
sentiment-analysis-imdb/
├── src/                          # Core ML pipeline
│   ├── data/                     # Data loading and preprocessing
│   │   ├── data_loader.py        # IMDB dataset handling
│   │   └── preprocessor.py       # Text preprocessing & tokenization
│   ├── models/                   # Model implementations
│   │   ├── bert_model.py         # BERT classifier (ready for future use)
│   │   └── traditional_models.py # Scikit-learn models
│   ├── evaluation/               # Model evaluation
│   │   └── metrics.py            # Performance metrics & visualization
│   ├── train.py                  # Training script
│   └── predict.py                # Inference script
├── api/                          # FastAPI REST API
│   └── main.py                   # API endpoints and model serving
├── frontend/                     # Streamlit web interface
│   └── streamlit_app.py          # Interactive demo application
├── data/                         # Dataset storage
├── saved_models/                 # Trained model files
├── notebooks/                    # Jupyter notebooks
└── requirements.txt              # Python dependencies
```

## 🌐 API Endpoints

- `GET /`: API information and health status
- `GET /models`: List available trained models
- `POST /predict`: Single text sentiment prediction
- `POST /predict/batch`: Batch sentiment prediction (up to 100 texts)
- `POST /analyze`: Comprehensive analysis with text statistics

## 🎮 Usage Examples

### Command Line
```bash
# Single prediction
python src/predict.py --text "Fantastic movie with great acting!" --model logistic_regression

# Different models
python src/predict.py --text "Boring film" --model naive_bayes
```

### Python API
```python
import requests

# Single prediction
response = requests.post("http://localhost:8000/predict", 
                        json={"text": "Amazing movie!", "model_name": "logistic_regression"})
print(response.json())

# Batch prediction
response = requests.post("http://localhost:8000/predict/batch",
                        json={"texts": ["Great film!", "Terrible movie!"], 
                              "model_name": "logistic_regression"})
```

### Web Interface Features
- **Model Selection**: Switch between trained models
- **Real-time Prediction**: Instant sentiment analysis
- **Confidence Scores**: Visual confidence gauges
- **Batch Analysis**: Analyze multiple reviews at once
- **Analysis History**: Track previous predictions
- **Keyword Analysis**: See positive/negative keywords found

## 🔧 Advanced Features

### Training with Custom Parameters
```bash
# Train with specific sample size
python src/train.py --model logistic_regression --sample_size 10000

# Train BERT model (requires GPU for reasonable speed)
python src/train.py --model bert --epochs 3 --batch_size 16
```

### Model Comparison
The system automatically loads all trained models and allows switching between them in the web interface to compare predictions on the same text.

## 📈 Performance Insights

**Top Predictive Features (Logistic Regression):**
1. "bad" (negative indicator)
2. "worst" (negative indicator)  
3. "great" (positive indicator)
4. "best" (positive indicator)
5. "excellent" (positive indicator)

**Model Characteristics:**
- **Logistic Regression**: Most reliable, handles edge cases well
- **Naive Bayes**: Very fast, good with clear positive/negative language
- **Random Forest**: More complex decisions, sometimes overconfident

## 🛠️ Development

### Adding New Models
1. Implement model in `src/models/`
2. Add training logic in `src/train.py`
3. Models are automatically detected by the API

### Extending the API
- Add new endpoints in `api/main.py`
- Models are loaded automatically from `saved_models/` directory

## 📋 Requirements

- Python 3.8+
- 4GB+ RAM (for full dataset)
- Internet connection (for initial model downloads)

## 🎓 Educational Value

This project demonstrates:
- **ML Pipeline**: Data loading → Preprocessing → Training → Evaluation
- **Model Comparison**: Multiple algorithms on the same task
- **Production Deployment**: API + Frontend architecture
- **Best Practices**: Clean code, error handling, documentation

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Saawez Ali** - [saawezali](https://www.github.com/saawezali/)

## 🙏 Acknowledgments

- IMDB dataset from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- Hugging Face Transformers library
- FastAPI and Streamlit frameworks

---

**Built with**: Python, scikit-learn, Transformers, FastAPI, Streamlit