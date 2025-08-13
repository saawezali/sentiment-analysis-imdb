# Contributing to IMDB Sentiment Analysis

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## 🚀 Getting Started

1. **Fork the repository**
2. **Clone your fork**:
   ```bash
   git clone https://github.com/saawezali/sentiment-analysis-imdb.git
   cd sentiment-analysis-imdb
   ```
3. **Set up the environment**:
   ```bash
   pip install -r requirements.txt
   python setup.py  # After adding the IMDB dataset
   ```

## 📋 Development Guidelines

### Code Style
- Follow PEP 8 for Python code
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and small

### Project Structure
- `src/`: Core ML pipeline code
- `api/`: FastAPI backend
- `frontend/`: Streamlit interface
- `tests/`: Unit tests (future enhancement)

### Adding New Models
1. Implement the model in `src/models/`
2. Add training logic in `src/train.py`
3. Update the API to recognize the new model
4. Test thoroughly

### Adding New Features
1. Create a feature branch: `git checkout -b feature/your-feature`
2. Implement your changes
3. Test the changes
4. Update documentation if needed
5. Submit a pull request

## 🧪 Testing

Before submitting changes:
1. Test the training pipeline: `python src/train.py --model logistic_regression --sample_size 1000`
2. Test predictions: `python src/predict.py --text "Test review" --model logistic_regression`
3. Test the API: Start `python api/main.py` and visit `http://localhost:8000/docs`
4. Test the frontend: `streamlit run frontend/streamlit_app.py`

## 📝 Pull Request Process

1. Ensure your code follows the style guidelines
2. Update the README.md if you've added new features
3. Make sure all tests pass
4. Write a clear description of your changes
5. Link any relevant issues

## 🐛 Bug Reports

When reporting bugs, please include:
- Python version
- Operating system
- Steps to reproduce
- Expected vs actual behavior
- Error messages (if any)

## 💡 Feature Requests

For new features:
- Describe the feature and its benefits
- Provide use cases
- Consider implementation complexity
- Check if it aligns with project goals

## 🎯 Areas for Contribution

- **New Models**: BERT, ensemble methods, custom architectures
- **Evaluation**: More comprehensive metrics and visualizations
- **Frontend**: UI/UX improvements, new features
- **API**: Additional endpoints, better error handling
- **Documentation**: Tutorials, examples, API docs
- **Testing**: Unit tests, integration tests
- **Performance**: Optimization, caching, async processing
- **Deployment**: Docker, cloud deployment guides

## 📚 Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [Transformers Documentation](https://huggingface.co/docs/transformers/)

## 📞 Questions?

Feel free to open an issue for questions or discussions about the project!

Thank you for contributing! 🎉