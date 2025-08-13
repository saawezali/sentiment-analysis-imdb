# Deployment Guide

## 🚀 Local Development Setup

### Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Train models (if not already done)
python setup.py

# Start API (Terminal 1)
python api/main.py

# Start Frontend (Terminal 2)
streamlit run frontend/streamlit_app.py
```

### Access Your Application
- **Web Interface**: http://localhost:8501
- **API Documentation**: http://localhost:8000/docs
- **API Health Check**: http://localhost:8000/health

## ☁️ Cloud Deployment Options

### Heroku (Simple Python Deployment)
1. Create `Procfile` in project root:
   ```
   web: python api/main.py
   ```
2. Deploy:
   ```bash
   heroku create your-app-name
   heroku config:set PYTHONPATH=.
   git push heroku main
   ```

### PythonAnywhere
1. Upload your project files
2. Set up virtual environment
3. Configure WSGI file to point to your FastAPI app
4. Set up scheduled tasks for model training

### Railway/Render
- Connect your GitHub repository
- Set build command: `pip install -r requirements.txt`
- Set start command: `python api/main.py`

## 🔧 Environment Variables

Create `.env` file for production:
```
API_HOST=0.0.0.0
API_PORT=8000
FRONTEND_PORT=8501
MODEL_PATH=saved_models/
DATA_PATH=data/
```

## 📊 Monitoring

### Health Checks
- API: `GET /health`
- Frontend: Check if Streamlit is responsive

### Logging
- API logs are written to stdout
- Configure log aggregation for production

### Metrics
- Track prediction latency
- Monitor model accuracy over time
- Set up alerts for errors

## 🔒 Security Considerations

### Production Checklist
- [ ] Remove debug mode
- [ ] Set up HTTPS
- [ ] Configure CORS properly
- [ ] Add rate limiting
- [ ] Implement authentication if needed
- [ ] Validate all inputs
- [ ] Set up monitoring and alerting

### API Security
```python
# Add to main.py for production
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["yourdomain.com"])
```

## 📈 Scaling

### Performance Tips
- Use model caching to avoid reloading models
- Implement request batching for multiple predictions
- Consider using faster models (Logistic Regression) for production

## 🔄 Simple CI/CD with GitHub Actions

### Automated Testing
```yaml
name: Test
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - run: pip install -r requirements.txt
      - run: python -m pytest tests/ # when you add tests
```

## 📱 Future Enhancements

### When You're Ready to Learn More
- **Containerization**: Docker for consistent deployments
- **Orchestration**: Kubernetes for scaling
- **Model Serving**: TensorFlow Serving, MLflow
- **Monitoring**: Prometheus, Grafana for production monitoring