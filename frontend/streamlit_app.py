"""
Professional Streamlit frontend for IMDB sentiment analysis.
Provides an intuitive interface for analyzing movie review sentiments.
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
from typing import List, Dict
import json

# Page configuration
st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        color: #28a745;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #dc3545;
        font-weight: bold;
    }
    .confidence-high {
        color: #28a745;
    }
    .confidence-medium {
        color: #ffc107;
    }
    .confidence-low {
        color: #dc3545;
    }
    .stAlert > div {
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
API_BASE_URL = "http://localhost:8000"

def call_api(endpoint: str, data: dict = None, method: str = "GET"):
    """Make API calls with error handling"""
    try:
        url = f"{API_BASE_URL}{endpoint}"
        if method == "POST":
            response = requests.post(url, json=data, timeout=30)
        else:
            response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            return response.json(), None
        else:
            return None, f"API Error: {response.status_code}"
    except requests.exceptions.ConnectionError:
        return None, "Cannot connect to API. Make sure the backend is running!"
    except requests.exceptions.Timeout:
        return None, "Request timed out. Please try again."
    except Exception as e:
        return None, f"Error: {str(e)}"

@st.cache_data(ttl=30)  # Cache for 30 seconds
def get_available_models():
    """Get list of available models from API"""
    result, error = call_api("/models")
    if result:
        return [model['name'] for model in result]
    return ['logistic_regression', 'naive_bayes', 'random_forest']  # Default fallback to actual models

def create_confidence_gauge(confidence: float, sentiment: str):
    """Create a beautiful confidence gauge"""
    color = "#28a745" if sentiment == "positive" else "#dc3545"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Confidence Score", 'font': {'size': 20}},
        delta={'reference': 50, 'increasing': {'color': color}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgray'},
                {'range': [50, 80], 'color': 'yellow'},
                {'range': [80, 100], 'color': 'lightgreen'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        font={'color': "darkblue", 'family': "Arial"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    
    return fig

def create_sentiment_history_chart(history: List[Dict]):
    """Create a chart showing sentiment analysis history"""
    if not history:
        return None
    
    df = pd.DataFrame(history)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['sentiment_numeric'] = df['sentiment'].map({'positive': 1, 'negative': -1})
    
    fig = px.scatter(
        df, 
        x='timestamp', 
        y='confidence',
        color='sentiment',
        size='confidence',
        hover_data=['text_preview'],
        title="Sentiment Analysis History",
        color_discrete_map={'positive': '#28a745', 'negative': '#dc3545'}
    )
    
    fig.update_layout(
        height=400,
        xaxis_title="Time",
        yaxis_title="Confidence",
        showlegend=True
    )
    
    return fig

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

if 'api_status' not in st.session_state:
    st.session_state.api_status = None

# Header
st.markdown('<h1 class="main-header">IMDB Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("### Sentiment analysis for movie reviews using traditional machine learning models")

# Sidebar
with st.sidebar:
    st.header("Settings")
    
    # Check API status
    if st.button("Check API Status"):
        result, error = call_api("/health")
        if result:
            st.session_state.api_status = "API is running"
            st.success(st.session_state.api_status)
            st.json(result)
        else:
            st.session_state.api_status = error
            st.error(error)
    
    if st.session_state.api_status:
        st.info(st.session_state.api_status)
    
    # Model selection
    st.subheader("Model Selection")
    available_models = get_available_models()
    selected_model = st.selectbox(
        "Choose a model:",
        available_models,
        help="Different models have different strengths and speeds"
    )
    
    # Analysis options
    st.subheader("Analysis Options")
    show_detailed_analysis = st.checkbox("Show detailed analysis", value=True)
    show_keywords = st.checkbox("Show keyword analysis", value=True)
    
    # History management
    st.subheader("History")
    if st.button("Clear History"):
        st.session_state.analysis_history = []
        st.success("History cleared!")
    
    st.write(f"Total analyses: {len(st.session_state.analysis_history)}")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Enter Your Movie Review")
    
    # Text input options
    input_method = st.radio(
        "Choose input method:",
        ["Type review", "Upload file", "Use example"],
        horizontal=True
    )
    
    user_input = ""
    
    if input_method == "Type review":
        user_input = st.text_area(
            "Enter your movie review:",
            placeholder="Type your honest movie review here... The more detailed, the better the analysis!",
            height=200,
            help="Write a detailed review for better sentiment analysis"
        )
    
    elif input_method == "Upload file":
        uploaded_file = st.file_uploader(
            "Upload a text file with your review",
            type=['txt'],
            help="Upload a .txt file containing your movie review"
        )
        if uploaded_file:
            user_input = str(uploaded_file.read(), "utf-8")
            st.text_area("Uploaded content:", user_input, height=150, disabled=True)
    
    elif input_method == "Use example":
        examples = {
            "Positive Review": "This movie was absolutely fantastic! The acting was superb, the plot was engaging, and the cinematography was breathtaking. I would definitely recommend this to anyone looking for a great film experience.",
            "Negative Review": "I was really disappointed with this movie. The plot was confusing, the acting felt forced, and it was way too long. I wouldn't recommend wasting your time on this one.",
            "Mixed Review": "The movie had some good moments with decent special effects, but the story was predictable and some of the dialogue felt awkward. It's an okay watch if you have nothing else to do."
        }
        
        selected_example = st.selectbox("Choose an example:", list(examples.keys()))
        user_input = examples[selected_example]
        st.text_area("Example review:", user_input, height=100, disabled=True)

with col2:
    st.subheader("Quick Stats")
    
    if user_input:
        word_count = len(user_input.split())
        char_count = len(user_input)
        
        st.metric("Word Count", word_count)
        st.metric("Character Count", char_count)
        
        # Text quality indicators
        if word_count < 10:
            st.warning("Very short review - results may be less accurate")
        elif word_count > 500:
            st.info("Long review - great for detailed analysis!")
        else:
            st.success("Good review length for analysis")

# Analysis section
st.subheader("Analysis Results")

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    if user_input.strip():
        with st.spinner("Analyzing sentiment... This may take a moment!"):
            # Prepare API request
            request_data = {
                "text": user_input,
                "model_name": selected_model
            }
            
            # Choose endpoint based on options
            endpoint = "/analyze" if show_detailed_analysis else "/predict"
            
            # Make API call
            result, error = call_api(endpoint, request_data, "POST")
            
            if result:
                # Extract prediction data
                if show_detailed_analysis:
                    prediction = result['prediction']
                    text_analysis = result.get('text_analysis', {})
                    insights = result.get('insights', {})
                else:
                    prediction = result
                    text_analysis = {}
                    insights = {}
                
                sentiment = prediction['sentiment']
                confidence = prediction['confidence']
                processing_time = prediction['processing_time']
                model_used = prediction['model_used']
                
                # Display main results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    sentiment_class = "sentiment-positive" if sentiment == "positive" else "sentiment-negative"
                    st.markdown(f'<p class="{sentiment_class}">Sentiment: {sentiment.title()}</p>', unsafe_allow_html=True)
                
                with col2:
                    confidence_class = "confidence-high" if confidence > 0.8 else "confidence-medium" if confidence > 0.6 else "confidence-low"
                    st.markdown(f'<p class="{confidence_class}">Confidence: {confidence:.1%}</p>', unsafe_allow_html=True)
                
                with col3:
                    st.write(f"Processed in {processing_time:.3f}s")
                    st.write(f"Model: {model_used}")
                
                # Confidence gauge
                st.plotly_chart(create_confidence_gauge(confidence, sentiment), use_container_width=True)
                
                # Detailed analysis
                if show_detailed_analysis and text_analysis:
                    st.subheader("Detailed Analysis")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Text Statistics:**")
                        st.write(f"- Word count: {text_analysis.get('word_count', 'N/A')}")
                        st.write(f"- Character count: {text_analysis.get('character_count', 'N/A')}")
                        st.write(f"- Text length: {text_analysis.get('text_length_category', 'N/A')}")
                    
                    with col2:
                        st.write("**Analysis Insights:**")
                        st.write(f"- Keyword alignment: {insights.get('keyword_sentiment_alignment', 'N/A')}")
                        st.write(f"- Confidence level: {insights.get('confidence_level', 'N/A')}")
                
                # Keyword analysis
                if show_keywords and text_analysis:
                    positive_keywords = text_analysis.get('positive_keywords_found', [])
                    negative_keywords = text_analysis.get('negative_keywords_found', [])
                    
                    if positive_keywords or negative_keywords:
                        st.subheader("Keyword Analysis")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if positive_keywords:
                                st.success(f"**Positive keywords found:** {', '.join(positive_keywords)}")
                        
                        with col2:
                            if negative_keywords:
                                st.error(f"**Negative keywords found:** {', '.join(negative_keywords)}")
                
                # Add to history
                st.session_state.analysis_history.append({
                    'timestamp': pd.Timestamp.now(),
                    'text_preview': user_input[:50] + "..." if len(user_input) > 50 else user_input,
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'model_used': model_used
                })
                
                # Success message
                st.success("Analysis completed successfully!")
                
            else:
                st.error(error)
                st.info("Make sure the API server is running on http://localhost:8000")
    else:
        st.warning("Please enter a movie review to analyze!")

# Batch analysis section
st.subheader("Batch Analysis")
with st.expander("Analyze multiple reviews at once"):
    batch_input = st.text_area(
        "Enter multiple reviews (one per line):",
        placeholder="Review 1: This movie was great!\nReview 2: Not my favorite film...\nReview 3: Amazing cinematography!",
        height=150
    )
    
    if st.button("Analyze Batch", key="batch_analyze"):
        if batch_input.strip():
            reviews = [line.strip() for line in batch_input.split('\n') if line.strip()]
            
            if len(reviews) > 10:
                st.warning("Limited to 10 reviews per batch for demo purposes")
                reviews = reviews[:10]
            
            with st.spinner(f"Analyzing {len(reviews)} reviews..."):
                request_data = {
                    "texts": reviews,
                    "model_name": selected_model
                }
                
                result, error = call_api("/predict/batch", request_data, "POST")
                
                if result:
                    predictions = result['predictions']
                    total_time = result['total_processing_time']
                    avg_confidence = result['average_confidence']
                    
                    st.success(f"Analyzed {len(predictions)} reviews in {total_time:.2f}s")
                    st.info(f"Average confidence: {avg_confidence:.1%}")
                    
                    # Display results in a table
                    batch_results = []
                    for i, (review, pred) in enumerate(zip(reviews, predictions)):
                        batch_results.append({
                            'Review': review[:100] + "..." if len(review) > 100 else review,
                            'Sentiment': pred['sentiment'].title(),
                            'Confidence': f"{pred['confidence']:.1%}",
                            'Time (s)': f"{pred['processing_time']:.3f}"
                        })
                    
                    df = pd.DataFrame(batch_results)
                    st.dataframe(df, use_container_width=True)
                    
                    # Batch statistics
                    positive_count = sum(1 for pred in predictions if pred['sentiment'] == 'positive')
                    negative_count = len(predictions) - positive_count
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Positive Reviews", positive_count)
                    with col2:
                        st.metric("Negative Reviews", negative_count)
                    with col3:
                        st.metric("Positive Ratio", f"{positive_count/len(predictions):.1%}")
                
                else:
                    st.error(error)

# History section
if st.session_state.analysis_history:
    st.subheader("Analysis History")
    
    # Create and display history chart
    history_chart = create_sentiment_history_chart(st.session_state.analysis_history)
    if history_chart:
        st.plotly_chart(history_chart, use_container_width=True)
    
    # History table
    with st.expander("View detailed history"):
        history_df = pd.DataFrame(st.session_state.analysis_history)
        st.dataframe(history_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    "**IMDB Sentiment Analysis** | Built using Streamlit and FastAPI | "
)