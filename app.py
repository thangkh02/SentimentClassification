"""
Streamlit Web App for Vietnamese Sentiment Classification
"""
import streamlit as st
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.predict import SentimentPredictor
from src.config import CLASS_LABELS, LABEL_REVERSE_MAPPING

# Page configuration
st.set_page_config(
    page_title="Vietnamese Sentiment Classification",

    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        color: #1f77b4;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .sub-header {
        color: #666;
        font-size: 1.1em;
        margin-bottom: 20px;
    }
    .prediction-box {
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .pos {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
    }
    .neu {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
    }
    .neg {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
@st.cache_resource
def load_predictor(feature_method, model_type, use_dictionary):
    """Load predictor with caching"""
    try:
        predictor = SentimentPredictor(
            feature_method=feature_method,
            model_name=model_type,
            use_dictionary=use_dictionary
        )
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def get_sentiment_color(prediction):
    """Get color based on sentiment"""
    if prediction == "POS":
        return "pos"
    elif prediction == "NEG":
        return "neg"
    else:
        return "neu"

def get_sentiment_emoji(prediction):
    """Get emoji based on sentiment"""
    if prediction == "POS":
        return "😊"
    elif prediction == "NEG":
        return "😢"
    else:
        return "😐"

# Sidebar configuration
st.sidebar.markdown("## Configuration")

feature_method = st.sidebar.selectbox(
    "Feature Method",
    ["tfidf", "bow", "phobert"],
    help="Feature extraction method"
)

model_type = st.sidebar.selectbox(
    "Model Type",
    ["svm", "nb"],
    help="Classification model"
)

use_dictionary = st.sidebar.checkbox(
    "Use Vietnamese Dictionary",
    value=False,
    help="Filter tokens using Vietnamese dictionary"
)

return_probabilities = st.sidebar.checkbox(
    "Show Probabilities",
    value=True,
    help="Display prediction probabilities"
)

# Load predictor
predictor = load_predictor(feature_method, model_type, use_dictionary)

if predictor is None:
    st.error("Failed to load model. Please check configuration.")
    st.stop()

# Main content
st.markdown('<div class="main-header">Vietnamese Sentiment Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Phân loại cảm xúc tiếng Việt</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["Single Text", "Batch CSV", "About"])

# Tab 1: Single Text Prediction
with tab1:
    st.subheader("Dự Đoán Cảm Xúc - Single Text Prediction")
    
    input_mode = st.radio(
        "Input Mode",
        ["Text Input", "Examples"],
        horizontal=True
    )
    
    if input_mode == "Text Input":
        user_text = st.text_area(
            "Enter Vietnamese text to analyze",
            placeholder="Nhập đoạn text tiếng Việt để phân loại cảm xúc...",
            height=150
        )
        
        if st.button("Predict", key="predict_single", type="primary"):
            if user_text.strip():
                with st.spinner("Processing..."):
                    try:
                        prediction, probabilities = predictor.predict(
                            user_text,
                            return_probabilities=return_probabilities
                        )
                        
                        # Display prediction
                        col1, col2, col3 = st.columns([1, 2, 1])
                        
                        with col1:
                            emoji = get_sentiment_emoji(prediction)
                            st.write(f"### {emoji}")
                        
                        with col2:
                            color_class = get_sentiment_color(prediction)
                            sentiment_text = {
                                "POS": "Positive (Tích cực)",
                                "NEG": "Negative (Tiêu cực)",
                                "NEU": "Neutral (Trung lập)"
                            }.get(prediction, prediction)
                            
                            st.markdown(
                                f'<div class="prediction-box {color_class}"><h3>{sentiment_text}</h3></div>',
                                unsafe_allow_html=True
                            )
                        
                        with col3:
                            # Calculate max confidence from probabilities
                            if probabilities and return_probabilities:
                                confidence_val = max(probabilities.values()) * 100
                            else:
                                confidence_val = 100
                            st.write(f"### {confidence_val:.1f}%")
                        
                        # Display probabilities
                        if probabilities and return_probabilities:
                            st.subheader("Probabilities Distribution")
                            
                            # Extract probabilities for each class
                            proba_data = {}
                            for label in CLASS_LABELS:
                                if label in probabilities:
                                    proba_data[label] = probabilities[label]
                                else:
                                    proba_data[label] = 0
                            
                            # Create dataframe for chart
                            proba_df = pd.DataFrame(
                                list(proba_data.items()),
                                columns=['Sentiment', 'Probability']
                            )
                            
                            # Display as bar chart
                            st.bar_chart(
                                data=proba_df.set_index('Sentiment'),
                                height=300,
                                use_container_width=True
                            )
                            
                            # Display as table
                            col1, col2, col3 = st.columns(3)
                            for idx, (label, prob) in enumerate(sorted(proba_data.items(), 
                                                                       key=lambda x: x[1], 
                                                                       reverse=True)):
                                col = [col1, col2, col3][idx]
                                with col:
                                    st.metric(label, f"{prob:.2%}")
                    
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
            else:
                st.warning("Please enter some text first.")
    
    else:  # Examples mode
        examples = {
            "Tích cực (Positive)": [
                "Sản phẩm này rất tuyệt vời, tôi rất hài lòng!",
                "Dịch vụ khách hàng tuyệt vời, nhanh chóng và hiệu quả.",
                "Chất lượng sản phẩm vượt mong đợi của tôi."
            ],
            "Trung lập (Neutral)": [
                "Sản phẩm có màu xanh.",
                "Giá là 500k.",
                "Nó được giao trong 3 ngày."
            ],
            "Tiêu cực (Negative)": [
                "Sản phẩm này rất tệ, chất lượng kém.",
                "Tôi rất thất vọng với dịch vụ này.",
                "Không đáng đồng tiền, sẽ không mua lại."
            ]
        }
        
        for category, texts in examples.items():
            st.subheader(category)
            for i, example_text in enumerate(texts, 1):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"{i}. {example_text}")
                with col2:
                    if st.button("Predict", key=f"example_{category}_{i}"):
                        with st.spinner("Processing..."):
                            try:
                                prediction, probabilities = predictor.predict(
                                    example_text,
                                    return_probabilities=return_probabilities
                                )
                                emoji = get_sentiment_emoji(prediction)
                                st.success(f"{emoji} {prediction}")
                            except Exception as e:
                                st.error(f"Error: {e}")

# Tab 2: Batch CSV Prediction
with tab2:
    st.subheader("Dự Đoán Hàng Loạt - Batch CSV Prediction")
    
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        help="CSV file should have a text column"
    )
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df = pd.read_csv(uploaded_file, encoding='utf-8')
            
            st.write("**Data Preview:**")
            st.dataframe(df.head())
            
            # Select text column
            columns = df.columns.tolist()
            text_column = st.selectbox(
                "Select text column",
                columns,
                help="Column containing texts to analyze"
            )
            
            if st.button("Process Batch", type="primary"):
                with st.spinner(f"Processing {len(df)} texts..."):
                    try:
                        # Make predictions
                        df_results = predictor.predict_batch_file(
                            input_file=uploaded_file,
                            output_file=None,
                            text_column=text_column
                        )
                        
                        # Display results
                        st.success(f"Successfully processed {len(df_results)} texts!")
                        
                        # Show results
                        st.write("**Prediction Results:**")
                        st.dataframe(df_results)
                        
                        # Statistics
                        st.subheader("Statistics")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        if 'predicted_sentiment' in df_results.columns:
                            sentiment_counts = df_results['predicted_sentiment'].value_counts()
                            
                            with col1:
                                pos_count = sentiment_counts.get('POS', 0)
                                st.metric("Positive", pos_count, f"{pos_count/len(df_results)*100:.1f}%")
                            
                            with col2:
                                neu_count = sentiment_counts.get('NEU', 0)
                                st.metric("Neutral", neu_count, f"{neu_count/len(df_results)*100:.1f}%")
                            
                            with col3:
                                neg_count = sentiment_counts.get('NEG', 0)
                                st.metric("Negative", neg_count, f"{neg_count/len(df_results)*100:.1f}%")
                            
                            # Pie chart
                            st.subheader("Distribution")
                            st.pie_chart(sentiment_counts)
                        
                        # Download results
                        csv_buffer = df_results.to_csv(index=False, encoding='utf-8')
                        st.download_button(
                            label="Download Results",
                            data=csv_buffer,
                            file_name="sentiment_predictions.csv",
                            mime="text/csv"
                        )
                    
                    except Exception as e:
                        st.error(f"Error processing batch: {e}")
        
        except Exception as e:
            st.error(f"Error reading CSV file: {e}")

# Tab 3: About
with tab3:
    st.subheader("About This Project")
    
    st.markdown("""
    ### Vietnamese Sentiment Classification
    
    Hệ thống phân loại cảm xúc tiếng Việt hoàn chỉnh sử dụng Machine Learning.
    
    #### Features
    - **Single Text Prediction**: Phân loại cảm xúc của một đoạn text
    - **Batch Processing**: Xử lý hàng loạt texts từ file CSV
    - **Multiple Methods**: Hỗ trợ BoW, TF-IDF, PhoBERT
    - **Multiple Models**: Naive Bayes và SVM
    - **Probability Display**: Hiển thị xác suất cho mỗi class
    
    #### Supported Sentiments
    - **POS (Positive)** - Tích cực
    - **NEU (Neutral)** - Trung lập
    - **NEG (Negative)** - Tiêu cực
    
    #### Model Information
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**Feature Method**: {feature_method}")
    with col2:
        st.info(f"**Model Type**: {model_type}")
    
    st.markdown("""
    #### Performance Benchmarks
    
    | Method | Model | F1-Score |
    |--------|-------|----------|
    | TF-IDF | SVM | 0.83 |
    | PhoBERT | SVM | 0.87 |
    | BoW | SVM | 0.80 |
    
    #### Documentation
    - See README.md for installation and usage guide
    - Check QUICKSTART.md for quick start
    - View USAGE_EXAMPLES.md for code examples
    """)
