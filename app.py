import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# Label mapping
label_map = {0: "benign", 1: "malignant", 2: "normal"}
color_map = {"benign": "#4CAF50", "malignant": "#F44336", "normal": "#2196F3"}

@st.cache_resource
def load_vgg16_model():
    base_model = VGG16(include_top=False, weights='imagenet', input_shape=(150, 150, 3))
    for layer in base_model.layers:
        layer.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(3, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)
    model.load_weights('model_vgg16.weights.h5')  # Make sure this file is in the same directory
    return model

model = load_vgg16_model()

# Custom CSS for creative design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
    }
    
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    .title-container {
        text-align: center;
        padding: 2rem;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        margin-bottom: 2rem;
    }
    
    .main-title {
        font-family: 'Poppins', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(45deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-family: 'Poppins', sans-serif;
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 1rem;
    }
    
    .upload-container {
        background: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
        margin: 2rem 0;
    }
    
    .result-container {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
        margin: 2rem 0;
    }
    
    .prediction-highlight {
        text-align: center;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        font-family: 'Poppins', sans-serif;
        font-size: 1.5rem;
        font-weight: 600;
    }
    
    .confidence-meter {
        background: linear-gradient(90deg, #ff6b6b, #feca57, #48dbfb, #0abde3);
        height: 10px;
        border-radius: 5px;
        margin: 1rem 0;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        font-weight: 600;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        border: none;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
    }
    
    .info-box {
        background: rgba(255, 255, 255, 0.8);
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="title-container">
    <div class="main-title">🔬 AI Breast Cancer Detection</div>
    <div class="subtitle">Advanced Ultrasound Image Analysis with Deep Learning</div>
    <div style="font-size: 1rem; color: #888;">Powered by VGG16 Transfer Learning • Accuracy > 90%</div>
</div>
""", unsafe_allow_html=True)

# Upload section
st.markdown("""
<div class="upload-container">
    <h3 style="font-family: 'Poppins', sans-serif; color: #333; margin-bottom: 1rem;">📁 Upload Your Ultrasound Image</h3>
    <p style="color: #666;">Supported formats: JPG, JPEG, PNG</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Image display
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="📸 Uploaded Ultrasound Image", use_container_width=True)
    
    # Preprocess the image
    img = image.resize((150, 150))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    
    # Predict
    with st.spinner("🔍 Analyzing image with AI..."):
        preds = model.predict(img_array)
        pred_class = np.argmax(preds, axis=1)[0]
        pred_label = label_map[pred_class]
        confidence = np.max(preds)
    
    # Results container
    st.markdown('<div class="result-container">', unsafe_allow_html=True)
    
    # Prediction highlight
    prediction_color = color_map[pred_label]
    st.markdown(f"""
    <div class="prediction-highlight" style="background: linear-gradient(135deg, {prediction_color}20, {prediction_color}40); border: 2px solid {prediction_color};">
        🎯 <strong>AI Prediction:</strong> <span style="color: {prediction_color}; font-size: 2rem;">{pred_label.upper()}</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Confidence meter
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"""
        <div style="text-align: center; margin: 1rem 0;">
            <h4>Confidence Level</h4>
            <div class="confidence-meter"></div>
            <h3 style="color: {prediction_color}; font-weight: bold;">{confidence:.1%}</h3>
        </div>
        """, unsafe_allow_html=True)
    
    # Detailed results with multiple visualizations
    st.markdown("### 📊 Detailed Analysis")
    
    # Create DataFrame for plotting
    df = pd.DataFrame({
        'Category': ['Benign', 'Malignant', 'Normal'],
        'Probability': preds[0],
        'Color': ['#4CAF50', '#F44336', '#2196F3']
    })
    
    # Bar chart with Plotly
    fig_bar = px.bar(df, x='Category', y='Probability', 
                     color='Category', 
                     color_discrete_map={'Benign': '#4CAF50', 'Malignant': '#F44336', 'Normal': '#2196F3'},
                     title="Probability Distribution Across Categories")
    fig_bar.update_layout(
        title_font_size=20,
        title_font_family="Poppins",
        showlegend=False,
        height=400
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Pie chart
    fig_pie = go.Figure(data=[go.Pie(labels=df['Category'], values=df['Probability'], 
                                    marker_colors=df['Color'], hole=0.4)])
    fig_pie.update_layout(
        title="Probability Distribution (Pie Chart)",
        title_font_size=20,
        title_font_family="Poppins",
        height=400
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Metrics cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Benign</h4>
            <h2>{preds[0][0]:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Malignant</h4>
            <h2>{preds[0][1]:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Normal</h4>
            <h2>{preds[0][2]:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Information box
    st.markdown(f"""
    <div class="info-box">
        <h4>💡 What this means:</h4>
        <p><strong>{pred_label.capitalize()}</strong> indicates that the AI has identified this pattern in your ultrasound image. 
        The confidence level of <strong>{confidence:.1%}</strong> shows how certain the model is about this prediction.</p>
        <p><em>Note: This is an AI-assisted analysis tool and should be used in conjunction with professional medical evaluation.</em></p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align: center; margin-top: 3rem; padding: 2rem; background: rgba(255, 255, 255, 0.8); border-radius: 15px;">
    <h4>🔬 About This Model</h4>
    <p>This AI model uses VGG16 transfer learning with fine-tuning on breast ultrasound images.</p>
    <p><strong>Model Performance:</strong> Validation Accuracy > 90% | Trained on diverse ultrasound dataset</p>
    <p style="font-size: 0.9rem; color: #666;">Built with ❤️ using Streamlit, TensorFlow, and Plotly</p>
</div>
""", unsafe_allow_html=True)