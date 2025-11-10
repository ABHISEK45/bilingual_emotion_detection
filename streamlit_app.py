"""
Streamlit Web Application for Multilingual Emotion Detection

This application provides an interactive interface for detecting emotions
in English and Hindi text using a pre-trained transformer model.
"""

import streamlit as st
import sys
import time
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent))

from src.model import EmotionDetectionModel, EMOTION_CLASSES


# Page configuration
st.set_page_config(
    page_title="Multilingual Emotion Detection",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .emotion-card {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin: 0.5rem 0;
    }
    .metric-container {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the emotion detection model (cached)"""
    with st.spinner("Loading model... This may take a minute on first run."):
        model = EmotionDetectionModel()
    return model


def get_emotion_emoji(emotion):
    """Map emotions to emojis"""
    emoji_map = {
        "Joy": "😊",
        "Sadness": "😢",
        "Anger": "😠",
        "Fear": "😨",
        "Surprise": "😮",
        "Neutral": "😐"
    }
    return emoji_map.get(emotion, "🎭")


def create_emotion_bar_chart(emotions):
    """Create a custom bar chart for emotions"""
    import pandas as pd
    
    # Sort emotions by probability
    sorted_emotions = dict(sorted(emotions.items(), key=lambda x: x[1], reverse=True))
    
    # Create DataFrame
    df = pd.DataFrame({
        'Emotion': list(sorted_emotions.keys()),
        'Probability': list(sorted_emotions.values())
    })
    
    return df


def main():
    # Header
    st.title("🎭 Multilingual Emotion Detection")
    st.markdown("Detect emotions in **English** and **Hindi** text using AI")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses a **XLM-RoBERTa** transformer model to detect emotions in text.
        
        **Supported Languages:**
        - 🇬🇧 English
        - 🇮🇳 Hindi
        
        **Emotion Classes:**
        - 😊 Joy
        - 😢 Sadness
        - 😠 Anger
        - 😨 Fear
        - 😮 Surprise
        - 😐 Neutral
        """)
        
        st.divider()
        
        st.header("⚙️ Settings")
        show_probabilities = st.checkbox("Show all probabilities", value=True)
        show_processing_time = st.checkbox("Show processing time", value=True)
        
        st.divider()
        
        st.header("📊 Examples")
        if st.button("English Example"):
            st.session_state['example_text'] = "I am feeling very happy today!"
        if st.button("Hindi Example"):
            st.session_state['example_text'] = "मुझे आज बहुत खुशी है।"
        if st.button("Sad Example"):
            st.session_state['example_text'] = "I am feeling really down and depressed."
        if st.button("Anger Example"):
            st.session_state['example_text'] = "This makes me so angry and frustrated!"
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Input Text")
        
        # Get text from session state if example was clicked
        default_text = st.session_state.get('example_text', '')
        
        # Text input
        input_text = st.text_area(
            "Enter your text here:",
            value=default_text,
            height=150,
            placeholder="Type or paste your text in English or Hindi...",
            help="You can enter text in English or Hindi"
        )
        
        # Clear example from session state after use
        if 'example_text' in st.session_state:
            del st.session_state['example_text']
        
        # Analyze button
        analyze_button = st.button("🔍 Analyze Emotion", type="primary", use_container_width=True)
    
    with col2:
        st.header("💡 Tips")
        st.info("""
        - Enter text in English or Hindi
        - Try different emotions
        - Use the example buttons
        - View detailed probabilities
        """)
    
    # Process the text when button is clicked
    if analyze_button:
        if not input_text.strip():
            st.error("⚠️ Please enter some text to analyze!")
        else:
            try:
                # Load model
                model = load_model()
                
                # Show processing
                with st.spinner("Analyzing emotions..."):
                    start_time = time.time()
                    result = model.predict(input_text)
                    processing_time = (time.time() - start_time) * 1000  # Convert to ms
                
                # Display results
                st.success("✅ Analysis Complete!")
                
                st.divider()
                
                # Main result - Dominant Emotion
                st.header("🎯 Detected Emotion")
                dominant_emotion = result['dominant_emotion']
                dominant_prob = result['emotions'][dominant_emotion]
                
                col_a, col_b, col_c = st.columns([1, 2, 1])
                with col_b:
                    st.markdown(f"""
                        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 1rem; color: white;'>
                            <h1 style='font-size: 4rem; margin: 0;'>{get_emotion_emoji(dominant_emotion)}</h1>
                            <h2 style='margin: 0.5rem 0;'>{dominant_emotion}</h2>
                            <p style='font-size: 1.5rem; margin: 0;'>{dominant_prob:.1%} confidence</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.divider()
                
                # Show all probabilities
                if show_probabilities:
                    st.header("📊 All Emotion Probabilities")
                    
                    # Create DataFrame for chart
                    df = create_emotion_bar_chart(result['emotions'])
                    
                    # Display bar chart
                    st.bar_chart(df.set_index('Emotion'))
                    
                    # Display as metrics
                    cols = st.columns(3)
                    for idx, (emotion, prob) in enumerate(sorted(result['emotions'].items(), key=lambda x: x[1], reverse=True)):
                        with cols[idx % 3]:
                            st.metric(
                                label=f"{get_emotion_emoji(emotion)} {emotion}",
                                value=f"{prob:.1%}"
                            )
                
                # Show processing time
                if show_processing_time:
                    st.divider()
                    col_x, col_y, col_z = st.columns(3)
                    with col_x:
                        st.metric("⚡ Processing Time", f"{processing_time:.0f} ms")
                    with col_y:
                        st.metric("🔢 Model Version", result.get('model_version', 'N/A'))
                    with col_z:
                        st.metric("📏 Text Length", f"{len(input_text)} chars")
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)
    
    # Batch Processing Section
    st.divider()
    st.header("📦 Batch Processing")
    
    with st.expander("Analyze multiple texts at once"):
        st.markdown("Enter multiple texts (one per line) to analyze them all at once.")
        
        batch_text = st.text_area(
            "Enter texts (one per line):",
            height=150,
            placeholder="I am happy!\nमुझे दुख है।\nThis is amazing!",
            help="Each line will be analyzed separately"
        )
        
        if st.button("🔍 Analyze Batch", type="primary"):
            if not batch_text.strip():
                st.warning("Please enter at least one text!")
            else:
                texts = [line.strip() for line in batch_text.split('\n') if line.strip()]
                
                if len(texts) > 20:
                    st.error("Please limit to 20 texts at a time.")
                else:
                    model = load_model()
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    results = []
                    for idx, text in enumerate(texts):
                        status_text.text(f"Processing {idx + 1}/{len(texts)}...")
                        result = model.predict(text)
                        results.append(result)
                        progress_bar.progress((idx + 1) / len(texts))
                    
                    status_text.text("✅ Batch processing complete!")
                    
                    # Display results
                    st.subheader("Results")
                    for idx, result in enumerate(results):
                        with st.container():
                            col1, col2, col3 = st.columns([3, 1, 1])
                            with col1:
                                st.text(f"📝 {result['text'][:100]}...")
                            with col2:
                                st.text(f"{get_emotion_emoji(result['dominant_emotion'])} {result['dominant_emotion']}")
                            with col3:
                                st.text(f"{result['emotions'][result['dominant_emotion']]:.1%}")
                    
                    # Export option
                    st.divider()
                    import json
                    json_results = json.dumps(results, indent=2, ensure_ascii=False)
                    st.download_button(
                        label="📥 Download Results (JSON)",
                        data=json_results,
                        file_name="emotion_analysis_results.json",
                        mime="application/json"
                    )
    
    # Footer
    st.divider()
    st.markdown("""
        <div style='text-align: center; color: #666; padding: 2rem 0;'>
            <p>Made with ❤️ using Streamlit and Transformers</p>
            <p>Supports English 🇬🇧 and Hindi 🇮🇳 languages</p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
