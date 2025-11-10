# 🎭 Streamlit App Quick Start Guide

## Running the Emotion Detection Web App

### Installation

1. **Install dependencies** (if not already installed):
   ```bash
   pip install streamlit>=1.28.0
   ```

   Or install all requirements:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

**Start the Streamlit app:**
```bash
streamlit run streamlit_app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

### Features

#### 🎯 Single Text Analysis
- Enter any text in English or Hindi
- Get instant emotion detection results
- View confidence scores for all emotions
- See processing time and model version

#### 📦 Batch Processing
- Analyze multiple texts at once (up to 20)
- Progress tracking
- Download results as JSON

#### ⚙️ Customization Options
- Toggle probability display
- Toggle processing time
- Use example texts for quick testing

### Example Usage

1. **English Text:**
   - Input: "I am feeling very happy today!"
   - Click "Analyze Emotion"
   - See the detected emotion with emoji and confidence

2. **Hindi Text:**
   - Input: "मुझे आज बहुत खुशी है।"
   - Click "Analyze Emotion"
   - View multilingual emotion analysis

3. **Batch Processing:**
   - Click "Analyze multiple texts at once"
   - Enter texts (one per line)
   - Click "Analyze Batch"
   - Download results as JSON

### Tips

- 💡 Use the sidebar example buttons for quick testing
- 📊 Enable "Show all probabilities" to see detailed breakdown
- ⚡ First run may take longer (model download ~1.12GB)
- 🎨 The app has a beautiful gradient UI with emojis

### Troubleshooting

**Model Loading Issues:**
- First run downloads the model (~1.12GB)
- Ensure stable internet connection
- Check available disk space

**Memory Issues:**
- Close other applications
- Reduce batch size if processing multiple texts

**Port Already in Use:**
```bash
streamlit run streamlit_app.py --server.port 8502
```

### Keyboard Shortcuts

- `Ctrl + Enter` or `Cmd + Enter` - Run cells
- `R` - Rerun the app
- `C` - Clear cache

### Screenshots

The app includes:
- 🎭 Beautiful header with emoji
- 📝 Text input area
- 🎯 Large emotion display with gradient background
- 📊 Bar chart for all emotions
- 📦 Batch processing with progress bar
- 💡 Helpful tips and examples in sidebar

### Configuration

No configuration needed! The app works out of the box.

Optional: Create a `.streamlit/config.toml` for customization:
```toml
[theme]
primaryColor = "#667eea"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"

[server]
port = 8501
headless = false
```

### Stopping the App

Press `Ctrl + C` in the terminal to stop the server.

---

**Enjoy detecting emotions with AI!** 🎭✨
