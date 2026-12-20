# Multilingual Emotion Detection (English + Hindi)

Multi-label emotion detection (anger, disgust, fear, joy, sadness, surprise) for English and Hindi text, using a fine-tuned multilingual transformer.

**Status: being rebuilt.** The previous version used an English-only model and was never trained or evaluated. This version will be fine-tuned on the BRIGHTER dataset (SemEval-2025 Task 11), with measured results and a live demo. Results, demo link and usage instructions will be added once they exist.

## Layout

```
src/data.py      load and clean the dataset
src/train.py     fine-tune the model
src/evaluate.py  test-set metrics and baseline
src/predict.py   predict(texts)
app.py           Streamlit demo
tests/           pytest tests
```

## License

MIT, see [LICENSE](LICENSE).
