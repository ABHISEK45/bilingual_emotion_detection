# Multilingual Emotion Detection (English + Hindi)

Multi-label emotion detection (anger, disgust, fear, joy, sadness, surprise) for English and Hindi text, using a fine-tuned multilingual transformer.

The model is [xlm-roberta-base](https://huggingface.co/xlm-roberta-base) fine-tuned on English + Hindi from the BRIGHTER dataset (SemEval-2025 Task 11) and published at [Abhisek2018/emotion-eng-hin](https://huggingface.co/Abhisek2018/emotion-eng-hin). The live demo and usage instructions are coming next.

## Results

Official BRIGHTER Track A test split (English: 2,767 sentences, Hindi: 1,010), threshold 0.5. F1 scores, produced by `python -m src.evaluate` and stored in [results/metrics.json](results/metrics.json). English has no disgust annotations, so English is scored on 5 emotions.

| Language | Model | Macro-F1 | Micro-F1 | anger | disgust | fear | joy | sadness | surprise |
|---|---|---|---|---|---|---|---|---|---|
| English | TF-IDF + LogReg | 0.5306 | 0.597 | 0.3191 | – | 0.7298 | 0.4605 | 0.5599 | 0.5837 |
| English | XLM-R (fine-tuned) | 0.6583 | 0.7075 | 0.4878 | – | 0.7949 | 0.665 | 0.6634 | 0.6801 |
| Hindi | TF-IDF + LogReg | 0.7003 | 0.6956 | 0.6528 | 0.7468 | 0.6816 | 0.7242 | 0.6225 | 0.7737 |
| Hindi | XLM-R (fine-tuned) | 0.7704 | 0.7956 | 0.6799 | 0.4837 | 0.8942 | 0.8796 | 0.7978 | 0.8874 |

The baseline is TF-IDF character n-grams (2–5) with one logistic regression per emotion, trained on the same English + Hindi training data.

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
