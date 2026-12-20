# Multilingual Emotion Detection (English + Hindi)

A fine-tuned XLM-RoBERTa model that detects six emotions in English and Hindi text, with measured test-set results and a live demo.

**Live demo: https://emotion-eng-hin.streamlit.app** · **Model: [Abhisek2018/emotion-eng-hin](https://huggingface.co/Abhisek2018/emotion-eng-hin)**

## Results

Official BRIGHTER (SemEval-2025 Task 11, Track A) test split: 2,767 English and 1,010 Hindi sentences. Threshold 0.5. All numbers come from [results/metrics.json](results/metrics.json), produced by `python -m src.evaluate`. English has no disgust annotations, so English is scored on 5 emotions.

| Language | Model | Macro-F1 | Micro-F1 | anger | disgust | fear | joy | sadness | surprise |
|---|---|---|---|---|---|---|---|---|---|
| English | TF-IDF + LogReg | 0.5306 | 0.597 | 0.3191 | – | 0.7298 | 0.4605 | 0.5599 | 0.5837 |
| English | XLM-R (fine-tuned) | 0.6583 | 0.7075 | 0.4878 | – | 0.7949 | 0.665 | 0.6634 | 0.6801 |
| Hindi | TF-IDF + LogReg | 0.7003 | 0.6956 | 0.6528 | 0.7468 | 0.6816 | 0.7242 | 0.6225 | 0.7737 |
| Hindi | XLM-R (fine-tuned) | 0.7704 | 0.7956 | 0.6799 | 0.4837 | 0.8942 | 0.8796 | 0.7978 | 0.8874 |

The baseline is TF-IDF character n-grams (2–5) with one logistic regression per emotion, trained on the same data. The fine-tuned model is ahead on macro-F1 in both languages, with one exception: Hindi disgust (see limitations).

## How it works

- **Data** (`src/data.py`): [BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories), English and Hindi, Track A only (the Hub copy of dev/test also contains Track C duplicates, which are dropped). Light cleaning only: URLs, @handles and extra spaces are removed. Case, punctuation and emojis are kept.
- **Training** (`src/train.py`): `xlm-roberta-base` fine-tuned as a multi-label classifier (sigmoid + binary cross-entropy) on English + Hindi combined, 5 epochs, best epoch picked by dev macro-F1. English has no disgust labels, so those cells are masked out of the loss instead of being treated as "no disgust". I also tried `google/muril-base-cased` with the same settings; it scored lower on dev, so XLM-R was kept.
- **Prediction** (`src/predict.py`): `predict(texts)` loads the model once and returns each text's six probabilities and its top emotion, or `Neutral` when no emotion reaches 0.5. The app and the evaluation both use it.
- **Demo** (`app.py`): a Streamlit page with English and Hindi examples, a probability chart, and a batch mode with CSV download.

## How to run

```bash
pip install -r requirements.txt

streamlit run app.py          # demo (downloads the model from the Hub)
python -m src.evaluate        # test-set metrics + baseline -> results/metrics.json
pytest                        # tests (use the published model)
```

```python
from src.predict import predict
predict(["I just got the job!", "मुझे तुम पर बहुत गुस्सा आ रहा है।"])
# [{"emotions": {"anger": 0.03, ..., "joy": 0.98, ...}, "top": "joy"}, {..., "top": "anger"}]
```

Training needs a GPU: open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Colab or Kaggle (T4, about 4 minutes per model), or run `python -m src.train --model xlm-roberta-base --output models/xlmr`.

## Limitations

- **Two languages only.** Trained on English and Hindi (Devanagari) only.
- **No Hinglish.** Romanized Hindi and code-mixed text ("main bahut khush hoon") are not in the training data, so results there are weaker.
- **Short sentences.** BRIGHTER texts are short, single sentences, partly generated, so long or domain-specific text may behave differently.
- **Disgust is weak.** It is only learned from 265 Hindi training examples (English has none): Hindi disgust F1 is 0.4837, below the baseline's 0.7468, and English disgust is never evaluated.
- **Small dev set.** Model selection used 215 dev sentences, so the XLM-R vs MuRIL comparison is rough.

## Project structure

```
src/data.py          load BRIGHTER eng + hin, light cleaning
src/train.py         fine-tune with the Hugging Face Trainer
src/evaluate.py      test-set metrics + TF-IDF baseline -> results/metrics.json
src/predict.py       predict(texts)
app.py               Streamlit demo
notebooks/           Colab/Kaggle training notebook
results/metrics.json measured results
tests/               pytest tests
```

## Data and license

Data: BRIGHTER (Muhammad et al., 2025, [arXiv:2502.11926](https://arxiv.org/abs/2502.11926)), CC-BY-4.0. Code: MIT, see [LICENSE](LICENSE).
