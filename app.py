"""Streamlit demo: English + Hindi emotion detection.  Run: streamlit run app.py"""

import pandas as pd
import streamlit as st

from src.data import LABELS
from src.predict import MODEL_ID, THRESHOLD, load_model, predict

EXAMPLES = {
    "English: happy": "I just got the job offer, I can't stop smiling!",
    "English: angry": "How dare they cancel my flight again without telling me!",
    "Hindi: happy": "आज मेरा रिज़ल्ट आया और मैं बहुत खुश हूँ!",
    "Hindi: sad": "दादी के जाने के बाद घर बहुत सूना लगता है।",
}

st.set_page_config(page_title="Emotion detection (English + Hindi)", page_icon="🎭")
st.title("Emotion detection for English and Hindi")
st.caption(f"Multi-label: {', '.join(LABELS)}. Model: [{MODEL_ID}](https://huggingface.co/{MODEL_ID}) "
           f"(XLM-RoBERTa fine-tuned on BRIGHTER). An emotion counts when its probability is at least {THRESHOLD}.")

with st.spinner("Loading model..."):
    st.cache_resource(load_model)()

st.write("Try an example:")
for column, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    if column.button(name, use_container_width=True):
        st.session_state["text"] = example

text = st.text_area("Text", key="text", height=100, placeholder="Type an English or Hindi sentence")
if st.button("Detect emotions", type="primary") and text.strip():
    result = predict([text])[0]
    st.subheader(f"Top emotion: {result['top']}")
    st.bar_chart(pd.Series(result["emotions"], name="probability"), y_label="probability")

st.divider()
st.subheader("Batch")
batch = st.text_area("One text per line", height=150)
lines = [line.strip() for line in batch.splitlines() if line.strip()]
if st.button("Detect for all lines") and lines:
    rows = [{"text": line, "top": r["top"], **{k: round(v, 3) for k, v in r["emotions"].items()}}
            for line, r in zip(lines, predict(lines))]
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"), "emotions.csv", "text/csv")
