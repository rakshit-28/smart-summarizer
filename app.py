import streamlit as st
from pipeline.extractor import fetch_transcript
from pipeline.preprocessor import preprocess_text
from pipeline.summarizer import SmartSummarizer

st.set_page_config(page_title="Smart Summarizer AI", layout="wide")


@st.cache_resource
def load_engine() -> SmartSummarizer:
    return SmartSummarizer()


st.title("Smart Summarizer AI")
st.caption(
    "Automated text and YouTube transcript summarization using spaCy, BERT, and T5"
)

input_source = st.radio(
    "Select Input Source", ["YouTube URL", "Paste Text"], horizontal=True
)
summary_mode = st.selectbox(
    "Summarization Mode",
    ["Hybrid (BERT + T5)", "Abstractive (T5)", "Extractive (BERT)"],
)
compression_ratio = st.slider(
    "Extractive Sentence Ratio", min_value=0.10, max_value=0.50, value=0.25, step=0.05
)

source_text = ""

if input_source == "YouTube URL":
    yt_url = st.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
    if st.button("Summarize Video", type="primary"):
        if not yt_url.strip():
            st.warning("Please enter a YouTube URL first.")
        else:
            try:
                with st.spinner("Fetching transcript..."):
                    source_text = fetch_transcript(yt_url.strip())
            except Exception as exc:
                st.error(f"Could not fetch transcript: {exc}")
else:
    raw_input = st.text_area("Paste Transcript or Article", height=220)
    if st.button("Summarize Text", type="primary"):
        if not raw_input.strip():
            st.warning("Please paste some text first.")
        else:
            source_text = raw_input.strip()

if source_text:
    with st.spinner("Running NLP preprocessing and summarization..."):
        engine = load_engine()
        processed = preprocess_text(source_text)
        cleaned = processed["cleaned_text"]

        if summary_mode == "Extractive (BERT)":
            final_summary = engine.summarize_extractive(cleaned, ratio=compression_ratio)
        elif summary_mode == "Abstractive (T5)":
            final_summary = engine.summarize_abstractive(cleaned)
        else:
            extracted = engine.summarize_extractive(
                cleaned, ratio=min(compression_ratio + 0.15, 0.60)
            )
            final_summary = engine.summarize_abstractive(extracted)

    orig_words = processed["word_count"]
    sum_words = len(final_summary.split())
    saved_pct = round((1 - sum_words / max(orig_words, 1)) * 100, 1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Original Words", orig_words)
    c2.metric("Summary Words", sum_words)
    c3.metric("Word Reduction", f"{saved_pct}%")

    st.subheader("Summary")
    st.write(final_summary)

    with st.expander("Preprocessed Text"):
        st.write(cleaned)
