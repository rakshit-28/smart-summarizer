# Smart Summarizer AI

An automated text and YouTube video transcript summarization application built with **Python**, **spaCy**, **BERT (`bert-base-uncased`)**, **T5 (`google/flan-t5-base`)**, and **Streamlit**.

## Features
- **Transcript & Text Ingestion:** Fetches English transcripts from YouTube video URLs or accepts pasted articles/notes.
- **NLP Preprocessing (`spaCy`):** Performs sentence segmentation, lemmatization, stopword/punctuation filtering, and word counting.
- **Multiple Summarization Modes:**
  - **Extractive (BERT):** Generates sentence embeddings with `bert-base-uncased` and selects representative sentences via clustering/similarity.
  - **Abstractive (T5):** Chunks long transcripts and generates concise summaries using `google/flan-t5-base`.
  - **Hybrid (BERT + T5):** Filters key sentences with BERT first and then rewrites them fluently with T5.
- **Interactive Web UI (`Streamlit`):** Displays word counts, compression percentage, generated summaries, and preprocessed text.

## Project Structure
```text
smart-summarizer/
├── app.py                  # Streamlit web application
├── pipeline/
│   ├── __init__.py
│   ├── extractor.py        # YouTube video ID parsing & transcript fetching
│   ├── preprocessor.py     # spaCy text preprocessing pipeline
│   └── summarizer.py       # BERT extractive & T5 abstractive engines
├── requirements.txt
└── README.md
