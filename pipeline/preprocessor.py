import spacy

nlp = spacy.load("en_core_web_sm")


def preprocess_text(raw_text: str) -> dict:
    doc = nlp(raw_text)
    sentences = [
        sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10
    ]

    filtered_tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space
    ]

    return {
        "sentences": sentences,
        "cleaned_text": " ".join(sentences),
        "tokens": filtered_tokens,
        "word_count": len([t for t in doc if not t.is_space]),
    }
