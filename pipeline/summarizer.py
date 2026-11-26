import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer


class SmartSummarizer:
    def __init__(
        self,
        bert_model_name: str = "bert-base-uncased",
        t5_model_name: str = "google/flan-t5-base",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # BERT encoder for extractive sentence ranking
        self.bert_tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
        self.bert_model = AutoModel.from_pretrained(bert_model_name).to(self.device)
        self.bert_model.eval()

        # T5 model for abstractive summarization
        self.t5_tokenizer = AutoTokenizer.from_pretrained(t5_model_name)
        self.t5_model = AutoModelForSeq2SeqLM.from_pretrained(t5_model_name).to(
            self.device
        )
        self.t5_model.eval()

    def _split_sentences(self, text: str) -> list[str]:
        parts = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 10]
        return [f"{p}." for p in parts]

    def _encode_sentences(self, sentences: list[str]) -> np.ndarray:
        embeddings = []
        with torch.no_grad():
            for sent in sentences:
                encoded = self.bert_tokenizer(
                    sent,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256,
                    padding=True,
                ).to(self.device)
                outputs = self.bert_model(**encoded)
                # Mean pooling over token embeddings
                mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                pooled = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
                embeddings.append(pooled.squeeze(0).cpu().numpy())
        return np.vstack(embeddings)

    def summarize_extractive(self, text: str, ratio: float = 0.25) -> str:
        sentences = self._split_sentences(text)
        if len(sentences) <= 2:
            return text

        num_sentences = max(1, min(len(sentences) - 1, round(len(sentences) * ratio)))
        embeddings = self._encode_sentences(sentences)

        if num_sentences == 1 or len(sentences) <= num_sentences:
            doc_vec = embeddings.mean(axis=0, keepdims=True)
            scores = cosine_similarity(embeddings, doc_vec).flatten()
            best_idx = int(np.argmax(scores))
            return sentences[best_idx]

        kmeans = KMeans(n_clusters=num_sentences, n_init=10, random_state=42)
        kmeans.fit(embeddings)

        selected_indices = []
        for cluster_id in range(num_sentences):
            cluster_indices = np.where(kmeans.labels_ == cluster_id)[0]
            if len(cluster_indices) > 0:
                centroid = kmeans.cluster_centers_[cluster_id].reshape(1, -1)
                distances = np.linalg.norm(embeddings[cluster_indices] - centroid, axis=1)
                closest_idx = cluster_indices[int(np.argmin(distances))]
                selected_indices.append(int(closest_idx))

        selected_indices = sorted(set(selected_indices))
        return " ".join(sentences[i] for i in selected_indices)

    def _chunk_text(self, text: str, max_words: int = 350) -> list[str]:
        words = text.split()
        return [
            " ".join(words[i : i + max_words])
            for i in range(0, len(words), max_words)
        ]

    def summarize_abstractive(
        self, text: str, max_length: int = 160, min_length: int = 45
    ) -> str:
        chunks = self._chunk_text(text)
        summaries = []

        for chunk in chunks:
            prompt = f"Provide a clear, factual summary of the key points:\n\n{chunk}"
            inputs = self.t5_tokenizer(
                prompt, return_tensors="pt", max_length=512, truncation=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.t5_model.generate(
                    **inputs,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=4,
                    length_penalty=2.0,
                    early_stopping=True,
                )
            summaries.append(
                self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
            )

        return " ".join(summaries)
