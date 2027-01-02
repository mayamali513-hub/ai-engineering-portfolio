"""Corpus-trained sparse distributional retrieval (no pretrained model)."""
from collections import Counter, defaultdict
import math

from retrieval import Result, tokenize

# Fixed function-word list; no relevance judgments are used to construct vectors.
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have "
    "how i if in into is it its may me my not of on or our s so than that the their "
    "them then there these they this those through to up us was were what when where "
    "which who will with would you your".split()
)


def content_tokens(text: str) -> list[str]:
    return [word for word in tokenize(text) if word not in STOPWORDS]


def normalize(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(math.fsum(value * value for value in vector.values()))
    return {key: value / norm for key, value in vector.items()} if norm else {}


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    # Both inputs are already normalized.
    return min(1.0, math.fsum(value * right.get(key, 0.0)
                             for key, value in left.items()))


class DistributionalRetriever:
    """Learn word context vectors using positive pointwise mutual information.

    Fit only on the unlabelled indexed documents. Average normalized word
    vectors using smoothed IDF weights, then rank by cosine similarity.
    Unknown words and words without positive contexts contribute nothing.
    This is a lightweight statistical semantic proxy, not a language model.
    """

    def __init__(self, documents: dict[str, str], window: int = 4) -> None:
        if not documents:
            raise ValueError("At least one document is required")
        if type(window) is not int or window < 1:
            raise ValueError("window must be a positive integer")

        tokens = {doc_id: content_tokens(text)
                  for doc_id, text in sorted(documents.items())}
        cooccurrence: dict[str, Counter[str]] = defaultdict(Counter)
        df: Counter[str] = Counter()
        for words in tokens.values():
            df.update(set(words))
            for i, word in enumerate(words):
                for j in range(max(0, i - window), min(len(words), i + window + 1)):
                    # Skip the focal occurrence; repeated words at other
                    # positions remain valid context observations.
                    if i != j:
                        cooccurrence[word][words[j]] += 1

        row_totals = {term: sum(counts.values()) for term, counts in cooccurrence.items()}
        column_totals: Counter[str] = Counter()
        for counts in cooccurrence.values():
            column_totals.update(counts)
        total = sum(row_totals.values())
        self.word_vectors: dict[str, dict[str, float]] = {}
        for term, contexts in sorted(cooccurrence.items()):
            weights = {}
            for context, count in sorted(contexts.items()):
                pmi = math.log(count * total / (row_totals[term] * column_totals[context]))
                if pmi > 0:
                    weights[context] = pmi
            self.word_vectors[term] = normalize(weights)

        n = len(documents)
        self.idf = {word: math.log((n + 1) / (count + 1)) + 1
                    for word, count in df.items()}
        self.vectors = {doc_id: self.vector(words) for doc_id, words in tokens.items()}

    def vector(self, words: list[str]) -> dict[str, float]:
        pooled: dict[str, float] = defaultdict(float)
        for word, count in sorted(Counter(words).items()):
            if word not in self.word_vectors:
                continue
            weight = (1 + math.log(count)) * self.idf[word]
            for context, value in self.word_vectors[word].items():
                pooled[context] += weight * value
        return normalize(pooled)

    def search(self, query: str, k: int = 5) -> list[Result]:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        q = self.vector(content_tokens(query))
        scores = [(doc_id, cosine(q, vector))
                  for doc_id, vector in self.vectors.items()]
        ordered = sorted(scores, key=lambda item: (-item[1], item[0]))
        return [Result(doc_id, score) for doc_id, score in ordered if score > 0][:k]
