from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

TOKEN_RE = re.compile(r"[a-zA-Z0-9_\.\-/]+")


def normalize(text: str) -> str:
    return text.lower().strip()


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(normalize(text))


class BM25Index:
    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        self.term_df: Dict[str, int] = defaultdict(int)
        self.term_tf: List[Counter[str]] = []

        for toks in self.doc_tokens:
            tf = Counter(toks)
            self.term_tf.append(tf)
            for term in tf.keys():
                self.term_df[term] += 1

        self.n_docs = len(self.doc_tokens)

    def idf(self, term: str) -> float:
        n_qi = self.term_df.get(term, 0)
        return math.log(1 + (self.n_docs - n_qi + 0.5) / (n_qi + 0.5))

    def score(self, query: str) -> List[float]:
        q_terms = tokenize(query)
        scores = [0.0] * self.n_docs

        for i, tf in enumerate(self.term_tf):
            dl = self.doc_lens[i] if self.doc_lens else 0
            total = 0.0
            for term in q_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf(term)
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl > 0 else 1
                total += idf * (freq * (self.k1 + 1) / denom)
            scores[i] = total
        return scores


class TfIdfIndex:
    def __init__(self, docs: List[str]) -> None:
        self.n_docs = len(docs)
        self.doc_tfs: List[Counter[str]] = []
        self.df: Dict[str, int] = defaultdict(int)

        for d in docs:
            toks = tokenize(d)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            for t in tf.keys():
                self.df[t] += 1

        self.doc_vectors: List[Dict[str, float]] = []
        self.doc_norms: List[float] = []
        for tf in self.doc_tfs:
            vec = {}
            for term, freq in tf.items():
                vec[term] = (1 + math.log(freq)) * self._idf(term)
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vectors.append(vec)
            self.doc_norms.append(norm)

    def _idf(self, term: str) -> float:
        return math.log((self.n_docs + 1) / (self.df.get(term, 0) + 1)) + 1

    def _query_vec(self, query: str) -> Tuple[Dict[str, float], float]:
        tf = Counter(tokenize(query))
        vec = {}
        for term, freq in tf.items():
            vec[term] = (1 + math.log(freq)) * self._idf(term)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return vec, norm

    def score(self, query: str) -> List[float]:
        q_vec, q_norm = self._query_vec(query)
        scores = [0.0] * self.n_docs
        for i, d_vec in enumerate(self.doc_vectors):
            dot = 0.0
            if len(q_vec) < len(d_vec):
                iterator: Iterable[Tuple[str, float]] = q_vec.items()
                for term, qv in iterator:
                    dot += qv * d_vec.get(term, 0.0)
            else:
                for term, dv in d_vec.items():
                    dot += dv * q_vec.get(term, 0.0)
            scores[i] = dot / (q_norm * self.doc_norms[i])
        return scores


def minmax_normalize(values: List[float]) -> List[float]:
    if not values:
        return values
    mn = min(values)
    mx = max(values)
    if mx - mn == 0:
        return [0.0 for _ in values]
    return [(v - mn) / (mx - mn) for v in values]
