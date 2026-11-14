"""Vectorized BM25 / BM25F retrieval on scipy sparse matrices.

Catalog side
    One term-count matrix per metadata field over a shared vocabulary.
    Fields are combined BM25F-style: tf = sum_f weight_f * tf_f, the document
    length is the sum of the combined tf, and saturation is applied once:

        w(d, t) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        idf(t)  = log(1 + (N - df + 0.5) / (df + 0.5))

Query side
    One instance = several reviews. We keep both the summed term counts (tf)
    and the number of reviews containing each term (rf), and derive the query
    term weight from one of them (see ``query_matrix``).

Scores for a chunk of queries are a single sparse product Q @ W^T.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

QUERY_MODES = ("tf", "binary", "log", "sat", "rf")

Transform = Callable[[Sequence[str]], List[str]]


class _CsrBuilder:
    """Accumulates sparse rows in compact typed arrays."""

    def __init__(self) -> None:
        self.indptr = array("q", [0])
        self.indices = array("i")
        self.data = array("f")

    def add_row(self, counts: Dict[int, int]) -> None:
        self.indices.extend(counts.keys())
        self.data.extend(counts.values())
        self.indptr.append(len(self.indices))

    def build(self, n_cols: int) -> sp.csr_matrix:
        mat = sp.csr_matrix(
            (
                np.array(self.data, dtype=np.float32),
                np.array(self.indices, dtype=np.int32),
                np.array(self.indptr, dtype=np.int64),
            ),
            shape=(len(self.indptr) - 1, n_cols),
        )
        mat.sort_indices()
        return mat


def count_tokens(tokens: Iterable[str], vocab: Dict[str, int], grow: bool) -> Dict[int, int]:
    """Term-id -> count for one text. New terms are added to vocab when grow=True."""
    counts: Dict[int, int] = {}
    if grow:
        for t in tokens:
            j = vocab.get(t)
            if j is None:
                j = len(vocab)
                vocab[t] = j
            counts[j] = counts.get(j, 0) + 1
    else:
        get = vocab.get
        for t in tokens:
            j = get(t)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
    return counts


def build_field_matrices(
    field_tokens: Dict[str, Sequence[Sequence[str]]], transform: Transform
) -> Tuple[Dict[str, sp.csr_matrix], Dict[str, int]]:
    """Build one (n_docs x n_terms) count matrix per field over a shared vocabulary."""
    vocab: Dict[str, int] = {}
    builders: Dict[str, _CsrBuilder] = {}
    n_docs = None
    for name, docs in field_tokens.items():
        if n_docs is None:
            n_docs = len(docs)
        elif len(docs) != n_docs:
            raise ValueError("All fields must have the same number of documents.")
        builder = _CsrBuilder()
        for tokens in docs:
            builder.add_row(count_tokens(transform(tokens), vocab, grow=True))
        builders[name] = builder
    n_cols = len(vocab)
    return {name: b.build(n_cols) for name, b in builders.items()}, vocab


@dataclass
class QueryCounts:
    tf: sp.csr_matrix  # (n_queries, n_terms) summed term counts over the reviews
    rf: sp.csr_matrix  # (n_queries, n_terms) number of reviews containing the term


def build_query_counts(
    review_tokens: Sequence[Sequence[Sequence[str]]],
    vocab: Dict[str, int],
    transform: Transform,
) -> QueryCounts:
    """review_tokens[q][r] is the base token list of review r of query q."""
    builder = _CsrBuilder()
    group: List[int] = []
    for q, reviews in enumerate(review_tokens):
        for tokens in reviews:
            builder.add_row(count_tokens(transform(tokens), vocab, grow=False))
            group.append(q)
    per_review = builder.build(len(vocab))
    n_queries = len(review_tokens)
    n_rows = len(group)
    grouping = sp.csr_matrix(
        (
            np.ones(n_rows, dtype=np.float32),
            (np.asarray(group, dtype=np.int64), np.arange(n_rows, dtype=np.int64)),
        ),
        shape=(n_queries, n_rows),
    )
    tf = (grouping @ per_review).tocsr()
    presence = per_review.copy()
    presence.data[:] = 1.0
    rf = (grouping @ presence).tocsr()
    tf.sort_indices()
    rf.sort_indices()
    return QueryCounts(tf=tf, rf=rf)


def query_matrix(counts: QueryCounts, mode: str = "tf", k3: float = 2.0) -> sp.csr_matrix:
    """Query term weights.

    tf     : raw summed count over the reviews
    binary : 1 for every distinct term
    log    : 1 + ln(tf)
    sat    : tf * (k3 + 1) / (tf + k3)   (classic BM25 query saturation)
    rf     : number of reviews that mention the term (1..n_reviews)
    """
    if mode not in QUERY_MODES:
        raise ValueError("Unknown query mode: {}".format(mode))
    if mode == "rf":
        return counts.rf
    q = counts.tf.copy()
    if mode == "binary":
        q.data[:] = 1.0
    elif mode == "log":
        q.data = (1.0 + np.log(q.data)).astype(np.float32)
    elif mode == "sat":
        q.data = (q.data * (k3 + 1.0) / (q.data + k3)).astype(np.float32)
    return q


@dataclass
class SearchResult:
    indices: np.ndarray  # (n_queries, topk) catalog row indices, best first
    scores: np.ndarray  # (n_queries, topk) BM25 scores
    gold_rank: Optional[np.ndarray]  # (n_queries,) 0-based rank of the gold item


class BM25Index:
    """Fielded BM25 index. ``set_params`` (re)builds the weighted doc-term matrix."""

    def __init__(self, field_mats: Dict[str, sp.csr_matrix]):
        if not field_mats:
            raise ValueError("field_mats is empty.")
        self.field_mats = field_mats
        first = next(iter(field_mats.values()))
        self.n_docs, self.n_terms = first.shape
        self._key = None
        self.W: Optional[sp.csr_matrix] = None  # (n_docs, n_terms)
        self.Wt: Optional[sp.csr_matrix] = None  # (n_terms, n_docs)

    def set_params(self, weights: Dict[str, float], k1: float, b: float,
                   idf_override: Optional[np.ndarray] = None) -> None:
        key = (
            tuple(sorted((name, float(w)) for name, w in weights.items())),
            float(k1),
            float(b),
            None if idf_override is None else id(idf_override),
        )
        if key == self._key:
            return

        tf = None
        for name, mat in self.field_mats.items():
            w = float(weights.get(name, 0.0))
            if w <= 0.0:
                continue
            part = mat * w
            tf = part if tf is None else tf + part
        if tf is None:
            raise ValueError("At least one field weight must be positive.")
        tf = sp.csr_matrix(tf)
        tf.sum_duplicates()
        tf.sort_indices()

        if idf_override is not None:
            idf = np.asarray(idf_override, dtype=np.float64)
            if idf.shape[0] != self.n_terms:
                raise ValueError("idf_override has the wrong length.")
        else:
            df = np.bincount(tf.indices, minlength=self.n_terms).astype(np.float64)
            idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))

        dl = np.asarray(tf.sum(axis=1)).ravel().astype(np.float64)
        avgdl = max(float(dl.mean()), 1e-9)
        norm = k1 * (1.0 - b + b * dl / avgdl)  # per document
        rows = np.repeat(np.arange(self.n_docs), np.diff(tf.indptr))
        data = tf.data.astype(np.float64)
        weighted = idf[tf.indices] * data * (k1 + 1.0) / (data + norm[rows])

        self.W = sp.csr_matrix(
            (weighted.astype(np.float32), tf.indices.copy(), tf.indptr.copy()),
            shape=tf.shape,
        )
        self.Wt = self.W.T.tocsr()
        self._key = key

    def search(self, queries: sp.csr_matrix, topk: int = 100,
               gold: Optional[np.ndarray] = None, chunk: int = 256) -> SearchResult:
        """Score every catalog item for every query and keep the top-k.

        gold : optional (n_queries,) gold row indices; when given, the 0-based
               rank of the gold item over the full catalog is also returned.
        """
        if self.Wt is None:
            raise RuntimeError("Call set_params() before search().")
        if queries.shape[1] != self.n_terms:
            raise ValueError("Query matrix and index use different vocabularies.")
        queries = sp.csr_matrix(queries)
        n = queries.shape[0]
        topk = min(int(topk), self.n_docs)
        kth = self.n_docs - topk
        all_idx = np.empty((n, topk), dtype=np.int32)
        all_scores = np.empty((n, topk), dtype=np.float32)
        ranks = np.full(n, -1, dtype=np.int64) if gold is not None else None

        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            scores = (queries[start:end] @ self.Wt).toarray()  # (chunk, n_docs)
            if kth > 0:
                part = np.argpartition(scores, kth, axis=1)[:, kth:]
            else:
                part = np.tile(np.arange(self.n_docs), (end - start, 1))
            # Sort candidates by row index first, then stable-sort by descending
            # score, so ties are always broken by ascending row index.
            part = np.sort(part, axis=1)
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1, kind="stable")
            all_idx[start:end] = np.take_along_axis(part, order, axis=1)
            all_scores[start:end] = np.take_along_axis(part_scores, order, axis=1)
            if gold is not None:
                gold_scores = scores[np.arange(end - start), gold[start:end]]
                ranks[start:end] = (scores > gold_scores[:, None]).sum(axis=1)
        return SearchResult(indices=all_idx, scores=all_scores, gold_rank=ranks)

    def explain(self, query_row: sp.csr_matrix, doc_idx: int, inv_vocab: Sequence[str],
                top_n: int = 8) -> List[list]:
        """Top contributing terms [[term, contribution], ...] of one query-doc pair."""
        contrib = sp.coo_matrix(query_row.multiply(self.W[int(doc_idx)]))
        if contrib.nnz == 0:
            return []
        order = np.argsort(-contrib.data, kind="stable")[:top_n]
        return [
            [inv_vocab[int(contrib.col[i])], round(float(contrib.data[i]), 4)]
            for i in order
        ]


def invert_vocab(vocab: Dict[str, int]) -> List[str]:
    inv = [""] * len(vocab)
    for term, j in vocab.items():
        inv[j] = term
    return inv
