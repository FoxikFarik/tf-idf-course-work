"""Поиск: TF-IDF, булев (AND/OR/NOT, скобки, фразы), наивный, бенчмарк."""
import math
import re
import statistics
import time
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from index import InvertedIndex
from textproc import tokenize, tokenize_positions

Result = List[Tuple[str, float]]


def search_tfidf(index: InvertedIndex, query: str, top_n: int = 10) -> Result:
    return index.score(tokenize(query, index.use_stemming), top_n)


# ================= Булев поиск =================
_LEX = re.compile(r'"[^"]*"|\(|\)|[^\s()"]+')
_OPS = {"AND": "AND", "И": "AND", "OR": "OR", "ИЛИ": "OR", "NOT": "NOT", "НЕ": "NOT"}


class BooleanQueryError(ValueError):
    pass


def _phrase_docs(index: InvertedIndex, toks: List[Tuple[str, int]]) -> Set[str]:
    if any(t not in index.postings for t, _ in toks):
        return set()
    docs = set.intersection(*(set(index.postings[t]) for t, _ in toks))
    base = toks[0][1]
    res = set()
    for d in docs:
        rest = [(set(index.postings[t][d]), p - base) for t, p in toks[1:]]
        if any(all((s + o) in ps for ps, o in rest) for s in index.postings[toks[0][0]][d]):
            res.add(d)
    return res


def parse_boolean(index: InvertedIndex, query: str):
    """Возвращает (множество документов, список положительных термов для ранжирования).
    Приоритет: NOT > AND > OR. Соседние термы без оператора = AND."""
    lex = _LEX.findall(query)
    if not lex:
        return set(), []
    items = [_OPS.get(t.upper(), t) if not t.startswith('"') else t for t in lex]
    pos = 0
    all_docs = set(index.doc_ids)
    positive: List[str] = []

    def peek():
        return items[pos] if pos < len(items) else None

    def term_node(text: str, negated: bool):
        toks = tokenize_positions(text, index.use_stemming)
        if not toks:
            return None                       # стоп-слово: игнорируем
        if not negated:
            positive.extend(t for t, _ in toks)
        if len(toks) == 1:
            return set(index.postings.get(toks[0][0], ()))
        return _phrase_docs(index, toks)

    def combine(op, a, b):
        if a is None:
            return b
        if b is None:
            return a
        return a & b if op == "AND" else a | b

    def primary(neg):
        nonlocal pos
        tok = peek()
        if tok is None:
            raise BooleanQueryError("неожиданный конец запроса")
        if tok == "NOT":
            pos += 1
            inner = primary(not neg)
            return None if inner is None else all_docs - inner
        if tok == "(":
            pos += 1
            node = parse_or(neg)
            if peek() != ")":
                raise BooleanQueryError("нет закрывающей скобки")
            pos += 1
            return node
        if tok in ("AND", "OR", ")"):
            raise BooleanQueryError(f"неожиданный токен «{tok}»")
        pos += 1
        return term_node(tok.strip('"'), neg)

    def parse_and(neg):
        nonlocal pos
        node = primary(neg)
        while True:
            tok = peek()
            if tok == "AND":
                pos += 1
            elif tok is None or tok in ("OR", ")"):
                return node
            node = combine("AND", node, primary(neg))     # явный или неявный AND

    def parse_or(neg):
        nonlocal pos
        node = parse_and(neg)
        while peek() == "OR":
            pos += 1
            node = combine("OR", node, parse_and(neg))
        return node

    res = parse_or(False)
    if pos != len(items):
        raise BooleanQueryError(f"лишний токен «{items[pos]}»")
    return (res or set()), positive


def search_boolean(index: InvertedIndex, query: str, top_n: Optional[int] = None) -> Result:
    """Булев поиск; найденные документы ранжируются по TF-IDF положительных термов."""
    docs, positive = parse_boolean(index, query)
    ranked = dict(index.score(positive, None, restrict=docs)) if positive and docs else {}
    res = sorted(((d, ranked.get(d, 0.0)) for d in docs), key=lambda x: (-x[1], x[0]))
    return res[:top_n] if top_n else res


# ================= Наивный поиск =================
def naive_search(docs: Dict[str, str], query: str, top_n: int = 10,
                 use_stemming: bool = True) -> Result:
    """Полный перебор без индекса: каждый раз токенизируем все тексты.
    Формула та же (косинус tf-idf), поэтому результаты совпадают с индексными."""
    q = Counter(tokenize(query, use_stemming))
    if not q:
        return []
    N = len(docs)
    counts = {}                                   # проход 1: счётчики термов
    df = Counter()
    for d, text in docs.items():
        c = Counter(tokenize(text, use_stemming))
        counts[d] = c
        df.update(c.keys())
    idf = lambda t: math.log((1 + N) / (1 + df[t])) + 1.0
    qw = {t: InvertedIndex.tf_weight(c) * idf(t) for t, c in q.items() if df[t]}
    if not qw:
        return []
    qnorm = math.sqrt(sum(w * w for w in qw.values()))
    res = []
    for d, c in counts.items():                   # проход 2: оценка каждого документа
        dot = sum(w * InvertedIndex.tf_weight(c[t]) * idf(t) for t, w in qw.items() if c[t])
        if dot:
            norm = math.sqrt(sum((InvertedIndex.tf_weight(n) * idf(t)) ** 2 for t, n in c.items()))
            res.append((d, dot / (qnorm * norm)))
    res.sort(key=lambda x: (-x[1], x[0]))
    return res[:top_n]


# ================= Бенчмарк =================
def benchmark(index: InvertedIndex, docs: Dict[str, str], queries: List[str],
              top_n: int = 10, runs: int = 5) -> List[dict]:
    out = []
    for q in queries:
        ti, tn = [], []
        for _ in range(runs):
            t0 = time.perf_counter(); r1 = search_tfidf(index, q, top_n)
            t1 = time.perf_counter(); r2 = naive_search(docs, q, top_n, index.use_stemming)
            t2 = time.perf_counter()
            ti.append(t1 - t0); tn.append(t2 - t1)
        same = [d for d, _ in r1] == [d for d, _ in r2] or \
            (len(r1) == len(r2) and
             all(abs(a[1] - b[1]) < 1e-9 for a, b in zip(r1, r2)))
        mi, mn = statistics.median(ti), statistics.median(tn)
        out.append({"query": q, "indexed": mi, "naive": mn,
                    "speedup": mn / max(mi, 1e-9), "same_results": same})
    return out
