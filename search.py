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


# ================= Линейный поиск по предпосчитанным счетчикам =================
class LinearSearchBaseline:
    """Линейное сканирование корпуса: документы токенизируются один раз,
    но каждый запрос по-прежнему проходит по всем документам.

    Отличие от naive_search: там токенизация всех документов выполняется
    заново на каждый запрос, поэтому сравнение с индексом измеряет ещё и
    экономию на повторной токенизации. Этот baseline нужен, чтобы отделить
    выигрыш собственно от инвертированного индекса.
    """

    def __init__(self, docs: Dict[str, str], use_stemming: bool = True):
        self.use_stemming = use_stemming
        self.N = len(docs)
        self.counts = {d: Counter(tokenize(text, use_stemming))
                       for d, text in docs.items()}
        self.df: Counter = Counter()
        for c in self.counts.values():
            self.df.update(c.keys())
        self.idf = {t: math.log((1 + self.N) / (1 + df)) + 1.0
                    for t, df in self.df.items()}
        self.norms = {}
        for d, c in self.counts.items():
            self.norms[d] = math.sqrt(sum(
                (InvertedIndex.tf_weight(n) * self.idf[t]) ** 2
                for t, n in c.items()))

    def search(self, query: str, top_n: int = 10) -> Result:
        q = Counter(tokenize(query, self.use_stemming))
        qw = {t: InvertedIndex.tf_weight(c) * self.idf[t]
              for t, c in q.items() if t in self.idf}
        if not qw:
            return []
        qnorm = math.sqrt(sum(w * w for w in qw.values()))
        res = []
        for d, c in self.counts.items():
            dot = sum(w * InvertedIndex.tf_weight(c[t]) * self.idf[t]
                      for t, w in qw.items() if c[t])
            if dot:
                norm = self.norms[d] or 1.0
                res.append((d, dot / (qnorm * norm)))
        res.sort(key=lambda x: (-x[1], x[0]))
        return res[:top_n] if top_n else res


# ================= Бенчмарк =================
def _same_results(a: Result, b: Result) -> bool:
    """Совпадают ли документы и веса (с точностью до порядка вычислений)."""
    if [d for d, _ in a] != [d for d, _ in b]:
        return False
    return all(abs(x[1] - y[1]) < 1e-9 for x, y in zip(a, b))


def benchmark(index: InvertedIndex, docs: Dict[str, str], queries: List[str],
              top_n: int = 10, runs: int = 5, warmup: int = 2,
              baseline: Optional[LinearSearchBaseline] = None) -> List[dict]:
    """Сравнить три режима поиска.

    indexed    — поиск по posting-спискам;
    linear_pre — линейный проход, корпус токенизирован заранее;
    linear_raw — линейный проход с повторной токенизацией (naive_search).

    Возвращает по запросу медианы времени и ускорения. `warmup` — прогревочные
    прогоны, которые не учитываются (кэши, импорт, первый вызов).
    """
    runs = max(1, runs)
    warmup = max(0, warmup)
    base = baseline or LinearSearchBaseline(docs, index.use_stemming)
    out = []
    for q in queries:
        for _ in range(warmup):
            search_tfidf(index, q, top_n)
            base.search(q, top_n)
            naive_search(docs, q, top_n, index.use_stemming)

        ti, tp, tr = [], [], []
        same_pre = same_raw = True
        for _ in range(runs):
            t0 = time.perf_counter()
            r_idx = search_tfidf(index, q, top_n)
            t1 = time.perf_counter()
            r_pre = base.search(q, top_n)
            t2 = time.perf_counter()
            r_raw = naive_search(docs, q, top_n, index.use_stemming)
            t3 = time.perf_counter()

            ti.append(t1 - t0)
            tp.append(t2 - t1)
            tr.append(t3 - t2)
            same_pre = same_pre and _same_results(r_idx, r_pre)
            same_raw = same_raw and _same_results(r_idx, r_raw)

        mi, mp, mr = (statistics.median(ti), statistics.median(tp),
                      statistics.median(tr))
        out.append({
            "query": q,
            "indexed": mi,
            "linear_pre": mp,
            "linear_raw": mr,
            "speedup_pre": mp / max(mi, 1e-9),
            "speedup_raw": mr / max(mi, 1e-9),
            "same_pre": same_pre,
            "same_raw": same_raw,
            "stdev_indexed": statistics.pstdev(ti),
            "stdev_linear_pre": statistics.pstdev(tp),
            "stdev_linear_raw": statistics.pstdev(tr),
            # обратная совместимость со старым API
            "naive": mr,
            "speedup": mr / max(mi, 1e-9),
            "same_results": same_raw,
        })
    return out
