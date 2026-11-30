"""Обратный индекс с позициями и TF-IDF."""
import heapq
import math
import pickle
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from textproc import tokenize_positions


class InvertedIndex:
    def __init__(self, use_stemming: bool = True):
        self.use_stemming = use_stemming
        self.postings: Dict[str, Dict[str, List[int]]] = {}   # терм -> {doc: [позиции]}
        self.doc_ids: List[str] = []
        self.doc_len: Dict[str, int] = {}                      # число индексируемых термов
        self.idf_map: Dict[str, float] = {}
        self.weights: Dict[str, Dict[str, float]] = {}         # терм -> {doc: tf-idf}
        self.doc_norm: Dict[str, float] = {}

    # ---------- формулы ----------
    @staticmethod
    def tf_weight(count: int) -> float:
        return 1.0 + math.log(count) if count > 0 else 0.0

    def _idf(self, df: int) -> float:
        return math.log((1 + self.N) / (1 + df)) + 1.0     # сглаженный IDF

    # ---------- построение ----------
    def build(self, docs: Dict[str, str]) -> "InvertedIndex":
        self.postings, self.doc_len = {}, {}
        self.doc_ids = list(docs)
        post = self.postings
        for doc_id, text in docs.items():
            toks = tokenize_positions(text, self.use_stemming)
            self.doc_len[doc_id] = len(toks)
            for term, pos in toks:
                post.setdefault(term, {}).setdefault(doc_id, []).append(pos)
        self._compute_weights()
        return self

    def _compute_weights(self):
        tfw = self.tf_weight
        self.idf_map, self.weights = {}, {}
        sq: Dict[str, float] = dict.fromkeys(self.doc_ids, 0.0)
        for t, plist in self.postings.items():
            idf = self._idf(len(plist))          # одна формула IDF на весь класс
            self.idf_map[t] = idf
            w_t = {}
            for d, pos in plist.items():
                w = tfw(len(pos)) * idf
                w_t[d] = w
                sq[d] += w * w
            self.weights[t] = w_t
        # норма вектора документа; пустому документу ставим 1.0, чтобы не делить на 0
        self.doc_norm = {d: math.sqrt(v) if v else 1.0 for d, v in sq.items()}

    # ---------- статистика ----------
    @property
    def N(self) -> int:
        return len(self.doc_ids)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def vocab(self) -> List[str]:
        return sorted(self.postings)

    def top_terms(self, doc_id: str, n: int = 15) -> List[Tuple[str, float]]:
        pairs = ((t, w[doc_id]) for t, w in self.weights.items() if doc_id in w)
        return heapq.nlargest(n, pairs, key=lambda x: (x[1], x[0]))

    def dump(self, limit: int = 30) -> str:
        """Текстовый вид индекса: слово → документы[позиции].
        Показываем самые частые термы: так видны слова, а не числа и хвост."""
        lines = []
        candidates = [t for t in self.postings if not t.isdigit()]
        for t in sorted(candidates, key=lambda x: (-self.df(x), x))[:limit]:
            items = list(self.postings[t].items())
            parts = []
            for d, pos in items[:8]:
                shown = ",".join(map(str, pos[:5]))
                parts.append(f"{d}[{shown}{'…' if len(pos) > 5 else ''}]")
            if len(items) > 8:
                parts.append(f"… ещё {len(items) - 8} док.")
            lines.append(f"{t:<16} df={self.df(t):<3} → " + "; ".join(parts))
        if len(candidates) > limit:
            lines.append(f"... ещё {len(candidates) - limit} термов")
        return "\n".join(lines)

    # ---------- ранжирование (косинусная близость) ----------
    def score(self, q_terms: Iterable[str], top_n: Optional[int] = 10,
              restrict: Optional[set] = None) -> List[Tuple[str, float]]:
        """restrict — оценивать только эти документы (для булевых результатов)."""
        q = Counter(t for t in q_terms if t in self.postings)
        if not q:
            return []
        qw = {t: self.tf_weight(c) * self.idf_map[t] for t, c in q.items()}
        qnorm = math.sqrt(sum(w * w for w in qw.values()))
        acc: Dict[str, float] = {}
        get = acc.get
        for t, w in qw.items():
            for d, dw in self.weights[t].items():
                if restrict is None or d in restrict:
                    acc[d] = get(d, 0.0) + w * dw
        norm = self.doc_norm
        items = ((-s / (qnorm * norm[d]), d) for d, s in acc.items())
        best = heapq.nsmallest(top_n, items) if top_n else sorted(items)
        return [(d, -s) for s, d in best]

    # ---------- сохранение ----------
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str) -> "InvertedIndex":
        with open(path, "rb") as f:
            return pickle.load(f)
