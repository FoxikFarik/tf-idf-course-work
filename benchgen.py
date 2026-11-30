"""Детерминированная генерация синтетических корпусов для замеров масштабирования.

Словарь строится по Zipf-распределению: несколько очень частых термов и длинный
хвост редких. Длины документов — логнормальные. Этого достаточно, чтобы
проверить, как ведут себя индекс и линейный поиск при росте корпуса.
"""
import math
import random
from bisect import bisect_left
from typing import Dict, List


def synthetic_docs(n: int, seed: int = 42, vocab_size: int = 5000,
                   avg_words: int = 300, zipf_alpha: float = 1.1) -> Dict[str, str]:
    """Вернуть {doc_id: текст} из n документов.

    Одинаковые seed и параметры дают одинаковый корпус.
    """
    if n <= 0:
        return {}
    rng = random.Random(seed)
    vocab = [f"w{i:05d}" for i in range(1, vocab_size + 1)]

    # Кумулятивные веса для быстрой выборки из Zipf без random.choices на каждом слове.
    weights: List[float] = [1.0 / (i ** zipf_alpha) for i in range(1, vocab_size + 1)]
    cumulative: List[float] = []
    total = 0.0
    for w in weights:
        total += w
        cumulative.append(total)

    docs: Dict[str, str] = {}
    for i in range(n):
        length = int(rng.lognormvariate(math.log(avg_words), 0.45))
        length = max(50, min(length, avg_words * 6))
        words = []
        for _ in range(length):
            idx = bisect_left(cumulative, rng.random() * total)
            words.append(vocab[min(idx, vocab_size - 1)])
        docs[f"doc{i:05d}.txt"] = " ".join(words)
    return docs
