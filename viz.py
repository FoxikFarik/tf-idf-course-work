"""Визуализация: индекс (термы × документы), топ-N результатов, бенчмарк."""
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from index import InvertedIndex


def _short(name: str, n: int = 18) -> str:
    return name.split("/")[-1][:n]


def plot_index(index: InvertedIndex, out: str, max_terms: int = 25, max_docs: int = 15):
    """Тепловая карта: строки — слова, столбцы — документы, цвет — вес TF-IDF."""
    candidates = [t for t in index.postings if not t.isdigit()]
    if not candidates:
        candidates = list(index.postings)
    terms = sorted(candidates, key=lambda t: -sum(index.weights[t].values()))[:max_terms]
    docs = index.doc_ids[:max_docs]
    data = [[index.weights[t].get(d, 0.0) for d in docs] for t in terms]
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(docs) + 3), max(4, 0.3 * len(terms) + 2)))
    im = ax.imshow(data, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(docs)), [_short(d) for d in docs], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(terms)), [f"{t} (df={index.df(t)})" for t in terms], fontsize=8)
    fig.colorbar(im, label="TF-IDF")
    ax.set_title("Обратный индекс: слово → документы (вес TF-IDF)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_top_results(results: List[Tuple[str, float]], query: str, out: str):
    labels = [_short(d, 35) for d, _ in results][::-1]
    scores = [s for _, s in results][::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * len(results) + 1)))
    bars = ax.barh(labels, scores, color="#55A868")
    for b, s in zip(bars, scores):
        ax.text(s, b.get_y() + b.get_height() / 2, f" {s:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Релевантность (косинус TF-IDF)")
    ax.set_title(f"Топ-{len(results)}: «{query}»")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_benchmark(stats: List[dict], out: str):
    import numpy as np
    x = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(stats) + 2), 4.8))
    ax.bar(x - 0.27, [s["indexed"] * 1000 for s in stats], 0.27,
           label="Индекс", color="#4C72B0")
    ax.bar(x, [s["linear_pre"] * 1000 for s in stats], 0.27,
           label="Линейный (pre)", color="#DD8452")
    ax.bar(x + 0.27, [s["linear_raw"] * 1000 for s in stats], 0.27,
           label="Линейный (raw)", color="#C44E52")
    ax.set_xticks(x, [s["query"][:18] for s in stats], rotation=20, ha="right")
    ax.set_ylabel("мс (медиана)"); ax.set_yscale("log"); ax.legend()
    ax.set_title("Индексный vs линейный поиск")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_scaling(stats: List[dict], out: str):
    """Время поиска и ускорение в зависимости от числа документов."""
    import numpy as np
    n = np.array([s["n"] for s in stats])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(n, [s["indexed"] * 1000 for s in stats], "o-", label="Индекс", color="#4C72B0")
    ax1.plot(n, [s["linear_pre"] * 1000 for s in stats], "s-", label="Линейный (pre)", color="#DD8452")
    ax1.plot(n, [s["linear_raw"] * 1000 for s in stats], "^-", label="Линейный (raw)", color="#C44E52")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlabel("документов"); ax1.set_ylabel("мс на запрос (медиана)")
    ax1.set_title("Время поиска vs размер корпуса"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(n, [s["speedup_pre"] for s in stats], "s-", label="× к linear pre", color="#DD8452")
    ax2.plot(n, [s["speedup_raw"] for s in stats], "^-", label="× к linear raw", color="#C44E52")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("документов"); ax2.set_ylabel("ускорение, раз")
    ax2.set_title("Выигрыш индекса"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
