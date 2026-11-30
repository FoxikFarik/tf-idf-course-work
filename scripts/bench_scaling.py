#!/usr/bin/env python3
"""Замер индексного и линейного поиска на корпусах разного размера.

Пример:
    python scripts/bench_scaling.py --sizes 100,300,1000,3000,10000 --runs 5

Синтетические корпуса генерируются в памяти и не занимают диск.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from benchgen import synthetic_docs
from index import InvertedIndex
from search import LinearSearchBaseline, benchmark


def main():
    p = argparse.ArgumentParser(description="Масштабирование: индекс vs линейный поиск")
    p.add_argument("--sizes", default="100,300,1000,3000,10000")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vocab", type=int, default=5000)
    p.add_argument("--avg-words", type=int, default=300)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--json", default="scaling.json")
    p.add_argument("--viz", default="scaling.png")
    a = p.parse_args()

    sizes = [int(x) for x in a.sizes.split(",") if x.strip()]
    # Запросы разной селективности: частые и редкие термы словаря.
    qids = [1, 2, 10, 100, 1000]
    queries = [f"w{i:05d}" for i in qids if i <= a.vocab]
    queries.append("w00001 w00002")

    rows = []
    print(f"{'N':>7}{'термов':>9}{'индекс, мс':>13}{'pre, мс':>11}"
          f"{'raw, мс':>11}{'× pre':>9}{'× raw':>9}")
    for n in sizes:
        docs = synthetic_docs(n, seed=a.seed, vocab_size=a.vocab,
                              avg_words=a.avg_words)
        t0 = time.perf_counter()
        idx = InvertedIndex().build(docs)
        build_idx = time.perf_counter() - t0
        t0 = time.perf_counter()
        baseline = LinearSearchBaseline(docs)
        build_pre = time.perf_counter() - t0

        stats = benchmark(idx, docs, queries, top_n=a.top, runs=a.runs,
                          warmup=a.warmup, baseline=baseline)
        row = {
            "n": n,
            "docs": len(docs),
            "terms": len(idx.postings),
            "build_index": build_idx,
            "build_linear_pre": build_pre,
            "indexed": statistics.median(s["indexed"] for s in stats),
            "linear_pre": statistics.median(s["linear_pre"] for s in stats),
            "linear_raw": statistics.median(s["linear_raw"] for s in stats),
            "queries": queries,
        }
        row["speedup_pre"] = row["linear_pre"] / max(row["indexed"], 1e-12)
        row["speedup_raw"] = row["linear_raw"] / max(row["indexed"], 1e-12)
        rows.append(row)
        print(f"{n:>7}{row['terms']:>9}{row['indexed']*1000:>13.3f}"
              f"{row['linear_pre']*1000:>11.3f}{row['linear_raw']*1000:>11.3f}"
              f"{row['speedup_pre']:>8.1f}×{row['speedup_raw']:>8.1f}×")

    with open(a.json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n[json] {a.json}")

    try:
        from viz import plot_scaling
        plot_scaling(rows, a.viz)
        print(f"[viz] {a.viz}")
    except ImportError:
        print("matplotlib не установлен — график пропущен")


if __name__ == "__main__":
    main()
