#!/usr/bin/env python3
"""IR-система: обратный индекс + TF-IDF. Запуск: python main.py --help"""
import argparse
import json
import os
import pickle
import sys
import time

from index import InvertedIndex
from loader import load_documents, source_signature
from search import BooleanQueryError, benchmark, naive_search, search_boolean, search_tfidf


CACHE_VERSION = 2
HERE = os.path.dirname(os.path.abspath(__file__))


def resolve_source(path: str) -> str:
    """Путь как задан; если не найден — относительно папки со скриптом."""
    if os.path.exists(path):
        return path
    alt = os.path.join(HERE, path)
    return alt if os.path.exists(alt) else path


def get_index(args):
    """Загрузка коллекции и индекса. --cache: pickle с проверкой, что источник
    и режим стемминга не изменились (иначе индекс строится заново)."""
    args.source = resolve_source(args.source)
    sig = (CACHE_VERSION, source_signature(args.source), not args.no_stem) if args.cache else None
    if args.cache and os.path.exists(args.cache):
        try:
            with open(args.cache, "rb") as f:
                cached_sig, docs, idx = pickle.load(f)
            if cached_sig == sig:
                print(f"[кэш] загружен {args.cache}")
                return docs, idx
            print("[кэш] устарел, перестраиваю индекс")
        except Exception:
            print("[кэш] не удалось прочитать, перестраиваю индекс")
    t0 = time.perf_counter()
    docs = load_documents(args.source)
    if not docs:
        sys.exit("Текстовые документы не найдены.")
    idx = InvertedIndex(use_stemming=not args.no_stem).build(docs)
    print(f"[индекс] документов: {idx.N}, термов: {len(idx.postings)}, "
          f"время: {time.perf_counter() - t0:.3f} с")
    if args.cache:
        with open(args.cache, "wb") as f:
            pickle.dump((sig, docs, idx), f, protocol=pickle.HIGHEST_PROTOCOL)
    return docs, idx


def show(results, title):
    print(f"\n{title}: найдено {len(results)}")
    for i, (d, s) in enumerate(results, 1):
        print(f"{i:>3}. {s:7.4f}  {d}")


def cmd_index(a):
    _, idx = get_index(a)
    print(idx.dump(a.show))
    if a.viz:
        from viz import plot_index; plot_index(idx, a.viz); print(f"[viz] {a.viz}")


def cmd_tfidf(a):
    _, idx = get_index(a)
    matches = [d for d in idx.doc_ids if a.doc in d]
    if not matches:
        sys.exit(f"Документ «{a.doc}» не найден.")
    d = matches[0]
    print(f"\nTF-IDF слов документа {d}:")
    for t, w in idx.top_terms(d, a.top):
            print(f"  {t:<18} tf={idx.tf_weight(len(idx.postings[t][d])):.3f} "
                  f"idf={idx.idf_map[t]:.3f} tf-idf={w:.3f}")


def cmd_search(a):
    _, idx = get_index(a)
    t0 = time.perf_counter()
    res = search_tfidf(idx, a.query, a.top)
    dt = (time.perf_counter() - t0) * 1000
    show(res, f"TF-IDF «{a.query}» ({dt:.2f} мс)")
    if a.viz and res:
        from viz import plot_top_results; plot_top_results(res, a.query, a.viz); print(f"[viz] {a.viz}")


def cmd_bool(a):
    _, idx = get_index(a)
    try:
        res = search_boolean(idx, a.query, a.top)
    except BooleanQueryError as e:
        sys.exit(f"Ошибка запроса: {e}")
    show(res, f"Булев «{a.query}»")
    if a.viz and res:
        from viz import plot_top_results; plot_top_results(res, a.query, a.viz); print(f"[viz] {a.viz}")


def cmd_bench(a):
    docs, idx = get_index(a)
    queries = a.queries or ["поиск", "данные", "система", "информация"]
    stats = benchmark(idx, docs, queries, a.top, a.runs,
                      warmup=getattr(a, "warmup", 2))
    print(f"\n{'запрос':<24}{'индекс, мс':>12}{'лин. pre, мс':>14}"
          f"{'лин. raw, мс':>14}{'× pre':>9}{'× raw':>9}  совпадение")
    for s in stats:
        same = "да" if s["same_pre"] and s["same_raw"] else "НЕТ"
        print(f"{s['query'][:23]:<24}{s['indexed']*1000:>12.3f}"
              f"{s['linear_pre']*1000:>14.3f}{s['linear_raw']*1000:>14.3f}"
              f"{s['speedup_pre']:>8.1f}×{s['speedup_raw']:>8.1f}×  {same}")
    print("\npre — корпус токенизирован заранее; raw — токенизация всех документов "
          "на каждый запрос.")
    out_json = getattr(a, "json", None)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"[json] {out_json}")
    if a.viz:
        from viz import plot_benchmark; plot_benchmark(stats, a.viz); print(f"[viz] {a.viz}")


def cmd_shell(a):
    docs, idx = get_index(a)
    print("Запрос (ранжирование); «b: запрос» — булев; «!запрос» — сравнение с линейным; пусто — выход.")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        try:
            if q.startswith("b:"):
                show(search_boolean(idx, q[2:].strip(), a.top), "Булев")
            elif q.startswith("!"):
                for s in benchmark(idx, docs, [q[1:].strip()], a.top, 3, warmup=1):
                    print(f"индекс {s['indexed']*1000:.3f} мс | "
                          f"линейный pre {s['linear_pre']*1000:.3f} мс (×{s['speedup_pre']:.1f}) | "
                          f"raw {s['linear_raw']*1000:.3f} мс (×{s['speedup_raw']:.1f})")
            else:
                show(search_tfidf(idx, q, a.top), "TF-IDF")
        except BooleanQueryError as e:
            print("Ошибка запроса:", e)


def run_demo():
    """Запуск без аргументов (PyCharm → Current File): показывает все возможности
    на sample_corpus, сохраняет PNG рядом со скриптом и открывает интерактивный поиск."""
    src = next((p for p in (os.path.join(HERE, "sample_corpus"),
                            os.path.join(HERE, "sample_corpus.zip")) if os.path.exists(p)), None)
    if src is None:
        sys.exit("Не найден sample_corpus. Запустите: python main.py search <папка> \"запрос\"")
    out = lambda name: os.path.join(HERE, name)
    bench_src = next((p for p in (os.path.join(HERE, "bench_corpus"),
                                  os.path.join(HERE, "bench_corpus.zip"))
                      if os.path.exists(p)), src)
    A = lambda **kw: argparse.Namespace(source=src, no_stem=False, cache=None, top=5, **kw)
    A_bench = lambda **kw: argparse.Namespace(
        source=bench_src, no_stem=False, cache=None, top=5, **kw)
    sections = [
        ("ИНДЕКС: слово → документы[позиции]", cmd_index, A(show=12, viz=out("index.png"))),
        ("TF-IDF слов документа ml_intro", cmd_tfidf, A(doc="ml_intro")),
        ("ПОИСК с ранжированием", cmd_search, A(query="нейронные сети обучение", viz=out("top.png"))),
        ("БУЛЕВ ПОИСК", cmd_bool, A(query="python AND (данные OR сети) AND NOT java", viz=None)),
        ("БУЛЕВ ПОИСК с фразой", cmd_bool, A(query='"обратный индекс" NOT java', viz=None)),
        ("СРАВНЕНИЕ с линейным поиском", cmd_bench,
         A_bench(queries=["поиск", "данные", "система", "информация"],
                 runs=5, warmup=2, json=None, viz=out("bench.png"))),
    ]
    for title, fn, ns in sections:
        print(f"\n{'=' * 8} {title} {'=' * 8}")
        fn(ns)
    print(f"\nКартинки сохранены в {HERE}: index.png, top.png, bench.png")
    print("\nИнтерактивный режим (пустая строка — выход).")
    cmd_shell(A())


def main():
    if len(sys.argv) == 1:
        return run_demo()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("source", help="папка или .zip с текстами")
    common.add_argument("--no-stem", action="store_true", help="отключить стемминг")
    common.add_argument("--cache", help="файл-кэш индекса (pickle)")
    common.add_argument("-n", "--top", type=int, default=10)
    p = argparse.ArgumentParser(description="Поиск: обратный индекс + TF-IDF")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("index", parents=[common], help="построить и показать индекс")
    s.add_argument("--show", type=int, default=30, help="сколько термов вывести")
    s.add_argument("--viz", help="PNG с картой индекса"); s.set_defaults(f=cmd_index)

    s = sp.add_parser("tfidf", parents=[common], help="TF-IDF слов документа")
    s.add_argument("doc", help="часть имени документа"); s.set_defaults(f=cmd_tfidf)

    s = sp.add_parser("search", parents=[common], help="ранжированный поиск")
    s.add_argument("query"); s.add_argument("--viz", help="PNG с топ-N"); s.set_defaults(f=cmd_search)

    s = sp.add_parser("bool", parents=[common], help="булев поиск")
    s.add_argument("query"); s.add_argument("--viz"); s.set_defaults(f=cmd_bool)

    s = sp.add_parser("bench", parents=[common], help="индекс vs линейный поиск")
    s.add_argument("-q", "--queries", nargs="+")
    s.add_argument("--runs", type=int, default=10, help="замеров на запрос (по умолчанию 10)")
    s.add_argument("--warmup", type=int, default=2, help="прогревочных прогонов")
    s.add_argument("--json", help="сохранить результаты в JSON")
    s.add_argument("--viz", help="PNG с графиком"); s.set_defaults(f=cmd_bench)

    s = sp.add_parser("shell", parents=[common], help="интерактивный режим"); s.set_defaults(f=cmd_shell)
    a = p.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
