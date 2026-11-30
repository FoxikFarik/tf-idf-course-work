import os
import random
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from benchgen import synthetic_docs
from loader import load_documents
from index import InvertedIndex
from search import (BooleanQueryError, LinearSearchBaseline, benchmark,
                    naive_search, search_boolean, search_tfidf)

CORPUS = os.path.join(os.path.dirname(__file__), "..", "sample_corpus")
DOCS = load_documents(CORPUS)
IDX = InvertedIndex().build(DOCS)
B = lambda q: {d for d, _ in search_boolean(IDX, q)}


class T(unittest.TestCase):
    def test_zip_equals_folder(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "docs"
            root.mkdir()
            (root / "a.txt").write_text("hello world", encoding="utf-8")
            (root / "b.txt").write_text("привет мир", encoding="utf-8")
            zpath = Path(d) / "docs.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                for p in sorted(root.iterdir()):
                    zf.write(p, p.name)
            self.assertEqual(load_documents(str(zpath)), load_documents(str(root)))

    def test_positions(self):
        self.assertEqual(IDX.postings["python"]["python_data.txt"][:2], [0, 7])

    def test_ranking_order(self):
        res = search_tfidf(IDX, "нейронные сети обучение")
        self.assertEqual(res[0][0], "ml_intro.txt")
        s = [x for _, x in res]
        self.assertEqual(s, sorted(s, reverse=True))

    def test_naive_equals_indexed(self):
        linear = LinearSearchBaseline(DOCS)
        for q in ["python данные", "обратный индекс", "tf-idf weights", "поиск"]:
            a = search_tfidf(IDX, q, 20)
            b = naive_search(DOCS, q, 20)
            c = linear.search(q, 20)
            for other in (b, c):
                self.assertEqual([d for d, _ in a], [d for d, _ in other])
                for x, y in zip(a, other):
                    self.assertAlmostEqual(x[1], y[1], places=9)

    def test_randomized_differential(self):
        """Случайные корпуса/запросы: индекс, линейный pre и raw должны совпадать."""
        rng = random.Random(2024)
        vocab = ["поиск", "индекс", "данные", "python", "java", "сеть",
                 "слово", "текст", "a", "b", "1", "42"]
        for _ in range(25):
            n = rng.randint(1, 8)
            docs = {
                f"d{i}.txt": " ".join(rng.choices(vocab, k=rng.randint(0, 30)))
                for i in range(n)
            }
            idx = InvertedIndex().build(docs)
            linear = LinearSearchBaseline(docs)
            for _ in range(5):
                q = " ".join(rng.choices(vocab + ["missing"], k=rng.randint(1, 3)))
                a = search_tfidf(idx, q, 10)
                b = naive_search(docs, q, 10)
                c = linear.search(q, 10)
                self.assertEqual([d for d, _ in a], [d for d, _ in b], msg=q)
                self.assertEqual([d for d, _ in a], [d for d, _ in c], msg=q)
                for x, y in zip(a, b):
                    self.assertAlmostEqual(x[1], y[1], places=9)
                for x, y in zip(a, c):
                    self.assertAlmostEqual(x[1], y[1], places=9)

    def test_synthetic_corpus_is_deterministic(self):
        a = synthetic_docs(5, seed=7, vocab_size=50, avg_words=60)
        b = synthetic_docs(5, seed=7, vocab_size=50, avg_words=60)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 5)

    def test_benchmark_three_modes(self):
        stats = benchmark(IDX, DOCS, ["python данные"], top_n=5, runs=2, warmup=1)
        self.assertEqual(len(stats), 1)
        s = stats[0]
        for key in ("indexed", "linear_pre", "linear_raw",
                    "speedup_pre", "speedup_raw", "same_pre", "same_raw"):
            self.assertIn(key, s)
        self.assertTrue(s["same_pre"])
        self.assertTrue(s["same_raw"])
        self.assertGreater(s["speedup_pre"], 0.0)
        self.assertGreater(s["speedup_raw"], 0.0)

    def test_boolean(self):
        self.assertEqual(B("python AND java"), {"java_enterprise.txt"})
        self.assertNotIn("java_enterprise.txt", B("python AND NOT java"))
        self.assertEqual(B("python AND NOT java"), B("python NOT java"))
        self.assertEqual(B("борщ OR java"), {"cooking.txt", "java_enterprise.txt"})
        self.assertEqual(B("python AND (данные OR сети) AND NOT java"),
                         {"python_data.txt", "ml_intro.txt", "db_index.txt"})
        self.assertEqual(B('"обратный индекс"'), {"ir_basics.txt"})
        self.assertEqual(B('"слова обратный"'), set())
        self.assertEqual(B("NOT python"), set(IDX.doc_ids) - B("python"))

    def test_boolean_errors(self):
        for q in ["(python", "AND python", "python OR"]:
            with self.assertRaises(BooleanQueryError):
                search_boolean(IDX, q)

    def test_save_load(self):
        p = os.path.join(tempfile.mkdtemp(), "i.pkl"); IDX.save(p)
        self.assertEqual(InvertedIndex.load(p).postings, IDX.postings)

    def test_top_terms_and_restrict(self):
        top = IDX.top_terms("ml_intro.txt", 3)
        self.assertEqual(len(top), 3)
        self.assertEqual([w for _, w in top], sorted((w for _, w in top), reverse=True))
        full = dict(IDX.score(["python"], None))
        part = dict(IDX.score(["python"], None, restrict={"python_data.txt"}))
        self.assertEqual(part, {"python_data.txt": full["python_data.txt"]})

    def test_cache_signature(self):
        from loader import source_signature
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "a.txt"), "w") as f:
            f.write("hello world")
        s1 = source_signature(d)
        with open(os.path.join(d, "b.txt"), "w") as f:
            f.write("new doc")
        self.assertNotEqual(s1, source_signature(d))


if __name__ == "__main__":
    unittest.main()
