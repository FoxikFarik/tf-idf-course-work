import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from loader import load_documents
from index import InvertedIndex
from search import search_tfidf, search_boolean, naive_search, BooleanQueryError

CORPUS = os.path.join(os.path.dirname(__file__), "..", "sample_corpus")
DOCS = load_documents(CORPUS)
IDX = InvertedIndex().build(DOCS)
B = lambda q: {d for d, _ in search_boolean(IDX, q)}


class T(unittest.TestCase):
    def test_zip_equals_folder(self):
        z = load_documents(CORPUS + ".zip")
        self.assertEqual({os.path.basename(k) for k in z}, set(DOCS))

    def test_positions(self):
        self.assertEqual(IDX.postings["python"]["python_data.txt"][:2], [0, 7])

    def test_ranking_order(self):
        res = search_tfidf(IDX, "нейронные сети обучение")
        self.assertEqual(res[0][0], "ml_intro.txt")
        s = [x for _, x in res]
        self.assertEqual(s, sorted(s, reverse=True))

    def test_naive_equals_indexed(self):
        for q in ["python данные", "обратный индекс", "tf-idf weights", "поиск"]:
            a, b = search_tfidf(IDX, q, 20), naive_search(DOCS, q, 20)
            self.assertEqual([d for d, _ in a], [d for d, _ in b])
            for x, y in zip(a, b):
                self.assertAlmostEqual(x[1], y[1], places=9)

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
