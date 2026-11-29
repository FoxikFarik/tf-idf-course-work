# IR-система: обратный индекс + TF-IDF

Зависимости: Python 3.9+, `matplotlib` (только для графиков). NLTK не нужен.

```
python main.py index  sample_corpus --show 30 --viz index.png   # индекс: слово → документы[позиции]
python main.py tfidf  sample_corpus.zip ml_intro -n 10          # TF-IDF слов документа
python main.py search sample_corpus "нейронные сети" -n 5 --viz top.png
python main.py bool   sample_corpus 'python AND (данные OR сети) AND NOT java'
python main.py bool   sample_corpus '"обратный индекс" NOT java'   # фразы, неявный AND
python main.py bench  sample_corpus --runs 5 --viz bench.png    # индекс vs наивный поиск
python main.py shell  sample_corpus                             # интерактивный режим
python tests/test_ir.py                                         # тесты
```
Общие флаги: `--no-stem`, `--cache index.pkl`, `-n TOP`. Источник — папка или `.zip`.

## Как это устроено
- **Индекс**: `терм -> {документ: [позиции]}` (позиции считаются по всем словам, включая стоп-слова).
- **TF-IDF**: `tf = 1 + ln(count)`, `idf = ln((1+N)/(1+df)) + 1`, вес = `tf·idf`.
- **Ранжирование**: косинус между TF-IDF-векторами запроса и документа; обход только postings термов запроса.
- **Булев поиск**: `NOT > AND > OR`, скобки, фразы в кавычках, неявный AND, алиасы И/ИЛИ/НЕ.
  Найденные документы ранжируются по TF-IDF положительных термов.
- **Наивный поиск**: полный перебор с повторной токенизацией всех текстов, та же формула → результаты идентичны,
  бенчмарк проверяет совпадение.
