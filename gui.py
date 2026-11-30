"""GUI: окно «Поиск в центре» (каркас 62/38) поверх CLI-логики проекта.

Слева — корпус и визуализация индекса (терм -> документы), справа —
запрос, ранжированные результаты, график топ-N (его можно вынести в отдельное
окно) и кнопка сравнения с линейным поиском. Запуск: python gui.py
"""
from __future__ import annotations

import os
import re
import sys
import time

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from gui_chart import ChartPanel
from gui_theme import SP_L, SP_M, SP_S, FIELD_H, build_qss
from index import InvertedIndex
from loader import load_documents
from search import BooleanQueryError, benchmark, search_boolean, search_tfidf

HERE = os.path.dirname(os.path.abspath(__file__))
TOP_N = 10
# Булев режим распознаём по ОПЕРАТОРАМ ЗАГЛАВНЫМИ (как в поисковиках),
# чтобы слово «не» в обычной фразе не превращало запрос в булев.
_BOOL_RE = re.compile(r"\b(?:AND|OR|NOT|И|ИЛИ|НЕ)\b")


def resolve_source(path: str) -> str:
    """Путь как задан; если не найден — относительно папки со скриптом."""
    if os.path.exists(path):
        return path
    alt = os.path.join(HERE, path)
    return alt if os.path.exists(alt) else path


class SearchWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("IR-система — поиск")
        self.resize(987, 610)                     # соседние числа Фибоначчи
        self.setMinimumSize(830, 520)
        self.docs: dict = {}
        self.index: InvertedIndex | None = None
        self._last_query = ""
        self._last_results: list = []
        self._graph_window: QMainWindow | None = None
        self._detached_chart: ChartPanel | None = None
        self._chart_sizes: list[int] = []
        self._build_ui()
        self._autostart_corpus()

    # ---------- интерфейс ----------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(SP_L, SP_L, SP_L, SP_L)

        # Панели закреплены: layout вместо QSplitter — тащить нечего,
        # stretch 38/62 держит пропорцию и при растяжении окна.
        body = QHBoxLayout()
        body.setSpacing(SP_M)
        body.addWidget(self._left_panel(), 38)
        body.addWidget(self._right_panel(), 62)   # золотое сечение ~38/62
        root.addLayout(body)

        self.statusBar().showMessage("корпус не загружен")

    def _left_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SP_S)

        sec = QLabel("КОРПУС")
        sec.setObjectName("section")
        lay.addWidget(sec)

        row = QHBoxLayout()
        row.setSpacing(SP_S)
        b_folder = QPushButton("Папка…")
        b_folder.clicked.connect(self._open_folder)
        b_zip = QPushButton("Архив…")
        b_zip.clicked.connect(self._open_zip)
        row.addWidget(b_folder)
        row.addWidget(b_zip)
        lay.addLayout(row)

        self.stem_box = QCheckBox("Стемминг")
        self.stem_box.setChecked(True)
        self.stem_box.toggled.connect(self._on_stem_toggled)
        lay.addWidget(self.stem_box)

        self.corpus_info = QLabel("корпус не загружен")
        self.corpus_info.setObjectName("muted")
        lay.addWidget(self.corpus_info)

        lay.addSpacing(SP_L)
        sec = QLabel("ИНДЕКС")
        sec.setObjectName("section")
        lay.addWidget(sec)

        self.term_filter = QLineEdit()
        self.term_filter.setPlaceholderText("фильтр термов…")
        self.term_filter.textChanged.connect(lambda _: self._rebuild_tree())
        lay.addWidget(self.term_filter)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["терм", "док"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.tree, 1)
        return w

    def _right_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(SP_M)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText('Запрос: слова, "фраза", операторы AND OR NOT…')
        self.search_box.returnPressed.connect(self._on_search)
        lay.addWidget(self.search_box)

        self.hint = QLabel('булевы операторы — заглавными: AND OR NOT (И, ИЛИ, НЕ); "фраза в кавычках"')
        self.hint.setObjectName("muted")
        lay.addWidget(self.hint)

        self.results = QListWidget()
        self.results.itemDoubleClicked.connect(
            lambda item: self._show_tfidf(item.data(Qt.ItemDataRole.UserRole)))

        # Результаты и график — на вертикальном сплиттере: график можно
        # увеличить, потянув ручку вверх; старт 377/233 (соседние числа
        # Фибоначчи, ~62/38).
        self.stack = QSplitter(Qt.Orientation.Vertical)
        self.stack.setHandleWidth(SP_S)
        self.stack.setChildrenCollapsible(False)
        self.stack.addWidget(self.results)
        self.chart = ChartPanel()
        self.stack.addWidget(self.chart)
        self.stack.setStretchFactor(0, 62)
        self.stack.setStretchFactor(1, 38)
        self.stack.setSizes([377, 233])
        lay.addWidget(self.stack, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(SP_S)
        self.detach_btn = QPushButton("График в окне")
        self.detach_btn.setToolTip("Вынести график в отдельное окно, освободив место результатам")
        self.detach_btn.clicked.connect(self._toggle_graph_window)
        bottom.addWidget(self.detach_btn)
        self.compare_btn = QPushButton("Сравнить с линейным")
        self.compare_btn.setToolTip("Замерить индексный, линейный pre и linear raw на текущем запросе")
        self.compare_btn.setEnabled(False)
        self.compare_btn.clicked.connect(self._run_compare)
        bottom.addWidget(self.compare_btn)
        self.bench = QLabel("поиск: —")
        self.bench.setObjectName("muted")
        self.bench.setWordWrap(True)
        bottom.addWidget(self.bench, 1)
        lay.addLayout(bottom)
        return w

    # ---------- загрузка корпуса ----------
    def _autostart_corpus(self):
        """При старте тихо грузим sample_corpus, чтобы окно сразу живое."""
        for cand in ("sample_corpus", "sample_corpus.zip"):
            src = resolve_source(cand)
            if os.path.exists(src):
                self.load_corpus(src)
                return

    def _open_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Папка с текстами")
        if path:
            self.load_corpus(path)

    def _open_zip(self):
        path, _ = QFileDialog.getOpenFileName(self, "ZIP-архив с текстами", "", "Архивы (*.zip)")
        if path:
            self.load_corpus(path)

    def _on_stem_toggled(self):
        if self.docs:
            self.load_corpus(self._current_source)

    def load_corpus(self, source: str):
        """Загрузка документа/архива и построение индекса; публичный метод (тесты)."""
        try:
            docs = load_documents(source)
        except (ValueError, OSError) as e:
            QMessageBox.critical(self, "Загрузка корпуса", str(e))
            return
        if not docs:
            QMessageBox.warning(self, "Загрузка корпуса", "Текстовые документы не найдены.")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            t0 = time.perf_counter()
            idx = InvertedIndex(use_stemming=self.stem_box.isChecked()).build(docs)
            dt = time.perf_counter() - t0
        finally:
            QApplication.restoreOverrideCursor()
        self._current_source = source
        self.docs, self.index = docs, idx
        self.search_box.setEnabled(True)
        self.compare_btn.setEnabled(True)
        self.bench.setText("поиск: —")
        self._last_query = ""
        self._last_results = []
        self._clear_chart("график появится после поиска")
        self.corpus_info.setText(
            f"{idx.N} документ(ов) · {len(idx.postings)} термов · {dt:.3f} с")
        self.statusBar().showMessage(source)
        self.term_filter.blockSignals(True)
        self.term_filter.clear()
        self.term_filter.blockSignals(False)
        self._rebuild_tree()

    # ---------- поиск ----------
    def _on_search(self):
        self.run_search(self.search_box.text())

    def run_search(self, query: str) -> list:
        """Выполнить запрос и обновить результаты; публичный метод (тесты)."""
        if self.index is None:
            return []
        query = query.strip()
        if not query:
            self.results.clear()
            self.bench.setText("поиск: —")
            self._last_query = ""
            self._last_results = []
            self._clear_chart("график появится после поиска")
            return []
        self._last_query = query
        if _BOOL_RE.search(query):
            try:
                t0 = time.perf_counter()
                res = search_boolean(self.index, query, TOP_N)
                dt = time.perf_counter() - t0
            except BooleanQueryError as e:
                QMessageBox.warning(self, "Ошибка запроса", str(e))
                return []
            self.bench.setText(f"булев поиск: {dt * 1000:.2f} мс · найдено {len(res)}")
        else:
            t0 = time.perf_counter()
            res = search_tfidf(self.index, query, TOP_N)
            dt = time.perf_counter() - t0
            self.bench.setText(f"поиск: {dt * 1000:.2f} мс · найдено {len(res)}")
        self._fill_results(res)
        self._last_results = res
        self._render_chart(res, query)
        return res

    # ---------- график: встроенный / отдельное окно ----------
    def _render_chart(self, results, query: str):
        self.chart.show_results(results, query)
        if self._detached_chart is not None:
            self._detached_chart.show_results(results, query)

    def _clear_chart(self, message: str):
        self.chart.show_message(message)
        if self._detached_chart is not None:
            self._detached_chart.show_message(message)

    def _toggle_graph_window(self):
        """Вынести график в отдельное окно и вернуть обратно."""
        if self._graph_window is not None:
            self._graph_window.close()
            return

        win = QMainWindow(self)
        win.setWindowTitle("График — IR-система")
        win.resize(760, 520)
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        chart = ChartPanel()
        win.setCentralWidget(chart)
        win.destroyed.connect(self._on_graph_window_closed)

        self._graph_window = win
        self._detached_chart = chart
        self.detach_btn.setText("Вернуть график")

        # Освобождаем место результатам, пока график живёт в своём окне.
        self._chart_sizes = self.stack.sizes()
        self.chart.hide()
        if self._last_results:
            chart.show_results(self._last_results, self._last_query)
        else:
            chart.show_message("график появится после поиска")
        win.show()

    def _on_graph_window_closed(self, *_):
        self._graph_window = None
        self._detached_chart = None
        self.detach_btn.setText("График в окне")
        self.chart.show()
        if self._chart_sizes:
            self.stack.setSizes(self._chart_sizes)
        if self._last_results:
            self.chart.show_results(self._last_results, self._last_query)
        else:
            self.chart.show_message("график появится после поиска")

    def _run_compare(self):
        """Явное сравнение с линейными baseline — чтобы не тормозить каждый поиск."""
        if self.index is None:
            return
        query = (getattr(self, "_last_query", "") or self.search_box.text()).strip()
        if not query:
            return
        if _BOOL_RE.search(query):
            QMessageBox.information(
                self, "Сравнение",
                "Сравнение доступно для ранжированного запроса, без булевых операторов.")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            stats = benchmark(self.index, self.docs, [query], TOP_N,
                              runs=3, warmup=1)[0]
        finally:
            QApplication.restoreOverrideCursor()
        same = "да" if stats["same_pre"] and stats["same_raw"] else "НЕТ"
        self.bench.setText(
            f"индекс {stats['indexed'] * 1000:.2f} мс · pre {stats['linear_pre'] * 1000:.2f} мс "
            f"(×{stats['speedup_pre']:.1f}) · raw {stats['linear_raw'] * 1000:.2f} мс "
            f"(×{stats['speedup_raw']:.1f}) · совпадение: {same}")

    def _fill_results(self, res):
        self.results.clear()
        for doc, score in res:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, doc)
            item.setToolTip(doc)
            item.setSizeHint(QSize(0, FIELD_H))
            self.results.addItem(item)
            row = QWidget()
            lay = QHBoxLayout(row)
            lay.setContentsMargins(SP_S, 0, SP_S, 0)
            lay.setSpacing(SP_S)
            score_lbl = QLabel(f"{score:.4f}")
            score_lbl.setObjectName("score")
            score_lbl.setFixedWidth(86)
            score_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            doc_lbl = QLabel(doc)
            lay.addWidget(score_lbl)
            lay.addWidget(doc_lbl, 1)
            self.results.setItemWidget(item, row)
        if not res:
            self.bench.setText(f"{self.bench.text()} · ничего не найдено")

    # ---------- визуализация индекса ----------
    def _rebuild_tree(self):
        self.tree.clear()
        if self.index is None:
            return
        f = self.term_filter.text().strip().lower()
        for term in self.index.vocab():
            if f and f not in term:
                continue
            node = QTreeWidgetItem([term, str(self.index.df(term))])
            for doc, positions in self.index.postings[term].items():
                QTreeWidgetItem(node, [f"{doc} ×{len(positions)}", ""])
            self.tree.addTopLevelItem(node)

    # ---------- TF-IDF документа ----------
    def _show_tfidf(self, doc: str | None):
        if self.index is None or doc is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"TF-IDF — {doc}")
        dlg.resize(420, 480)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(SP_L, SP_L, SP_L, SP_L)
        lay.setSpacing(SP_M)

        rows = self.index.top_terms(doc, 15)
        table = QTableWidget(len(rows), 4)
        table.setHorizontalHeaderLabels(["терм", "tf", "idf", "tf-idf"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for i, (term, weight) in enumerate(rows):
            tf = self.index.tf_weight(len(self.index.postings[term][doc]))
            for col, text in enumerate((term, f"{tf:.3f}",
                                        f"{self.index.idf_map[term]:.3f}", f"{weight:.3f}")):
                item = QTableWidgetItem(text)
                if col:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(i, col, item)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(table)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dlg.reject)
        buttons.clicked.connect(dlg.reject)
        lay.addWidget(buttons)
        dlg.exec()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(build_qss())
    app.setStyle("Fusion")
    win = SearchWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
