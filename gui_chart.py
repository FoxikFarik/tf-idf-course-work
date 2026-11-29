"""График в GUI: топ-N результатов запроса на канве matplotlib в теме приложения.

Канва встроена в правую панель (нижние ~38% высоты). Без matplotlib
панель показывает заглушку, окно остаётся рабочим.
"""
from typing import List, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QStackedWidget, QVBoxLayout, QWidget

from gui_theme import ACCENT, BORDER, FONT, MUTED, PANEL, TEXT


def _short(name: str, n: int = 22) -> str:
    return name.split("/")[-1][:n]


class ChartPanel(QWidget):
    """Панель с графиком результатов; без matplotlib деградирует в подпись."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mode = "empty"                          # empty | message | plot
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack)

        self._placeholder = QLabel("график появится после поиска")
        self._placeholder.setObjectName("muted")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setWordWrap(True)
        self.stack.addWidget(self._placeholder)       # index 0

        try:
            import matplotlib
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
        except ImportError:
            self.canvas = None
            self._placeholder.setText("график недоступен: pip install matplotlib")
        else:
            matplotlib.rcParams.update({
                "font.family": FONT, "font.size": 9,
                "axes.edgecolor": BORDER, "axes.labelcolor": MUTED,
                "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
            })
            self.fig = Figure(facecolor=PANEL)
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.stack.addWidget(self.canvas)         # index 1

    # ---------- публичное ----------
    @property
    def has_plot(self) -> bool:
        return self._mode == "plot"

    def show_message(self, text: str):
        self._mode = "message"
        self._placeholder.setText(text)
        self.stack.setCurrentIndex(0)

    def show_results(self, results: List[Tuple[str, float]], query: str):
        """Горизонтальные бары: релевантность документов последнего запроса."""
        if self.canvas is None:
            return
        if not results:
            self.show_message("ничего не найдено")
            return
        if all(abs(s) < 1e-12 for _, s in results):
            self.show_message("нет положительных термов — нечего ранжировать")
            return
        self._draw(results, query)
        self._mode = "plot"
        self.stack.setCurrentIndex(1)

    # ---------- отрисовка ----------
    def _draw(self, results, query):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PANEL)
        labels = [_short(d) for d, _ in results][::-1]
        scores = [s for _, s in results][::-1]
        bars = ax.barh(labels, scores, color=ACCENT, height=0.62)
        top = max(scores)
        ax.set_xlim(0, top * 1.18)
        for b, s in zip(bars, scores):
            ax.text(s + top * 0.02, b.get_y() + b.get_height() / 2,
                    f"{s:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_title(f"Топ-{len(results)}: «{query}»", fontsize=10, loc="left")
        ax.set_xlabel("релевантность (косинус TF-IDF)", fontsize=8)
        ax.tick_params(axis="y", labelsize=8, length=0)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", color=BORDER, alpha=0.4, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        self.fig.tight_layout(pad=1.2)
        self.canvas.draw_idle()
