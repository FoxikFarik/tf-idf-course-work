"""Тема оформления GUI: тёмная палитра с одним аметистовым акцентом.

Приблизительно золотое сечение: панели 62/38, отступы —
соседние числа Фибоначчи (5/8/13/21/34), шрифты 12 -> 20 pt, контролы
34 px, радиус 8.
"""

# ---------- палитра ----------
BG = "#16181d"       # фон окна
PANEL = "#1d2027"    # панели/списки
FIELD = "#22262e"    # поля ввода и кнопки
BORDER = "#2e333d"   # рамки
TEXT = "#e8e6e1"     # основной текст
MUTED = "#9a9a93"    # второстепенный текст
ACCENT = "#9966CC"   # единственный акцент — аметист
SEL = "#2a2f3a"      # выделение в списках
HOVER = "#313845"    # нажатая кнопка

# ---------- отступы: ряд Фибоначчи ----------
SP_XS, SP_S, SP_M, SP_L, SP_XL = 5, 8, 13, 21, 34

FIELD_H = 34   # высота полей и кнопок
RADIUS = 8     # скругление контролов
FONT = "Segoe UI"


def build_qss() -> str:
    """Единый QSS для всего приложения."""
    return f"""
QWidget {{
    background: {BG}; color: {TEXT};
    font-family: "{FONT}"; font-size: 12pt;
}}
QMainWindow, QDialog {{ background: {BG}; }}
QLabel {{ background: transparent; }}
QLabel#section {{ color: {MUTED}; font-weight: 600; letter-spacing: 2px; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#score {{ color: {ACCENT}; font-size: 20pt; font-weight: 600; }}

QLineEdit {{
    background: {FIELD}; border: 1px solid {BORDER};
    border-radius: {RADIUS}px; padding: 0 {SP_M}px;
    min-height: {FIELD_H}px;
    selection-background-color: {ACCENT}; selection-color: {BG};
}}
QLineEdit:focus {{ border-color: {ACCENT}; }}

QPushButton {{
    background: {FIELD}; border: 1px solid {BORDER};
    border-radius: {RADIUS}px; padding: 0 {SP_M}px;
    min-height: {FIELD_H}px;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {HOVER}; }}
QPushButton:checked {{ background: {ACCENT}; color: {BG}; border-color: {ACCENT}; font-weight: 600; }}

QCheckBox {{ background: transparent; spacing: {SP_XS}px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border: 1px solid {BORDER}; border-radius: 5px; background: {FIELD};
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QListWidget, QTreeWidget, QTableWidget {{
    background: {PANEL}; border: 1px solid {BORDER};
    border-radius: {RADIUS}px; padding: {SP_XS}px; outline: 0;
    alternate-background-color: {PANEL};
}}
QListWidget::item {{ min-height: {FIELD_H}px; padding: 0 {SP_S}px; border-radius: 5px; }}
QListWidget::item:selected {{ background: {SEL}; color: {TEXT}; }}
QTreeWidget::item {{ min-height: 26px; }}
QTreeWidget::item:selected {{ background: {SEL}; color: {TEXT}; }}
QTableWidget::item {{ padding: 4px {SP_S}px; }}
QHeaderView::section {{
    background: {FIELD}; border: none;
    border-bottom: 1px solid {BORDER};
    padding: 4px {SP_S}px; color: {MUTED}; font-weight: 600;
}}

QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {MUTED}; }}
QSplitter::handle:horizontal {{ width: {SP_M}px; }}
QSplitter::handle:vertical {{ height: {SP_M}px; }}

QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: {FIELD_H}px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: {FIELD_H}px; }}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{ background: {MUTED}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QStatusBar {{ background: {BG}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QStatusBar QLabel {{ color: {MUTED}; }}
QToolTip {{
    background: {FIELD}; color: {TEXT};
    border: 1px solid {BORDER}; padding: 4px {SP_S}px;
}}
"""
