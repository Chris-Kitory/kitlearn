"""Thèmes visuels de KitLearn (palettes sombre / claire + feuille de style Qt)."""

DARK = dict(
    bg="#0D1220", sidebar="#0A0F1B", surface="#151B2D", surface2="#1C2439", alt="#181F33",
    border="#27304A", text="#E8ECF8", muted="#8591B0", disabled="#4A5472",
    accent="#5B8CFF", accent_hover="#7BA2FF", accent_soft="#1E2B52", accent_border="#2E417A",
    ok="#3DD6A3", warn="#FFB454", bad="#FF6B7A",
    warn_bg="#3A2C14", bad_bg="#3A1B22", banner_bg="#2A2113", banner_border="#5A4220",
    scroll_hover="#3A4568",
    series=["#5B8CFF", "#FF8A5B", "#3DD6A3", "#C77DFF", "#FFD166"],
)

LIGHT = dict(
    bg="#F3F5FA", sidebar="#FFFFFF", surface="#FFFFFF", surface2="#EEF1F8", alt="#F7F9FC",
    border="#DCE1EE", text="#1B2236", muted="#667291", disabled="#AEB6CB",
    accent="#3B6FE0", accent_hover="#2A5BC8", accent_soft="#E3EBFD", accent_border="#B8CCF5",
    ok="#14A97B", warn="#B86E0B", bad="#D6455A",
    warn_bg="#FFE9C2", bad_bg="#FFD9DE", banner_bg="#FFF4E0", banner_border="#F0D29A",
    scroll_hover="#B9C1D6",
    series=["#3B6FE0", "#E8743B", "#14A97B", "#9B51E0", "#D9A400"],
)

PALETTES = {"dark": DARK, "light": LIGHT}
MODE = "dark"
C = dict(DARK)  # palette active, modifiée en place par set_mode()

FONT = '"Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif'


def set_mode(mode: str):
    global MODE
    MODE = mode if mode in PALETTES else "dark"
    C.clear()
    C.update(PALETTES[MODE])


def stylesheet() -> str:
    return f"""
* {{ font-family: {FONT}; font-size: 13px; color: {C['text']}; }}
QMainWindow, QWidget#Root {{ background: {C['bg']}; }}
QWidget {{ background: transparent; }}
QToolTip {{ background: {C['surface2']}; color: {C['text']}; border: 1px solid {C['border']}; padding: 4px 8px; }}

QFrame#Sidebar {{ background: {C['sidebar']}; border-right: 1px solid {C['border']}; }}
QLabel#Brand {{ font-size: 22px; font-weight: 800; letter-spacing: 0.5px; }}
QLabel#BrandSub {{ color: {C['muted']}; font-size: 11px; }}
QLabel#NavSection {{ color: {C['muted']}; font-size: 10px; font-weight: 700; letter-spacing: 1.5px; }}
QPushButton#Nav {{
    text-align: left; padding: 11px 14px; border: none; border-radius: 10px;
    color: {C['muted']}; font-size: 13px; font-weight: 600;
}}
QPushButton#Nav:hover {{ background: {C['surface2']}; color: {C['text']}; }}
QPushButton#Nav:checked {{ background: {C['accent_soft']}; color: {C['accent_hover']}; }}
QPushButton#Nav:disabled {{ color: {C['disabled']}; }}
QFrame#DatasetChip {{ background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 10px; }}

QPushButton#Seg {{
    background: {C['surface2']}; color: {C['muted']}; border: 1px solid {C['border']};
    padding: 8px 10px; font-weight: 600;
}}
QPushButton#Seg:hover {{ color: {C['text']}; }}
QPushButton#Seg:checked {{ background: {C['accent_soft']}; color: {C['accent_hover']}; border-color: {C['accent_border']}; }}
QPushButton#SegLeft {{ border-top-left-radius: 9px; border-bottom-left-radius: 9px; border-right: none; }}
QPushButton#SegRight {{ border-top-right-radius: 9px; border-bottom-right-radius: 9px; }}

QLabel#PageTitle {{ font-size: 24px; font-weight: 700; }}
QLabel#PageSub {{ color: {C['muted']}; font-size: 13px; }}
QLabel#Muted {{ color: {C['muted']}; }}
QLabel#SectionTitle {{ font-size: 15px; font-weight: 700; }}

QFrame#Card {{ background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 14px; }}
QLabel#KpiValue {{ font-size: 26px; font-weight: 700; }}
QLabel#KpiCaption {{ color: {C['muted']}; font-size: 12px; }}

QPushButton#Primary {{
    background: {C['accent']}; color: white; border: none; border-radius: 10px;
    padding: 10px 18px; font-weight: 700;
}}
QPushButton#Primary:hover {{ background: {C['accent_hover']}; }}
QPushButton#Primary:disabled {{ background: {C['surface2']}; color: {C['muted']}; }}
QPushButton#Ghost {{
    background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 10px;
    padding: 9px 16px; font-weight: 600;
}}
QPushButton#Ghost:hover {{ border-color: {C['accent']}; }}

QComboBox {{
    background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 9px;
    padding: 7px 12px; min-width: 150px;
}}
QComboBox:hover {{ border-color: {C['accent']}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    background: {C['surface']}; border: 1px solid {C['border']}; selection-background-color: {C['accent_soft']};
    selection-color: {C['text']}; outline: none; padding: 4px;
}}
QLabel#FieldLabel {{ color: {C['muted']}; font-size: 11px; font-weight: 700; }}

QCheckBox {{ spacing: 8px; color: {C['muted']}; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid {C['border']}; background: {C['surface']}; }}
QCheckBox::indicator:checked {{ background: {C['accent']}; border-color: {C['accent']}; }}

QFrame#DropZone {{ background: {C['surface']}; border: 2px dashed {C['border']}; border-radius: 18px; }}
QLabel#DropTitle {{ font-size: 18px; font-weight: 700; }}

QFrame#Banner {{ background: {C['banner_bg']}; border: 1px solid {C['banner_border']}; border-radius: 12px; }}
QFrame#BannerInfo {{ background: {C['accent_soft']}; border: 1px solid {C['accent_border']}; border-radius: 12px; }}

QTableView {{
    background: {C['surface']}; alternate-background-color: {C['alt']};
    border: 1px solid {C['border']}; border-radius: 12px; gridline-color: transparent;
    selection-background-color: {C['accent_soft']}; selection-color: {C['text']};
}}
QTableView::item {{ padding: 4px 8px; border: none; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{
    background: {C['surface2']}; color: {C['muted']}; padding: 9px 10px; border: none;
    border-bottom: 1px solid {C['border']}; font-weight: 700; font-size: 12px;
}}
QTableCornerButton::section {{ background: {C['surface2']}; border: none; }}

QTabWidget::pane {{ border: none; top: 8px; }}
QTabBar::tab {{
    background: transparent; color: {C['muted']}; padding: 9px 16px; margin-right: 6px;
    border-radius: 9px; font-weight: 600;
}}
QTabBar::tab:selected {{ background: {C['accent_soft']}; color: {C['accent_hover']}; }}
QTabBar::tab:hover:!selected {{ background: {C['surface2']}; color: {C['text']}; }}

QListWidget {{
    background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 10px; padding: 4px; outline: none;
}}
QListWidget::item {{ padding: 5px 6px; border-radius: 6px; }}
QListWidget::item:hover {{ background: {C['surface2']}; }}
QListView::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {C['border']}; background: {C['surface']}; }}
QListView::indicator:checked {{ background: {C['accent']}; border-color: {C['accent']}; }}

QSpinBox, QDoubleSpinBox, QLineEdit {{
    background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 9px; padding: 7px 10px;
    selection-background-color: {C['accent']};
}}
QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {C['accent']}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}

QProgressBar {{ background: {C['surface2']}; border: none; border-radius: 5px; height: 10px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {C['accent']}; border-radius: 5px; }}

QPlainTextEdit {{
    background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 12px; padding: 10px;
    font-family: "Consolas", "DejaVu Sans Mono", monospace; font-size: 12px;
}}
QLabel#BigResult {{ font-size: 34px; font-weight: 800; color: {C['accent_hover']}; }}
QLabel#Error {{ color: {C['bad']}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {C['border']}; border-radius: 5px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {C['scroll_hover']}; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {C['border']}; border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""
