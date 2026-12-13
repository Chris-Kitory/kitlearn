"""Fenêtre principale : barre latérale (navigation + thème) et pages."""
from PySide6.QtCore import Qt, QSettings
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame,
                               QLabel, QPushButton, QButtonGroup, QStackedWidget)

from . import theme
from .state import AppState
from .pages.data_page import DataPage
from .pages.explore_page import ExplorePage
from .pages.viz_page import VizPage
from .pages.prep_page import PrepPage
from .pages.models_page import ModelsPage
from .pages.predict_page import PredictPage

# (libellé, clé, disponible)
NAV = [
    ("Données", "data", True),
    ("Exploration", "explore", True),
    ("Visualisation", "viz", True),
    ("Prétraitement", "prep", True),
    ("Modèles", "models", True),
    ("Prédiction", "predict", True),
]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KitLearn")
        self.resize(1280, 800)
        self.setMinimumSize(1000, 640)
        self.setAcceptDrops(True)
        self.state = AppState()

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(240)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(16, 24, 16, 18)
        sl.setSpacing(4)
        brand = QLabel("KitLearn")
        brand.setObjectName("Brand")
        sub = QLabel("Analyse et prédiction")
        sub.setObjectName("BrandSub")
        sl.addWidget(brand)
        sl.addWidget(sub)
        sl.addSpacing(22)
        sec = QLabel("ESPACE DE TRAVAIL")
        sec.setObjectName("NavSection")
        sl.addWidget(sec)
        sl.addSpacing(6)

        self.stack = QStackedWidget()
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.pages = {}
        builders = {"data": DataPage, "explore": ExplorePage, "viz": VizPage, "prep": PrepPage,
                    "models": ModelsPage, "predict": PredictPage}
        for i, (label, key, ok) in enumerate(NAV):
            btn = QPushButton(label if ok else f"{label}   ·  bientôt")
            btn.setObjectName("Nav")
            btn.setCheckable(True)
            btn.setEnabled(ok)
            btn.setCursor(Qt.PointingHandCursor if ok else Qt.ArrowCursor)
            sl.addWidget(btn)
            self.group.addButton(btn, i)
            if ok:
                page = builders[key](self.state)
                self.pages[key] = page
                self.stack.addWidget(page)
                btn.clicked.connect(lambda _=False, k=key: self.stack.setCurrentWidget(self.pages[k]))
        self.group.button(0).setChecked(True)
        sl.addStretch(1)

        # Sélecteur de thème
        tl = QLabel("APPARENCE")
        tl.setObjectName("NavSection")
        sl.addWidget(tl)
        sl.addSpacing(4)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        self.btn_dark = QPushButton("Sombre")
        self.btn_light = QPushButton("Clair")
        for b, extra in ((self.btn_dark, "SegLeft"), (self.btn_light, "SegRight")):
            b.setObjectName("Seg")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setProperty("class", extra)
            seg.addWidget(b)
        self.btn_dark.setStyleSheet("")
        self.theme_group = QButtonGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_group.addButton(self.btn_dark)
        self.theme_group.addButton(self.btn_light)
        self.btn_dark.clicked.connect(lambda: self.set_theme("dark"))
        self.btn_light.clicked.connect(lambda: self.set_theme("light"))
        sl.addLayout(seg)
        sl.addSpacing(14)

        chip = QFrame()
        chip.setObjectName("DatasetChip")
        cl = QVBoxLayout(chip)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.setSpacing(1)
        cap = QLabel("Dataset actif")
        cap.setObjectName("Muted")
        self.chip_name = QLabel("Aucun")
        self.chip_name.setStyleSheet("font-weight: 700;")
        self.chip_info = QLabel("")
        self.chip_info.setObjectName("Muted")
        cl.addWidget(cap)
        cl.addWidget(self.chip_name)
        cl.addWidget(self.chip_info)
        sl.addWidget(chip)

        lay.addWidget(side)
        lay.addWidget(self.stack, 1)
        self.state.changed.connect(self._update_chip)
        (self.btn_light if theme.MODE == "light" else self.btn_dark).setChecked(True)
        self._round_segments()

    def _round_segments(self):
        # coins arrondis aux extrémités du sélecteur (propriétés locales aux deux boutons)
        r = "border-top-left-radius:9px;border-bottom-left-radius:9px;border-right:none;"
        self.btn_dark.setStyleSheet(f"QPushButton{{{r}}}")
        self.btn_light.setStyleSheet("QPushButton{border-top-right-radius:9px;border-bottom-right-radius:9px;}")

    def set_theme(self, mode):
        theme.set_mode(mode)
        (self.btn_light if mode == "light" else self.btn_dark).setChecked(True)
        QSettings().setValue("theme", mode)
        QApplication.instance().setStyleSheet(theme.stylesheet())
        self._round_segments()
        self.state.theme_changed.emit()

    def _update_chip(self):
        df = self.state.df
        self.chip_name.setText(self.state.name or "Aucun")
        self.chip_info.setText(f"{len(df)} lignes · {df.shape[1]} colonnes" if df is not None else "")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self.pages["data"].open_path(urls[0].toLocalFile())
            self.stack.setCurrentWidget(self.pages["data"])
            self.group.button(0).setChecked(True)
