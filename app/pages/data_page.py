"""Page « Données » : import du CSV, indicateurs clés, aperçu du tableau."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFrame,
                               QCheckBox, QTableView, QFileDialog, QStackedWidget, QMessageBox,
                               QHeaderView)

from ..widgets import DataFrameModel, KpiCard, PageHeader, setup_table


class DataPage(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 24)
        root.setSpacing(18)

        top = QHBoxLayout()
        self.header = PageHeader("Données", "Importez un fichier CSV pour commencer l'analyse.")
        top.addWidget(self.header, 1)
        self.chk_header = QCheckBox("La 1re ligne contient les noms de colonnes")
        self.chk_header.setChecked(True)
        self.chk_header.setVisible(False)
        self.chk_header.toggled.connect(self._reload_with_header)
        top.addWidget(self.chk_header)
        self.btn_open = QPushButton("Ouvrir un CSV…")
        self.btn_open.setObjectName("Primary")
        self.btn_open.setCursor(Qt.PointingHandCursor)
        self.btn_open.clicked.connect(self.choose_file)
        top.addWidget(self.btn_open)
        root.addLayout(top)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        # Vue vide : zone de dépôt
        drop = QFrame()
        drop.setObjectName("DropZone")
        dl = QVBoxLayout(drop)
        dl.setAlignment(Qt.AlignCenter)
        dl.setSpacing(8)
        t = QLabel("Glissez-déposez un fichier CSV ici")
        t.setObjectName("DropTitle")
        t.setAlignment(Qt.AlignCenter)
        s = QLabel("ou cliquez sur « Ouvrir un CSV… »\nSéparateur et encodage détectés automatiquement")
        s.setObjectName("Muted")
        s.setAlignment(Qt.AlignCenter)
        dl.addWidget(t)
        dl.addWidget(s)
        self.stack.addWidget(drop)

        # Vue chargée
        loaded = QWidget()
        ll = QVBoxLayout(loaded)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(16)
        kp = QHBoxLayout()
        kp.setSpacing(14)
        self.k_rows = KpiCard("Lignes")
        self.k_cols = KpiCard("Colonnes")
        self.k_missing = KpiCard("Valeurs manquantes (NaN)")
        self.k_dups = KpiCard("Lignes dupliquées")
        self.k_mem = KpiCard("Taille en mémoire")
        for k in (self.k_rows, self.k_cols, self.k_missing, self.k_dups, self.k_mem):
            kp.addWidget(k)
        ll.addLayout(kp)
        self.table = QTableView()
        setup_table(self.table, stretch_last=False)
        ll.addWidget(self.table, 1)
        self.stack.addWidget(loaded)

        state.changed.connect(self.refresh)

    # --- actions ---
    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir un dataset", "",
                                              "Fichiers CSV (*.csv *.txt *.tsv);;Tous les fichiers (*)")
        if path:
            self.open_path(path)

    def open_path(self, path, has_header=None):
        try:
            self.state.load(path, has_header)
        except Exception as e:  # fichier illisible
            QMessageBox.critical(self, "Erreur de lecture", f"Impossible de lire le fichier :\n{e}")

    def _reload_with_header(self, checked):
        if self.state.path and checked != self.state.has_header:
            self.open_path(self.state.path, checked)

    # --- affichage ---
    def refresh(self):
        df = self.state.df
        if df is None:
            self.stack.setCurrentIndex(0)
            return
        self.header.sub.setText(f"{self.state.name}  ·  aperçu du jeu de données")
        self.chk_header.setVisible(True)
        self.chk_header.blockSignals(True)
        self.chk_header.setChecked(self.state.has_header)
        self.chk_header.blockSignals(False)
        miss = int(df.isna().sum().sum())
        self.k_rows.set(f"{len(df):,}".replace(",", " "))
        self.k_cols.set(str(df.shape[1]))
        self.k_missing.set(f"{miss:,}".replace(",", " "))
        self.k_dups.set(str(int(df.duplicated().sum())))
        mb = df.memory_usage(deep=True).sum() / 1024
        self.k_mem.set(f"{mb:,.0f} Ko".replace(",", " ") if mb < 1024 else f"{mb / 1024:.1f} Mo")
        self.table.setModel(DataFrameModel(df))
        self.stack.setCurrentIndex(1)
