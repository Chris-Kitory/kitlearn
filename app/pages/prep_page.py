"""Page « Prétraitement » : zéros → NaN, imputation, log, mise à l'échelle, catégories."""
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QComboBox, QFrame, QScrollArea, QTabWidget, QTableView,
                               QLineEdit, QHeaderView)

from .. import ml
from ..mpl_utils import MplCanvas, style_ax, title, legend
from ..theme import C
from ..widgets import DataFrameModel, PageHeader, setup_table
from .explore_page import column_summary, suspect_zero_columns


def _section(text):
    lab = QLabel(text)
    lab.setObjectName("SectionTitle")
    return lab


def _hint(text):
    lab = QLabel(text)
    lab.setObjectName("Muted")
    lab.setWordWrap(True)
    return lab


class PrepPage(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self._busy = False
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 24)
        root.setSpacing(16)
        self.header = PageHeader("Prétraitement", "Nettoyez et transformez les variables avant l'entraînement.")
        root.addWidget(self.header)

        self.empty = QLabel("Chargez d'abord un dataset dans l'onglet « Données ».")
        self.empty.setObjectName("Muted")
        root.addWidget(self.empty)

        self.body = QWidget()
        body = QHBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(18)
        root.addWidget(self.body, 1)

        # ----- colonne gauche : réglages
        card = QFrame()
        card.setObjectName("Card")
        card.setFixedWidth(380)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(4, 4, 4, 4)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(14, 12, 14, 12)
        il.setSpacing(8)
        sa.setWidget(inner)
        cl.addWidget(sa)
        body.addWidget(card)

        il.addWidget(_section("1. Zéros → valeurs manquantes"))
        il.addWidget(_hint("Cochez les variables où 0 est impossible (ex. glycémie, IMC). « Suggérer » ignore les variables de comptage."))
        self.l_zero = self._list(120)
        il.addWidget(self.l_zero)
        il.addLayout(self._buttons(("Suggérer", self._suggest_zero), ("Aucune", lambda: self._check_all(self.l_zero, False))))

        il.addSpacing(6)
        il.addWidget(_section("2. Valeurs manquantes"))
        self.c_impute = QComboBox()
        for k, v in ml.IMPUTE_LABELS.items():
            self.c_impute.addItem(v, k)
        self.c_impute.currentIndexChanged.connect(self._collect)
        il.addWidget(self.c_impute)
        il.addWidget(_hint("« Supprimer » retire les lignes incomplètes ; sinon la valeur est apprise "
                           "sur le jeu d'entraînement uniquement."))

        il.addSpacing(6)
        il.addWidget(_section("3. Transformation log(1 + x)"))
        il.addWidget(_hint("Réduit l'asymétrie des variables à longue queue à droite."))
        self.l_log = self._list(120)
        il.addWidget(self.l_log)
        il.addLayout(self._buttons(("Suggérer (asym. > 1)", self._suggest_log), ("Aucune", lambda: self._check_all(self.l_log, False))))

        il.addSpacing(6)
        il.addWidget(_section("4. Mise à l'échelle"))
        self.c_scale = QComboBox()
        for k, v in ml.SCALE_LABELS.items():
            self.c_scale.addItem(v, k)
        self.c_scale.currentIndexChanged.connect(self._collect)
        il.addWidget(self.c_scale)
        il.addWidget(_hint("Ignorée automatiquement pour les arbres et forêts (inutile)."))

        il.addSpacing(6)
        il.addWidget(_section("5. Créer une colonne par catégories"))
        il.addWidget(_hint("Transforme une mesure continue en classes (ex. IMC → catégories OMS). "
                           "Utile pour une cible multiclasse."))
        self.c_src = QComboBox()
        self.e_name = QLineEdit()
        self.e_name.setPlaceholderText("Nom de la nouvelle colonne")
        self.e_cuts = QLineEdit()
        self.e_cuts.setPlaceholderText("Seuils : 18.5, 25, 30")
        self.e_labels = QLineEdit()
        self.e_labels.setPlaceholderText("Étiquettes : Insuffisant, Normal, Surpoids, Obésité")
        for w in (self.c_src, self.e_name, self.e_cuts, self.e_labels):
            il.addWidget(w)
        self.c_src.currentTextChanged.connect(lambda t: self.e_name.setText(f"{t}_cat" if t else ""))
        b = QPushButton("Ajouter la colonne")
        b.setObjectName("Ghost")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(self._add_category)
        il.addWidget(b)
        self.cat_msg = QLabel("")
        self.cat_msg.setWordWrap(True)
        il.addWidget(self.cat_msg)
        il.addStretch(1)

        # ----- colonne droite : aperçu
        right = QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right, 1)
        self.banner = QFrame()
        self.banner.setObjectName("BannerInfo")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(16, 12, 16, 12)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        bl.addWidget(self.banner_text)
        right.addWidget(self.banner)

        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        self.t_cmp = QTableView()
        setup_table(self.t_cmp, stretch_last=False)
        self.t_cmp.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.t_cmp, "Avant / après")

        dist = QWidget()
        dl = QVBoxLayout(dist)
        dl.setContentsMargins(0, 8, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Variable :"))
        self.c_var = QComboBox()
        self.c_var.currentIndexChanged.connect(lambda *_: self._plot())
        row.addWidget(self.c_var)
        row.addStretch(1)
        dl.addLayout(row)
        self.canvas = MplCanvas()
        dl.addWidget(self.canvas, 1)
        self.tabs.addTab(dist, "Distribution")

        state.changed.connect(self._reset)
        state.columns_changed.connect(self._rebuild)
        state.target_changed.connect(self._rebuild)
        state.theme_changed.connect(self._on_theme)
        self._reset()

    # ---------- petits utilitaires
    def _list(self, h):
        lw = QListWidget()
        lw.setFixedHeight(h)
        lw.itemChanged.connect(self._collect)
        return lw

    def _buttons(self, *specs):
        row = QHBoxLayout()
        for text, fn in specs:
            b = QPushButton(text)
            b.setObjectName("Ghost")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(fn)
            row.addWidget(b)
        return row

    def _features(self):
        return ml.numeric_columns(self.state.df, exclude=[self.state.target])

    def _fill(self, lw, cols, checked):
        lw.blockSignals(True)
        lw.clear()
        for c in cols:
            it = QListWidgetItem(c)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if c in checked else Qt.Unchecked)
            lw.addItem(it)
        lw.blockSignals(False)

    def _checked(self, lw):
        return [lw.item(i).text() for i in range(lw.count()) if lw.item(i).checkState() == Qt.Checked]

    def _check_all(self, lw, on):
        lw.blockSignals(True)
        for i in range(lw.count()):
            lw.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)
        lw.blockSignals(False)
        self._collect()

    def _set_checked(self, lw, names):
        lw.blockSignals(True)
        for i in range(lw.count()):
            lw.item(i).setCheckState(Qt.Checked if lw.item(i).text() in names else Qt.Unchecked)
        lw.blockSignals(False)
        self._collect()

    # ---------- suggestions
    def _suggest_zero(self):
        df = self.state.df
        feats = self._features()
        summ = column_summary(df[feats])
        cand = suspect_zero_columns(summ)
        # variables de comptage (entiers, petites valeurs) : le 0 est une vraie valeur
        count_like = [c for c in cand if pd.api.types.is_integer_dtype(df[c]) and df[c].max() <= 25]
        self._set_checked(self.l_zero, [c for c in cand if c not in count_like])

    def _suggest_log(self):
        df, cfg = self.state.df, self.state.prep
        names = []
        for c in self._features():
            s = pd.to_numeric(df[c], errors="coerce")
            if c in cfg.zero_cols:
                s = s.replace(0, np.nan)
            if s.nunique() > 2 and s.min() >= 0 and abs(s.skew()) > 1:
                names.append(c)
        self._set_checked(self.l_log, names)

    # ---------- données ↔ interface
    def _reset(self):
        has = self.state.df is not None
        self.body.setVisible(has)
        self.empty.setVisible(not has)
        if not has:
            return
        self._busy = True
        self.c_impute.setCurrentIndex(0)
        self.c_scale.setCurrentIndex(0)
        self._busy = False
        self._rebuild(keep=False)

    def _rebuild(self, keep=True):
        if self.state.df is None:
            return
        self._busy = True
        cfg = self.state.prep if keep is not False else ml.PrepConfig()
        feats = self._features()
        self._fill(self.l_zero, feats, cfg.zero_cols)
        self._fill(self.l_log, feats, cfg.log_cols)
        src = ml.numeric_columns(self.state.df)
        self.c_src.blockSignals(True)
        self.c_src.clear()
        self.c_src.addItems(src)
        self.c_src.blockSignals(False)
        if src and not self.e_name.text():
            self.e_name.setText(f"{src[0]}_cat")
        self.c_var.blockSignals(True)
        cur = self.c_var.currentText()
        self.c_var.clear()
        self.c_var.addItems(feats)
        if cur in feats:
            self.c_var.setCurrentText(cur)
        self.c_var.blockSignals(False)
        self.header.sub.setText(f"{self.state.name}  ·  {len(feats)} variables numériques")
        self._busy = False
        self._collect()

    def _collect(self, *_):
        if self._busy or self.state.df is None:
            return
        cfg = ml.PrepConfig(self._checked(self.l_zero), self.c_impute.currentData(),
                            self._checked(self.l_log), self.c_scale.currentData())
        self.state.set_prep(cfg)
        self._refresh()

    # ---------- aperçu
    def _refresh(self):
        df, cfg, feats = self.state.df, self.state.prep, self._features()
        if not feats:
            return
        try:
            table, after, dropped = ml.preview_prep(df, feats, cfg)
        except Exception as e:
            self.banner_text.setText(f"Aperçu impossible : {e}")
            return
        self._after = after
        n_nan = int(table["Zéros→NaN"].sum())
        txt = (f"<b>{n_nan}</b> valeur(s) transformée(s) en NaN · imputation : "
               f"<b>{ml.IMPUTE_LABELS[cfg.impute].lower()}</b> · "
               f"<b>{len(cfg.log_cols)}</b> variable(s) en log · échelle : <b>{ml.SCALE_LABELS[cfg.scale].split(' (')[0].lower()}</b>")
        if dropped:
            txt += f" · <b style='color:{C['warn']}'>{dropped} ligne(s) supprimée(s) sur {len(df)}</b>"
        self.banner_text.setText(txt)
        self.banner_text.setTextFormat(Qt.RichText)

        warn = QColor(C["warn_bg"])
        col = list(table.columns)

        def hl(r, c, v):
            if c == col.index("Asym. après") and abs(v) > 1:
                return warn
            if c == col.index("Zéros→NaN") and v > 0:
                return QColor(C["bad_bg"])
            return None

        self.t_cmp.setModel(DataFrameModel(table, highlight=hl, digits=3))
        self.t_cmp.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self._plot()

    def _plot(self):
        var = self.c_var.currentText()
        if self.state.df is None or not var or not hasattr(self, "_after") or var not in self._after:
            return
        df, cfg = self.state.df, self.state.prep
        before = pd.to_numeric(df[var], errors="coerce").dropna()
        after = self._after[var].dropna()

        def draw(fig):
            a1, a2 = fig.subplots(1, 2)
            style_ax(a1)
            a1.hist(before, bins=30, color=C["series"][0], edgecolor=C["surface"], linewidth=0.5)
            title(a1, f"{var} : avant")
            style_ax(a2)
            a2.hist(after, bins=30, color=C["series"][1], edgecolor=C["surface"], linewidth=0.5)
            title(a2, f"{var} : après prétraitement")

        self.canvas.set_draw(draw)

    def _on_theme(self):
        if self.state.df is not None:
            self._refresh()

    # ---------- discrétisation
    def _add_category(self):
        df, cfg = self.state.df, self.state.prep
        src, name = self.c_src.currentText(), self.e_name.text().strip()
        try:
            cuts = sorted(float(x) for x in self.e_cuts.text().replace(";", ",").split(",") if x.strip())
            labels = [x.strip() for x in self.e_labels.text().split(",") if x.strip()]
            if not src or not name:
                raise ValueError("Choisissez une variable et un nom de colonne.")
            if name in df.columns:
                raise ValueError(f"La colonne « {name} » existe déjà.")
            if not cuts:
                raise ValueError("Indiquez au moins un seuil.")
            if len(labels) != len(cuts) + 1:
                raise ValueError(f"{len(cuts)} seuil(s) donnent {len(cuts) + 1} catégories : "
                                 f"il faut {len(cuts) + 1} étiquettes (vous en avez {len(labels)}).")
            s = pd.to_numeric(df[src], errors="coerce")
            if src in cfg.zero_cols:
                s = s.replace(0, np.nan)
            cat = pd.cut(s, [-np.inf] + cuts + [np.inf], labels=labels, right=False).astype(object)
            self.state.add_column(name, cat)
            self.cat_msg.setText(f"<span style='color:{C['ok']}'>Colonne « {name} » ajoutée "
                                 f"({cat.notna().sum()} valeurs). Vous pouvez la choisir comme cible.</span>")
            self.e_name.clear()
        except Exception as e:
            self.cat_msg.setText(f"<span style='color:{C['bad']}'>{e}</span>")
