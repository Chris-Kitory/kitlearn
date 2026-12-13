"""Page « Visualisation » : graphiques matplotlib intégrés (histogrammes, boîtes, corrélations...)."""
import math

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton,
                               QFrame, QScrollArea, QFileDialog)

from ..theme import C
from ..widgets import PageHeader

KINDS = [
    "Histogrammes",
    "Boîtes à moustaches",
    "Corrélations",
    "Répartition des classes",
    "Variable selon la classe",
    "Nuage de points",
]
ALL = "Toutes les variables"
NONE = "Aucune"

# Quels contrôles afficher pour chaque type de graphique
CONTROLS = {
    "Histogrammes": {"x"},
    "Boîtes à moustaches": {"x"},
    "Corrélations": {"method"},
    "Répartition des classes": {"target"},
    "Variable selon la classe": {"x", "target"},
    "Nuage de points": {"x", "y", "target"},
}


class Field(QWidget):
    """Étiquette + liste déroulante."""

    def __init__(self, label):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lab = QLabel(label.upper())
        lab.setObjectName("FieldLabel")
        self.combo = QComboBox()
        lay.addWidget(lab)
        lay.addWidget(self.combo)


class VizPage(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self._busy = False
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 24)
        root.setSpacing(16)

        top = QHBoxLayout()
        self.header = PageHeader("Visualisation", "Observez les distributions, les relations et les classes.")
        top.addWidget(self.header, 1)
        self.btn_save = QPushButton("Enregistrer l'image…")
        self.btn_save.setObjectName("Ghost")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.clicked.connect(self.save_png)
        top.addWidget(self.btn_save)
        root.addLayout(top)

        # Contrôles
        ctr = QHBoxLayout()
        ctr.setSpacing(14)
        self.f_kind = Field("Graphique")
        self.f_kind.combo.addItems(KINDS)
        self.f_x = Field("Variable")
        self.f_y = Field("Variable Y")
        self.f_target = Field("Classe (cible)")
        self.f_method = Field("Méthode")
        self.f_method.combo.addItems(["Pearson", "Spearman"])
        for f in (self.f_kind, self.f_x, self.f_y, self.f_target, self.f_method):
            ctr.addWidget(f)
            f.combo.currentIndexChanged.connect(self._on_control)
        ctr.addStretch(1)
        root.addLayout(ctr)

        # Zone du graphique
        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(6, 6, 6, 6)
        self.fig = Figure(dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.canvas)
        cl.addWidget(self.scroll)
        root.addWidget(card, 1)

        self.empty = QLabel("Chargez d'abord un dataset dans l'onglet « Données ».")
        self.empty.setObjectName("Muted")
        root.addWidget(self.empty)

        state.changed.connect(self._on_dataset)
        state.theme_changed.connect(self.redraw)
        state.columns_changed.connect(self._on_dataset)
        state.target_changed.connect(self._sync_target)
        self._on_dataset()

    # ---------- données ----------
    def _numeric(self):
        df = self.state.df
        return [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]

    def _on_dataset(self):
        has = self.state.df is not None
        self.empty.setVisible(not has)
        self.scroll.parentWidget().setVisible(has)
        self.btn_save.setEnabled(has)
        if not has:
            return
        self._busy = True
        num = self._numeric()
        cols = list(self.state.df.columns)
        self.f_x.combo.clear()
        self.f_x.combo.addItems([ALL] + num)
        self.f_y.combo.clear()
        self.f_y.combo.addItems(num)
        if len(num) > 1:
            self.f_y.combo.setCurrentIndex(1)
        self.f_target.combo.clear()
        self.f_target.combo.addItems([NONE] + cols)
        t = self.state.target
        self.f_target.combo.setCurrentText(t if t in cols else NONE)
        self.header.sub.setText(f"{self.state.name}  ·  {len(num)} variables numériques")
        self._busy = False
        self._on_control()

    def _sync_target(self):
        if self.state.df is None:
            return
        t = self.state.target
        cols = list(self.state.df.columns)
        self._busy = True
        self.f_target.combo.setCurrentText(t if t in cols else NONE)
        self._busy = False
        self.redraw()

    def _on_control(self, *_):
        if self._busy or self.state.df is None:
            return
        kind = self.f_kind.combo.currentText()
        show = CONTROLS[kind]
        self.f_x.setVisible("x" in show)
        self.f_y.setVisible("y" in show)
        self.f_target.setVisible("target" in show)
        self.f_method.setVisible("method" in show)
        # « Toutes les variables » n'a pas de sens pour un nuage de points
        t = self.f_target.combo.currentText()
        self.state.set_target(None if t == NONE else t)
        self.redraw()

    # ---------- style matplotlib ----------
    def _style(self, ax, grid=True):
        ax.set_facecolor(C["surface"])
        for sp in ax.spines.values():
            sp.set_color(C["border"])
        ax.tick_params(colors=C["muted"], labelsize=9)
        ax.xaxis.label.set_color(C["muted"])
        ax.yaxis.label.set_color(C["muted"])
        if grid:
            ax.grid(True, color=C["border"], linewidth=0.6, alpha=0.7)
            ax.set_axisbelow(True)

    def _title(self, ax, text):
        ax.set_title(text, color=C["text"], fontsize=10, fontweight="bold", loc="left")

    def _grid(self, n, ncols=3):
        ncols = max(1, min(ncols, n))
        nrows = math.ceil(n / ncols)
        self.canvas.setMinimumHeight(max(420, nrows * 250))
        self.fig.clear()
        self.fig.set_facecolor(C["surface"])
        self.fig.set_layout_engine("constrained")
        axes = self.fig.subplots(nrows, ncols, squeeze=False).ravel()
        for ax in axes[n:]:
            ax.set_visible(False)
        return axes[:n]

    def _message(self, text):
        self.canvas.setMinimumHeight(300)
        self.fig.clear()
        self.fig.set_facecolor(C["surface"])
        self.fig.text(0.5, 0.5, text, ha="center", va="center", color=C["muted"], fontsize=12)
        self.canvas.draw_idle()

    def _classes(self, target):
        """Valeurs distinctes de la cible (triées), ou None si trop nombreuses."""
        vals = sorted(self.state.df[target].dropna().unique().tolist())
        return vals if 1 < len(vals) <= 10 else None

    # ---------- dessin ----------
    def redraw(self):
        df = self.state.df
        if df is None:
            return
        kind = self.f_kind.combo.currentText()
        try:
            getattr(self, "_draw_" + {
                "Histogrammes": "hist", "Boîtes à moustaches": "box", "Corrélations": "corr",
                "Répartition des classes": "classes", "Variable selon la classe": "by_class",
                "Nuage de points": "scatter"}[kind])()
        except Exception as e:  # ne jamais planter l'interface sur un graphique
            self._message(f"Impossible de tracer ce graphique :\n{e}")
            return
        self.canvas.draw_idle()

    def _selected_vars(self):
        x = self.f_x.combo.currentText()
        return self._numeric() if x == ALL else [x]

    def _draw_hist(self):
        df, cols = self.state.df, self._selected_vars()
        axes = self._grid(len(cols))
        for ax, c in zip(axes, cols):
            s = df[c].dropna()
            self._style(ax)
            ax.hist(s, bins=30, color=C["series"][0], edgecolor=C["surface"], linewidth=0.5)
            sk = s.skew() if s.nunique() > 1 else float("nan")
            self._title(ax, f"{c}   (asym. {sk:.2f})")

    def _draw_box(self):
        df, cols = self.state.df, self._selected_vars()
        axes = self._grid(len(cols), ncols=4)
        for ax, c in zip(axes, cols):
            self._style(ax)
            self._boxplot(ax, [df[c].dropna()], [""], [C["series"][0]])
            self._title(ax, c)
            ax.set_xticks([])

    def _boxplot(self, ax, data, labels, colors):
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55,
                        flierprops=dict(marker="o", markersize=3, markerfacecolor=C["muted"],
                                        markeredgecolor="none", alpha=0.6),
                        medianprops=dict(color=C["text"], linewidth=1.6),
                        whiskerprops=dict(color=C["muted"]), capprops=dict(color=C["muted"]))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
            patch.set_edgecolor(col)

    def _draw_corr(self):
        df = self.state.df
        num = self._numeric()
        if len(num) < 2:
            return self._message("Il faut au moins deux variables numériques.")
        method = self.f_method.combo.currentText().lower()
        corr = df[num].corr(method=method)
        n = len(num)
        self.canvas.setMinimumHeight(max(460, 52 * n))
        self.fig.clear()
        self.fig.set_facecolor(C["surface"])
        self.fig.set_layout_engine("constrained")
        ax = self.fig.add_subplot(111)
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(num, rotation=40, ha="right")
        ax.set_yticklabels(num)
        ax.tick_params(colors=C["muted"], labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i in range(n):
            for j in range(n):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.55 else "#1B2236")
        cb = self.fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(colors=C["muted"], labelsize=8)
        cb.outline.set_edgecolor(C["border"])
        self._title(ax, f"Matrice de corrélation ({self.f_method.combo.currentText()})")

    def _draw_classes(self):
        t = self.state.target
        if not t:
            return self._message("Choisissez une classe (cible) pour voir la répartition.")
        s = self.state.df[t].dropna()
        if s.nunique() > 20:
            return self._message(f"« {t} » a trop de valeurs distinctes pour une répartition en classes.")
        vc = s.value_counts().sort_index()
        pct = 100 * vc / vc.sum()
        self.canvas.setMinimumHeight(420)
        self.fig.clear()
        self.fig.set_facecolor(C["surface"])
        self.fig.set_layout_engine("constrained")
        ax = self.fig.add_subplot(111)
        self._style(ax)
        ax.grid(False)
        cols = [C["series"][i % len(C["series"])] for i in range(len(vc))]
        bars = ax.bar([str(k) for k in vc.index], vc.values, color=cols, width=0.55)
        for b, n, p in zip(bars, vc.values, pct.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{n}  ({p:.1f} %)",
                    ha="center", va="bottom", color=C["text"], fontsize=10, fontweight="bold")
        ax.set_ylim(0, vc.max() * 1.15)
        ratio = vc.max() / vc.min()
        self._title(ax, f"Répartition de « {t} »   ·   rapport de déséquilibre {ratio:.2f} : 1")

    def _draw_by_class(self):
        df, t = self.state.df, self.state.target
        if not t:
            return self._message("Choisissez une classe (cible) pour comparer les variables.")
        classes = self._classes(t)
        if classes is None:
            return self._message(f"« {t} » doit avoir entre 2 et 10 valeurs distinctes.")
        colors = [C["series"][i % len(C["series"])] for i in range(len(classes))]
        labels = [str(c) for c in classes]
        x = self.f_x.combo.currentText()
        if x == ALL:
            cols = [c for c in self._numeric() if c != t]
            axes = self._grid(len(cols), ncols=4)
            for ax, c in zip(axes, cols):
                self._style(ax)
                self._boxplot(ax, [df.loc[df[t] == k, c].dropna() for k in classes], labels, colors)
                self._title(ax, c)
            return
        self.canvas.setMinimumHeight(420)
        self.fig.clear()
        self.fig.set_facecolor(C["surface"])
        self.fig.set_layout_engine("constrained")
        a1, a2 = self.fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.6]})
        self._style(a1)
        self._boxplot(a1, [df.loc[df[t] == k, x].dropna() for k in classes], labels, colors)
        self._title(a1, f"{x} selon {t}")
        self._style(a2)
        lo, hi = df[x].min(), df[x].max()
        bins = np.linspace(lo, hi, 31)
        for k, col in zip(classes, colors):
            a2.hist(df.loc[df[t] == k, x].dropna(), bins=bins, alpha=0.6, color=col, label=f"{t} = {k}")
        leg = a2.legend(frameon=False)
        for tx in leg.get_texts():
            tx.set_color(C["text"])
        self._title(a2, f"Distribution de {x} par classe")

    def _draw_scatter(self):
        df, t = self.state.df, self.state.target
        x, y = self.f_x.combo.currentText(), self.f_y.combo.currentText()
        if x == ALL or not y:
            return self._message("Choisissez une variable pour l'axe X et une autre pour l'axe Y.")
        self.canvas.setMinimumHeight(460)
        self.fig.clear()
        self.fig.set_facecolor(C["surface"])
        self.fig.set_layout_engine("constrained")
        ax = self.fig.add_subplot(111)
        self._style(ax)
        classes = self._classes(t) if t else None
        if classes:
            for i, k in enumerate(classes):
                d = df[df[t] == k]
                ax.scatter(d[x], d[y], s=22, alpha=0.7, color=C["series"][i % len(C["series"])],
                           edgecolor="none", label=f"{t} = {k}")
            leg = ax.legend(frameon=False)
            for tx in leg.get_texts():
                tx.set_color(C["text"])
        else:
            ax.scatter(df[x], df[y], s=22, alpha=0.7, color=C["series"][0], edgecolor="none")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        self._title(ax, f"{y} en fonction de {x}")

    # ---------- export ----------
    def save_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Enregistrer le graphique", "graphique.png",
                                              "Image PNG (*.png)")
        if path:
            self.fig.savefig(path, dpi=160, facecolor=self.fig.get_facecolor())
