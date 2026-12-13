"""Page « Modèles » : choix de la cible, des variables, de l'algorithme, entraînement et évaluation."""
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPushButton, QComboBox, QFrame, QScrollArea, QTabWidget, QTableView,
                               QSpinBox, QDoubleSpinBox, QCheckBox, QMessageBox, QPlainTextEdit,
                               QHeaderView)
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, auc as sk_auc
from sklearn.tree import plot_tree

from .. import ml
from ..mpl_utils import MplCanvas, style_ax, title, legend, message
from ..theme import C
from ..widgets import DataFrameModel, KpiCard, PageHeader, setup_table

AUTO = "Automatique"
TASKS = {"Classification": "classification", "Régression": "regression"}
TASK_FR = {"classification": "classification", "regression": "régression"}


def _section(text):
    lab = QLabel(text)
    lab.setObjectName("SectionTitle")
    return lab


def _label(text):
    lab = QLabel(text.upper())
    lab.setObjectName("FieldLabel")
    return lab


class TrainThread(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs

    def run(self):
        try:
            self.done.emit(ml.train(**self.kwargs))
        except Exception as e:  # remonté à l'interface
            self.failed.emit(str(e))


# ------------------------------------------------------------------ graphiques d'évaluation
def plot_confusion(fig, res):
    cm, classes = res["cm"], [str(c) for c in res["classes"]]
    n = len(classes)
    ax = fig.add_subplot(111)
    cmap = LinearSegmentedColormap.from_list("kit", [C["surface"], C["accent"]])
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(classes); ax.set_yticklabels(classes)
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    ax.tick_params(colors=C["muted"], labelsize=10)
    ax.xaxis.label.set_color(C["muted"]); ax.yaxis.label.set_color(C["muted"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n{100 * pct[i, j]:.0f} %", ha="center", va="center", fontsize=11,
                    fontweight="bold", color="white" if pct[i, j] > 0.5 else C["text"])
    title(ax, "Matrice de confusion (jeu de test, % par classe réelle)")


def plot_roc(fig, res):
    ax = fig.add_subplot(111)
    style_ax(ax)
    if res["proba"] is None or len(res["classes"]) != 2:
        return message(fig, "La courbe ROC est disponible pour les problèmes à 2 classes.")
    y = (res["y_test"] == res["classes"][1]).astype(int)
    fpr, tpr, _ = roc_curve(y, res["proba"][:, 1])
    ax.plot(fpr, tpr, color=C["series"][0], linewidth=2.2, label=f"AUC = {sk_auc(fpr, tpr):.3f}")
    ax.fill_between(fpr, tpr, alpha=0.12, color=C["series"][0])
    ax.plot([0, 1], [0, 1], "--", color=C["muted"], linewidth=1, label="Hasard")
    ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs (rappel)")
    legend(ax, loc="lower right")
    title(ax, f"Courbe ROC (classe positive : {res['classes'][1]})")


def plot_importance(fig, res):
    ax = fig.add_subplot(111)
    style_ax(ax)
    imp = res["importance"]
    ax.barh(imp.index, imp.values, color=C["series"][0], height=0.6)
    ax.grid(axis="y", visible=False)
    title(ax, res["imp_kind"])


def plot_tree_model(fig, res):
    model = res["pipe"].named_steps["model"]
    ax = fig.add_subplot(111)
    ax.set_facecolor(C["surface"])
    names = [str(c) for c in res["classes"]] if res["task"] == "classification" else None
    arts = plot_tree(model, feature_names=res["features"], class_names=names, max_depth=3,
                     filled=False, impurity=False, fontsize=8, ax=ax, proportion=False)
    for t in arts:
        t.set_color(C["text"])
        try:
            t.get_bbox_patch().set(facecolor=C["surface2"], edgecolor=C["border"])
            if t.arrow_patch is not None:
                t.arrow_patch.set_edgecolor(C["muted"])
        except Exception:
            pass
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.suptitle("Arbre de décision (3 premiers niveaux)", color=C["text"], fontsize=10,
                 fontweight="bold", x=0.02, ha="left")


def plot_pred_vs_real(fig, res):
    ax = fig.add_subplot(111)
    style_ax(ax)
    y, p = res["y_test"], res["y_pred"]
    ax.scatter(y, p, s=22, alpha=0.7, color=C["series"][0], edgecolor="none")
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
    ax.plot([lo, hi], [lo, hi], "--", color=C["muted"], linewidth=1)
    ax.set_xlabel("Valeur réelle"); ax.set_ylabel("Valeur prédite")
    title(ax, "Valeurs prédites vs réelles (jeu de test)")


def plot_residuals(fig, res):
    ax = fig.add_subplot(111)
    style_ax(ax)
    r = res["y_test"] - res["y_pred"]
    ax.hist(r, bins=30, color=C["series"][1], edgecolor=C["surface"], linewidth=0.5)
    ax.axvline(0, color=C["text"], linewidth=1)
    ax.set_xlabel("Résidu (réel − prédit)")
    title(ax, "Distribution des résidus")


class ModelsPage(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self._busy = False
        self._thread = None
        self._canvases = []
        self._params = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 24)
        root.setSpacing(16)
        self.header = PageHeader("Modèles", "Entraînez un modèle, évaluez-le sur des données qu'il n'a jamais vues.")
        root.addWidget(self.header)
        self.empty = QLabel("Chargez d'abord un dataset dans l'onglet « Données ».")
        self.empty.setObjectName("Muted")
        root.addWidget(self.empty)

        self.body = QWidget()
        body = QHBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(18)
        root.addWidget(self.body, 1)

        # ---------- panneau de configuration
        card = QFrame()
        card.setObjectName("Card")
        card.setFixedWidth(360)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(4, 4, 4, 12)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.setContentsMargins(14, 12, 14, 8)
        il.setSpacing(6)
        sa.setWidget(inner)
        cl.addWidget(sa, 1)
        body.addWidget(card)

        il.addWidget(_label("Cible à prédire"))
        self.c_target = QComboBox()
        self.c_target.currentTextChanged.connect(self._on_target)
        il.addWidget(self.c_target)
        il.addWidget(_label("Type de problème"))
        self.c_task = QComboBox()
        self.c_task.addItems([AUTO] + list(TASKS))
        self.c_task.currentIndexChanged.connect(self._on_task)
        il.addWidget(self.c_task)
        self.task_info = QLabel("")
        self.task_info.setObjectName("Muted")
        self.task_info.setWordWrap(True)
        il.addWidget(self.task_info)

        il.addSpacing(4)
        il.addWidget(_label("Variables explicatives"))
        self.l_feat = QListWidget()
        self.l_feat.setFixedHeight(170)
        il.addWidget(self.l_feat)
        row = QHBoxLayout()
        for text, on in (("Toutes", True), ("Aucune", False)):
            b = QPushButton(text)
            b.setObjectName("Ghost")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, o=on: self._check_feats(o))
            row.addWidget(b)
        il.addLayout(row)

        il.addSpacing(4)
        il.addWidget(_label("Algorithme"))
        self.c_algo = QComboBox()
        self.c_algo.currentIndexChanged.connect(self._on_algo)
        il.addWidget(self.c_algo)
        self.param_box = QVBoxLayout()
        self.param_box.setSpacing(6)
        il.addLayout(self.param_box)
        self.algo_note = QLabel("")
        self.algo_note.setObjectName("Muted")
        self.algo_note.setWordWrap(True)
        il.addWidget(self.algo_note)

        il.addSpacing(4)
        il.addWidget(_label("Part du jeu de test (%)"))
        self.s_test = QSpinBox()
        self.s_test.setRange(10, 50)
        self.s_test.setSingleStep(5)
        self.s_test.setValue(20)
        il.addWidget(self.s_test)
        il.addWidget(_label("Plis de validation croisée"))
        self.s_cv = QSpinBox()
        self.s_cv.setRange(2, 10)
        self.s_cv.setValue(5)
        il.addWidget(self.s_cv)
        il.addWidget(_label("Graine aléatoire"))
        self.s_seed = QSpinBox()
        self.s_seed.setRange(0, 9999)
        self.s_seed.setValue(42)
        il.addWidget(self.s_seed)
        self.prep_note = QLabel("")
        self.prep_note.setObjectName("Muted")
        self.prep_note.setWordWrap(True)
        il.addSpacing(4)
        il.addWidget(self.prep_note)
        il.addStretch(1)

        self.btn_train = QPushButton("Entraîner le modèle")
        self.btn_train.setObjectName("Primary")
        self.btn_train.setCursor(Qt.PointingHandCursor)
        self.btn_train.clicked.connect(self._train)
        bl = QVBoxLayout()
        bl.setContentsMargins(14, 4, 14, 0)
        bl.addWidget(self.btn_train)
        cl.addLayout(bl)

        # ---------- résultats
        right = QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right, 1)
        self.kpi_row = QHBoxLayout()
        self.kpi_row.setSpacing(12)
        right.addLayout(self.kpi_row)
        self.info = QLabel("")
        self.info.setObjectName("Muted")
        self.info.setWordWrap(True)
        right.addWidget(self.info)
        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        self.placeholder = QLabel("Configurez le modèle à gauche, puis cliquez sur « Entraîner le modèle ».")
        self.placeholder.setObjectName("Muted")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.tabs.addTab(self.placeholder, "Résultats")
        right.addWidget(_section("Historique des essais (même type de problème)"))
        self.t_hist = QTableView()
        setup_table(self.t_hist, stretch_last=False)
        self.t_hist.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t_hist.setFixedHeight(150)
        right.addWidget(self.t_hist)

        state.changed.connect(self._reset)
        state.columns_changed.connect(self._populate)
        state.target_changed.connect(self._sync_target)
        state.prep_changed.connect(self._update_notes)
        state.model_changed.connect(self._show_model)
        state.theme_changed.connect(self._on_theme)
        self._reset()

    # ---------- configuration
    def _reset(self):
        has = self.state.df is not None
        self.body.setVisible(has)
        self.empty.setVisible(not has)
        if has:
            self._populate()
            self._clear_results()

    def _populate(self):
        df = self.state.df
        if df is None:
            return
        self._busy = True
        cols = list(df.columns)
        self.c_target.blockSignals(True)
        self.c_target.clear()
        self.c_target.addItems(cols)
        t = self.state.target if self.state.target in cols else cols[-1]
        self.c_target.setCurrentText(t)
        self.c_target.blockSignals(False)
        self._busy = False
        self._fill_features()
        self._on_task()
        self.header.sub.setText(f"{self.state.name}  ·  {len(df)} lignes")

    def _sync_target(self):
        if self.state.df is None or self.state.target not in list(self.state.df.columns):
            return
        self.c_target.blockSignals(True)
        self.c_target.setCurrentText(self.state.target)
        self.c_target.blockSignals(False)
        self._fill_features()
        self._on_task()

    def _on_target(self, t):
        if self._busy or not t:
            return
        self.state.set_target(t)  # déclenche _sync_target

    def _fill_features(self):
        df, tgt = self.state.df, self.c_target.currentText()
        old = {self.l_feat.item(i).text(): self.l_feat.item(i).checkState() for i in range(self.l_feat.count())}
        self.l_feat.clear()
        for c in ml.numeric_columns(df, exclude=[tgt]):
            it = QListWidgetItem(c)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(old.get(c, Qt.Checked))
            self.l_feat.addItem(it)

    def _check_feats(self, on):
        for i in range(self.l_feat.count()):
            self.l_feat.item(i).setCheckState(Qt.Checked if on else Qt.Unchecked)

    def _features(self):
        return [self.l_feat.item(i).text() for i in range(self.l_feat.count())
                if self.l_feat.item(i).checkState() == Qt.Checked]

    def _task(self):
        sel = self.c_task.currentText()
        if sel == AUTO:
            return ml.detect_task(self.state.df[self.c_target.currentText()])
        return TASKS[sel]

    def _on_task(self, *_):
        if self.state.df is None or not self.c_target.currentText():
            return
        task = self._task()
        s = self.state.df[self.c_target.currentText()]
        extra = f" ({s.nunique()} classes)" if task == "classification" else ""
        self.task_info.setText(f"→ {TASK_FR[task].capitalize()}{extra}")
        cur = self.c_algo.currentText()
        self.c_algo.blockSignals(True)
        self.c_algo.clear()
        self.c_algo.addItems(list(ml.ALGOS[task]))
        if cur in ml.ALGOS[task]:
            self.c_algo.setCurrentText(cur)
        self.c_algo.blockSignals(False)
        self._on_algo()

    def _on_algo(self, *_):
        if self.state.df is None or not self.c_algo.currentText():
            return
        task, algo = self._task(), self.c_algo.currentText()
        while self.param_box.count():
            w = self.param_box.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self._params = {}
        for key, label, kind, default, lo, hi, dec in ml.ALGOS[task][algo]["params"]:
            if kind is bool:
                w = QCheckBox(label)
                w.setChecked(bool(default))
                self.param_box.addWidget(w)
            else:
                self.param_box.addWidget(_label(label))
                w = QSpinBox() if kind is int else QDoubleSpinBox()
                w.setRange(lo, hi)
                if kind is float:
                    w.setDecimals(dec)
                w.setValue(default)
                self.param_box.addWidget(w)
            self._params[key] = w
        tree = ml.ALGOS[task][algo]["tree"]
        self.algo_note.setText("La mise à l'échelle est ignorée pour ce modèle : les arbres comparent des "
                               "seuils, l'échelle ne change rien." if tree else "")
        self._update_notes()

    def _update_notes(self):
        self.prep_note.setText("Prétraitement appliqué : " + self.state.prep.summary()
                               + ". Tout est appris sur le jeu d'entraînement uniquement (pas de fuite).")

    def _param_values(self):
        out = {}
        for k, w in self._params.items():
            out[k] = w.isChecked() if isinstance(w, QCheckBox) else w.value()
        return out

    # ---------- entraînement
    def _train(self):
        feats = self._features()
        if not feats:
            return QMessageBox.warning(self, "Variables", "Sélectionnez au moins une variable explicative.")
        kwargs = dict(df=self.state.df, target=self.c_target.currentText(), features=feats,
                      task=self._task(), algo=self.c_algo.currentText(), params=self._param_values(),
                      cfg=self.state.prep.copy(), test_size=self.s_test.value() / 100,
                      cv=self.s_cv.value(), seed=self.s_seed.value())
        self.btn_train.setEnabled(False)
        self.btn_train.setText("Entraînement en cours…")
        self._thread = TrainThread(kwargs)
        self._thread.done.connect(self._on_done)
        self._thread.failed.connect(self._on_failed)
        self._thread.start()

    def _restore_button(self):
        self.btn_train.setEnabled(True)
        self.btn_train.setText("Entraîner le modèle")

    def _on_failed(self, msg):
        self._restore_button()
        QMessageBox.critical(self, "Entraînement impossible", msg)

    def _on_done(self, res):
        self._restore_button()
        n = len(self.state.history) + 1
        self.state.history.append((res["task"], ml.history_row(n, res)))
        self.state.set_model(res)  # -> _show_model

    # ---------- affichage des résultats
    def _clear_results(self):
        while self.kpi_row.count():
            w = self.kpi_row.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self.tabs.clear()
        self._canvases = []
        self.tabs.addTab(self.placeholder, "Résultats")
        self.info.setText("")
        self._refresh_history(None)

    def _show_model(self):
        res = self.state.model
        if res is None:
            return
        while self.kpi_row.count():
            w = self.kpi_row.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        for cap, val in res["kpis"]:
            k = KpiCard(cap, val, compact=True)
            if len(val) > 8:
                k.value.setStyleSheet("font-size: 15px; font-weight: 700;")
            self.kpi_row.addWidget(k)
        ovf = res["train_score"] - res["test_score"]
        warn = ""
        if ovf > 0.1:
            warn = (f" · <span style='color:{C['warn']}'>écart train/test de {ovf:.2f} : "
                    f"risque de surapprentissage</span>")
        drop = f" ({res['n_dropped']} supprimées)" if res["n_dropped"] else ""
        self.info.setTextFormat(Qt.RichText)
        self.info.setText(f"{res['algo']} · cible « {res['target']} » · {len(res['features'])} variables · "
                          f"{res['n_rows']} lignes{drop} · {res['n_train']} entraînement / {res['n_test']} test"
                          f" · score train {res['train_score']:.3f}{warn}"
                          + (" · précision, rappel, F1 : moyenne par classe" if res["task"] == "classification" else ""))

        self.tabs.clear()
        self._canvases = []
        plots = []
        if res["task"] == "classification":
            plots.append(("Matrice de confusion", plot_confusion))
            if len(res["classes"]) == 2:
                plots.append(("Courbe ROC", plot_roc))
        else:
            plots += [("Prédit vs réel", plot_pred_vs_real), ("Résidus", plot_residuals)]
        plots.append(("Importance des variables", plot_importance))
        if "Arbre" in res["algo"] and "décision" in res["algo"]:
            plots.append(("Arbre", plot_tree_model))
        for name, fn in plots:
            c = MplCanvas()
            if fn is plot_tree_model:
                c.setMinimumHeight(340)
            c.set_draw(lambda fig, f=fn, r=res: f(fig, r))
            self._canvases.append(c)
            self.tabs.addTab(c, name)
        if res["task"] == "classification":
            txt = QPlainTextEdit(res["report"])
            txt.setReadOnly(True)
            self.tabs.addTab(txt, "Rapport détaillé")
        self._refresh_history(res["task"])

    def _refresh_history(self, task):
        if task is None:
            self.t_hist.setModel(None)
            return
        rows = [r for t, r in self.state.history if t == task]
        df = pd.DataFrame(rows, columns=ml.HISTORY_COLS[task])
        best = df.iloc[:, 4].idxmax()

        def hl(r, c, v):
            return QColor(C["accent_soft"]) if r == best and c in (1, 4) else None

        self.t_hist.setModel(DataFrameModel(df, highlight=hl, digits=3))
        self.t_hist.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.t_hist.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)

    def _on_theme(self):
        for c in self._canvases:
            c.redraw()
        if self.state.model is not None:
            self._refresh_history(self.state.model["task"])
