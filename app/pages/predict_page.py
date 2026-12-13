"""Page « Prédiction » : saisie manuelle ou fichier, sauvegarde et chargement du modèle."""
import joblib
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton, QFrame,
                               QScrollArea, QDoubleSpinBox, QProgressBar, QTableView, QFileDialog,
                               QMessageBox)

from .. import ml
from ..loader import load_csv
from ..theme import C
from ..widgets import DataFrameModel, PageHeader, setup_table


class PredictPage(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self._spins = {}
        self._batch = None
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 24)
        root.setSpacing(16)

        top = QHBoxLayout()
        self.header = PageHeader("Prédiction", "Utilisez le modèle entraîné sur de nouvelles données.")
        top.addWidget(self.header, 1)
        for text, fn in (("Charger un modèle…", self.load_model), ("Enregistrer le modèle…", self.save_model)):
            b = QPushButton(text)
            b.setObjectName("Ghost")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(fn)
            top.addWidget(b)
            if "Enregistrer" in text:
                self.btn_save = b
        root.addLayout(top)

        self.empty = QLabel("Aucun modèle : entraînez-en un dans l'onglet « Modèles » ou chargez un modèle enregistré.")
        self.empty.setObjectName("Muted")
        root.addWidget(self.empty)

        self.body = QWidget()
        body = QHBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(18)
        root.addWidget(self.body, 1)

        # ----- formulaire
        card = QFrame()
        card.setObjectName("Card")
        card.setFixedWidth(430)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(4, 4, 4, 12)
        t = QLabel("Saisie manuelle")
        t.setObjectName("SectionTitle")
        t.setContentsMargins(14, 10, 0, 0)
        cl.addWidget(t)
        self.sa = QScrollArea()
        self.sa.setWidgetResizable(True)
        self.sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.form_host = QWidget()
        self.form = QGridLayout(self.form_host)
        self.form.setContentsMargins(14, 8, 14, 8)
        self.form.setVerticalSpacing(8)
        self.sa.setWidget(self.form_host)
        cl.addWidget(self.sa, 1)
        self.note = QLabel("")
        self.note.setObjectName("Muted")
        self.note.setWordWrap(True)
        self.note.setContentsMargins(14, 0, 14, 0)
        cl.addWidget(self.note)
        b = QPushButton("Prédire")
        b.setObjectName("Primary")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(self.predict_manual)
        bl = QVBoxLayout()
        bl.setContentsMargins(14, 6, 14, 0)
        bl.addWidget(b)
        cl.addLayout(bl)
        body.addWidget(card)

        # ----- résultat + fichier
        right = QVBoxLayout()
        right.setSpacing(14)
        body.addLayout(right, 1)
        self.res_card = QFrame()
        self.res_card.setObjectName("Card")
        rl = QVBoxLayout(self.res_card)
        rl.setContentsMargins(20, 16, 20, 16)
        rl.setSpacing(6)
        self.res_caption = QLabel("Résultat")
        self.res_caption.setObjectName("Muted")
        self.res_big = QLabel("—")
        self.res_big.setObjectName("BigResult")
        self.res_sub = QLabel("Renseignez les valeurs puis cliquez sur « Prédire ».")
        self.res_sub.setObjectName("Muted")
        self.res_sub.setWordWrap(True)
        rl.addWidget(self.res_caption)
        rl.addWidget(self.res_big)
        rl.addWidget(self.res_sub)
        self.bars = QVBoxLayout()
        self.bars.setSpacing(6)
        rl.addLayout(self.bars)
        right.addWidget(self.res_card)

        row = QHBoxLayout()
        lab = QLabel("Prédictions sur un fichier")
        lab.setObjectName("SectionTitle")
        row.addWidget(lab)
        row.addStretch(1)
        self.btn_file = QPushButton("Prédire sur un CSV…")
        self.btn_file.setObjectName("Ghost")
        self.btn_file.setCursor(Qt.PointingHandCursor)
        self.btn_file.clicked.connect(self.predict_file)
        self.btn_export = QPushButton("Enregistrer les prédictions…")
        self.btn_export.setObjectName("Ghost")
        self.btn_export.setCursor(Qt.PointingHandCursor)
        self.btn_export.clicked.connect(self.export_batch)
        self.btn_export.setVisible(False)
        row.addWidget(self.btn_file)
        row.addWidget(self.btn_export)
        right.addLayout(row)
        self.file_msg = QLabel("Le fichier doit contenir les mêmes colonnes que celles utilisées à l'entraînement.")
        self.file_msg.setObjectName("Muted")
        self.file_msg.setWordWrap(True)
        right.addWidget(self.file_msg)
        self.table = QTableView()
        setup_table(self.table, stretch_last=False)
        right.addWidget(self.table, 1)

        state.model_changed.connect(self._on_model)
        self._on_model()

    # ---------- modèle
    def _on_model(self):
        res = self.state.model
        has = res is not None
        self.body.setVisible(has)
        self.empty.setVisible(not has)
        self.btn_save.setEnabled(has)
        if not has:
            return
        self.header.sub.setText(f"{res['algo']} · cible « {res['target']} » · "
                                f"{len(res['features'])} variables · score test {res['test_score']:.3f}")
        while self.form.count():
            w = self.form.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self._spins = {}
        for i, f in enumerate(res["features"]):
            lab = QLabel(f"<b>{f}</b><br><span style='color:{C['muted']}; font-size:11px'>"
                         f"observé : {res['mins'][f]:.4g} → {res['maxs'][f]:.4g}</span>")
            sp = QDoubleSpinBox()
            sp.setRange(-1e9, 1e9)
            sp.setDecimals(3)
            sp.setFixedWidth(130)
            sp.setValue(float(res["medians"][f]))
            self.form.addWidget(lab, i, 0)
            self.form.addWidget(sp, i, 1)
            self._spins[f] = sp
        self.form.setRowStretch(len(res["features"]), 1)
        self.form.setColumnStretch(0, 1)
        zc = [c for c in res["cfg"].zero_cols if c in res["features"]]
        self.note.setText("Valeurs initiales : médianes du jeu d'entraînement."
                          + (f" Une valeur 0 est traitée comme manquante pour : {', '.join(zc)}." if zc else ""))
        self._clear_result()

    def _clear_result(self):
        self.res_big.setText("—")
        self.res_sub.setText("Renseignez les valeurs puis cliquez sur « Prédire ».")
        while self.bars.count():
            w = self.bars.takeAt(0)
            if w.layout():
                while w.layout().count():
                    x = w.layout().takeAt(0).widget()
                    if x:
                        x.deleteLater()
            elif w.widget():
                w.widget().deleteLater()

    def predict_manual(self):
        res = self.state.model
        try:
            out = ml.predict_one(res, {f: sp.value() for f, sp in self._spins.items()})
        except Exception as e:
            return QMessageBox.critical(self, "Prédiction impossible", str(e))
        self._clear_result()
        p = out["prediction"]
        if res["task"] == "classification":
            self.res_big.setText(str(p))
            conf = max(out["proba"].values()) if "proba" in out else None
            self.res_sub.setText(f"Classe prédite pour « {res['target']} »"
                                 + (f" · confiance {100 * conf:.0f} %" if conf is not None else ""))
            for name, pr in sorted(out.get("proba", {}).items(), key=lambda kv: -kv[1]):
                row = QHBoxLayout()
                lab = QLabel(f"{res['target']} = {name}")
                lab.setFixedWidth(150)
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setValue(int(pr * 1000))
                bar.setTextVisible(False)
                val = QLabel(f"{100 * pr:.1f} %")
                val.setFixedWidth(60)
                val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                row.addWidget(lab)
                row.addWidget(bar, 1)
                row.addWidget(val)
                self.bars.addLayout(row)
        else:
            self.res_big.setText(f"{float(p):.3f}")
            self.res_sub.setText(f"Valeur prédite pour « {res['target']} »")

    # ---------- fichier
    def predict_file(self):
        res = self.state.model
        path, _ = QFileDialog.getOpenFileName(self, "Fichier à prédire", "", "Fichiers CSV (*.csv *.txt *.tsv);;Tous (*)")
        if not path:
            return
        try:
            df, has_header = load_csv(path)
            feats = res["features"]
            if not set(feats) <= set(df.columns) and not has_header and df.shape[1] in (len(feats), len(feats) + 1):
                df.columns = feats + [f"_extra{i}" for i in range(df.shape[1] - len(feats))]
            out = ml.predict_frame(res, df)
        except Exception as e:
            self.file_msg.setText(f"<span style='color:{C['bad']}'>{e}</span>")
            return
        self._batch = out
        self.table.setModel(DataFrameModel(out))
        self.btn_export.setVisible(True)
        self.file_msg.setText(f"{len(out)} prédiction(s) effectuée(s) sur « {path.split('/')[-1].split(chr(92))[-1]} ».")

    def export_batch(self):
        if self._batch is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Enregistrer les prédictions", "predictions.csv", "CSV (*.csv)")
        if path:
            self._batch.to_csv(path, index=False, encoding="utf-8-sig")

    # ---------- sauvegarde / chargement
    def save_model(self):
        path, _ = QFileDialog.getSaveFileName(self, "Enregistrer le modèle", "modele_kitlearn.joblib",
                                              "Modèle KitLearn (*.joblib)")
        if path:
            joblib.dump(self.state.model, path)

    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Charger un modèle KitLearn (fichier de confiance uniquement)",
                                              "", "Modèle KitLearn (*.joblib)")
        if not path:
            return
        try:
            res = joblib.load(path)
            if not isinstance(res, dict) or "pipe" not in res or "features" not in res:
                raise ValueError("Ce fichier n'est pas un modèle KitLearn.")
        except Exception as e:
            return QMessageBox.critical(self, "Chargement impossible", str(e))
        self.state.set_model(res)
