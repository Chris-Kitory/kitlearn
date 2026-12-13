"""Page « Exploration » : résumé par colonne, zéros suspects, statistiques descriptives."""
import pandas as pd
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QTabWidget,
                               QTableView, QHeaderView)

from ..theme import C
from ..widgets import DataFrameModel, PageHeader, setup_table

COLS = ["Colonne", "Type", "Manquants", "% manq.", "Zéros", "% zéros", "Uniques",
        "Min", "Max", "Asymétrie"]


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        miss = int(s.isna().sum())
        zeros = int((s == 0).sum()) if num else 0
        rows.append([
            c, str(s.dtype), miss, round(100 * miss / n, 1) if n else 0.0,
            zeros, round(100 * zeros / n, 1) if n else 0.0, int(s.nunique()),
            float(s.min()) if num else float("nan"),
            float(s.max()) if num else float("nan"),
            round(float(s.skew()), 2) if num and s.nunique() > 1 else float("nan"),
        ])
    return pd.DataFrame(rows, columns=COLS)


def suspect_zero_columns(summary: pd.DataFrame) -> list[str]:
    """Colonnes numériques non binaires avec au moins 1 % de zéros : à examiner."""
    m = (summary["% zéros"] >= 1) & (summary["Uniques"] > 2)
    return summary.loc[m, "Colonne"].tolist()


class ExplorePage(QWidget):
    def __init__(self, state):
        super().__init__()
        self.state = state
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 24)
        root.setSpacing(16)
        self.header = PageHeader("Exploration", "Qualité des données : manquants, zéros, asymétrie.")
        root.addWidget(self.header)

        self.banner = QFrame()
        self.banner.setObjectName("Banner")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(16, 12, 16, 12)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        bl.addWidget(self.banner_text)
        root.addWidget(self.banner)

        self.tabs = QTabWidget()
        self.t_summary = self._table()
        self.t_stats = self._table()
        self.tabs.addTab(self.t_summary, "Résumé par colonne")
        self.tabs.addTab(self.t_stats, "Statistiques descriptives")
        root.addWidget(self.tabs, 1)

        self.empty = QLabel("Chargez d'abord un dataset dans l'onglet « Données ».")
        self.empty.setObjectName("Muted")
        root.addWidget(self.empty)
        state.changed.connect(self.refresh)
        state.theme_changed.connect(self.refresh)
        self.refresh()

    def _table(self):
        t = QTableView()
        setup_table(t, stretch_last=False)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        return t

    def refresh(self):
        df = self.state.df
        has = df is not None
        self.tabs.setVisible(has)
        self.banner.setVisible(has)
        self.empty.setVisible(not has)
        if not has:
            return
        summ = column_summary(df)
        sus = suspect_zero_columns(summ)
        if sus:
            self.banner_text.setText(
                f"<b style='color:{C['warn']}'>Zéros à examiner :</b> "
                + ", ".join(sus)
                + ".<br><span style='color:#8591B0'>Un zéro est-il une valeur possible pour cette "
                  "variable ? Si non, c'est probablement une valeur manquante codée par 0.</span>")
            self.banner.setObjectName("Banner")
        else:
            self.banner_text.setText(f"<b style='color:{C['ok']}'>Aucun zéro suspect détecté.</b>")
            self.banner.setObjectName("BannerInfo")
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)

        col = {c: i for i, c in enumerate(COLS)}
        warn, bad = QColor(C["warn_bg"]), QColor(C["bad_bg"])

        def hl(r, c, v):
            if c in (col["% zéros"], col["Zéros"]) and summ.iat[r, col["% zéros"]] >= 1 \
                    and summ.iat[r, col["Uniques"]] > 2:
                return warn
            if c in (col["% manq."], col["Manquants"]) and summ.iat[r, col["% manq."]] > 0:
                return bad
            if c == col["Asymétrie"] and v == v and abs(v) > 1:
                return warn
            return None

        self.t_summary.setModel(DataFrameModel(summ, highlight=hl))
        self.t_summary.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        desc = df.describe().T.reset_index().rename(columns={"index": "Colonne"})
        self.t_stats.setModel(DataFrameModel(desc, digits=2))
        self.t_stats.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.header.sub.setText(f"{self.state.name}  ·  {df.shape[1]} colonnes analysées")
