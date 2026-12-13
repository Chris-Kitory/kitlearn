"""Widgets réutilisables : modèle de tableau pandas, cartes KPI, en-tête de page."""
import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, Qt, QModelIndex
from PySide6.QtGui import QColor
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QStyledItemDelegate, QHeaderView

from .theme import C


class DataFrameModel(QAbstractTableModel):
    """Affiche un DataFrame dans un QTableView. `highlight(row, col, value)` -> QColor | None."""

    def __init__(self, df: pd.DataFrame, highlight=None, digits=3):
        super().__init__()
        self.df = df
        self.highlight = highlight
        self.digits = digits

    def rowCount(self, parent=QModelIndex()):
        return len(self.df)

    def columnCount(self, parent=QModelIndex()):
        return self.df.shape[1]

    def _fmt(self, v):
        if v is None or (isinstance(v, (float, np.floating)) and pd.isna(v)):
            return "NaN"
        if isinstance(v, (float, np.floating)):
            v = float(v)
            return str(int(v)) if v.is_integer() else f"{v:.{self.digits}f}".rstrip("0").rstrip(".")
        return str(v)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self.df.iat[index.row(), index.column()]
        if role == Qt.DisplayRole:
            return self._fmt(v)
        if role == Qt.TextAlignmentRole:
            num = pd.api.types.is_number(v) and not pd.api.types.is_bool(v)
            return int(Qt.AlignVCenter | (Qt.AlignRight if num else Qt.AlignLeft))
        if role == Qt.ForegroundRole and isinstance(v, (float, np.floating)) and pd.isna(v):
            return QColor(C["bad"])
        if role == Qt.BackgroundRole and self.highlight:
            return self.highlight(index.row(), index.column(), v)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return str(self.df.columns[section]) if orientation == Qt.Horizontal else str(section)


class KpiCard(QFrame):
    def __init__(self, caption: str, value: str = "—", color: str | None = None, compact: bool = False):
        super().__init__()
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(*((12, 10, 12, 10) if compact else (18, 14, 18, 14)))
        lay.setSpacing(2)
        self.value = QLabel(value)
        self.value.setObjectName("KpiValue")
        if compact:
            self.value.setStyleSheet("font-size: 20px; font-weight: 700;")
        if color:
            self.value.setStyleSheet(f"color: {color};")
        cap = QLabel(caption)
        cap.setObjectName("KpiCaption")
        lay.addWidget(self.value)
        lay.addWidget(cap)

    def set(self, text: str):
        self.value.setText(text)


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = ""):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("PageTitle")
        s = QLabel(subtitle)
        s.setObjectName("PageSub")
        lay.addWidget(t)
        lay.addWidget(s)
        self.sub = s


class BgDelegate(QStyledItemDelegate):
    """Peint la couleur de fond du modèle (ignorée sinon avec la feuille de style)."""

    def paint(self, painter: QPainter, option, index):
        bg = index.data(Qt.BackgroundRole)
        if bg is not None:
            painter.fillRect(option.rect, bg)
        super().paint(painter, option, index)


def setup_table(t, stretch_last=True):
    t.setAlternatingRowColors(True)
    t.setShowGrid(False)
    t.setItemDelegate(BgDelegate(t))
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(34)
    h = t.horizontalHeader()
    h.setSectionResizeMode(QHeaderView.ResizeToContents)
    h.setStretchLastSection(stretch_last)
    h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
