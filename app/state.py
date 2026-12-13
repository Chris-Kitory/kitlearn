"""État partagé entre les pages : dataset, cible, prétraitement, modèle entraîné, thème."""
import os
from PySide6.QtCore import QObject, Signal
from .loader import load_csv
from .ml import PrepConfig


class AppState(QObject):
    changed = Signal()          # nouveau dataset chargé (tout est réinitialisé)
    columns_changed = Signal()  # colonne ajoutée au dataset courant
    prep_changed = Signal()     # configuration du prétraitement modifiée
    model_changed = Signal()    # modèle entraîné ou chargé
    theme_changed = Signal()    # thème sombre/clair modifié
    target_changed = Signal()   # colonne cible modifiée

    def __init__(self):
        super().__init__()
        self.df = None
        self.path = None
        self.has_header = True
        self.target = None      # colonne cible partagée entre les pages
        self.prep = PrepConfig()
        self.model = None       # dict de résultats (voir ml.train)
        self.history = []       # essais de modèles : [(task, ligne)]

    @property
    def name(self):
        return os.path.basename(self.path) if self.path else None

    def guess_target(self):
        """La dernière colonne est la cible si elle a peu de valeurs distinctes."""
        last = self.df.columns[-1]
        return last if self.df[last].nunique() <= 10 else None

    def load(self, path, has_header=None):
        self.df, self.has_header = load_csv(path, has_header)
        self.path = path
        self.target = self.guess_target()
        self.prep = PrepConfig()
        self.history = []
        self.changed.emit()

    def set_target(self, name):
        if name != self.target:
            self.target = name
            self.target_changed.emit()

    def add_column(self, name, series):
        self.df[name] = series
        self.columns_changed.emit()

    def set_prep(self, cfg):
        self.prep = cfg
        self.prep_changed.emit()

    def set_model(self, res):
        self.model = res
        self.model_changed.emit()
