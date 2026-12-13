"""Moteur d'apprentissage de KitLearn (indépendant de l'interface).

Principe anti-fuite : tout le prétraitement (zéros -> NaN, imputation, log, mise à l'échelle)
est dans un Pipeline scikit-learn ajusté UNIQUEMENT sur les données d'entraînement.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, classification_report)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

IMPUTE_LABELS = {
    "median": "Médiane",
    "mean": "Moyenne",
    "most_frequent": "Valeur la plus fréquente",
    "drop": "Supprimer les lignes incomplètes",
}
SCALE_LABELS = {
    "standard": "Standardisation (moyenne 0, écart-type 1)",
    "minmax": "Min-Max (valeurs entre 0 et 1)",
    "none": "Aucune",
}


class PrepConfig:
    """Choix de prétraitement faits dans la page « Prétraitement »."""

    def __init__(self, zero_cols=None, impute="median", log_cols=None, scale="standard"):
        self.zero_cols = list(zero_cols or [])
        self.impute = impute
        self.log_cols = list(log_cols or [])
        self.scale = scale

    def copy(self):
        return PrepConfig(self.zero_cols, self.impute, self.log_cols, self.scale)

    def summary(self):
        z = f"{len(self.zero_cols)} col. zéros→NaN"
        l = f"{len(self.log_cols)} col. log"
        return f"{z} · {IMPUTE_LABELS[self.impute].lower()} · {l} · échelle : {self.scale}"


# ---------------------------------------------------------------- transformateurs
class ZeroToNan(BaseEstimator, TransformerMixin):
    """Remplace les zéros par NaN dans les colonnes données (par indice)."""

    def __init__(self, idx=()):
        self.idx = idx

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]  # marque le transformateur comme « ajusté »
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        for i in self.idx:
            X[X[:, i] == 0, i] = np.nan
        return X


class LogTransform(BaseEstimator, TransformerMixin):
    """log(1 + x) sur les colonnes données (valeurs négatives ramenées à 0)."""

    def __init__(self, idx=()):
        self.idx = idx

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]  # marque le transformateur comme « ajusté »
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        for i in self.idx:
            X[:, i] = np.log1p(np.maximum(X[:, i], 0))
        return X


def build_prep(cfg: PrepConfig, features, scale=True):
    idx = lambda cols: tuple(features.index(c) for c in cols if c in features)
    strategy = "median" if cfg.impute == "drop" else cfg.impute
    steps = [
        ("zeros", ZeroToNan(idx(cfg.zero_cols))),
        ("impute", SimpleImputer(strategy=strategy, keep_empty_features=True)),
        ("log", LogTransform(idx(cfg.log_cols))),
    ]
    if scale and cfg.scale == "standard":
        steps.append(("scale", StandardScaler()))
    elif scale and cfg.scale == "minmax":
        steps.append(("scale", MinMaxScaler()))
    return Pipeline(steps)


# ---------------------------------------------------------------- algorithmes
# paramètre : (clé, libellé, type, défaut, min, max, décimales)
_DEPTH = ("max_depth", "Profondeur max (0 = illimitée)", int, 4, 0, 50, 0)
_NEIGH = ("n_neighbors", "Nombre de voisins", int, 5, 1, 100, 0)
_TREES = ("n_estimators", "Nombre d'arbres", int, 200, 10, 1000, 0)
_C = ("C", "Régularisation C", float, 1.0, 0.001, 1000.0, 3)
_BAL = ("class_weight", "Équilibrer les classes", bool, False, 0, 1, 0)

ALGOS = {
    "classification": {
        "Régression logistique": dict(cls=LogisticRegression, params=[_C, _BAL], fixed=dict(max_iter=3000), tree=False),
        "Arbre de décision": dict(cls=DecisionTreeClassifier, params=[_DEPTH, _BAL], fixed={}, tree=True),
        "Random Forest": dict(cls=RandomForestClassifier, params=[_TREES, _DEPTH, _BAL], fixed={}, tree=True),
        "K plus proches voisins": dict(cls=KNeighborsClassifier, params=[_NEIGH], fixed={}, tree=False),
        "SVM": dict(cls=SVC, params=[_C, _BAL], fixed=dict(probability=True), tree=False),
    },
    "regression": {
        "Régression linéaire": dict(cls=LinearRegression, params=[], fixed={}, tree=False),
        "Arbre de décision": dict(cls=DecisionTreeRegressor, params=[_DEPTH], fixed={}, tree=True),
        "Random Forest": dict(cls=RandomForestRegressor, params=[_TREES, _DEPTH], fixed={}, tree=True),
        "K plus proches voisins": dict(cls=KNeighborsRegressor, params=[_NEIGH], fixed={}, tree=False),
        "SVM (SVR)": dict(cls=SVR, params=[_C], fixed={}, tree=False),
    },
}


def make_estimator(task, algo, params, seed):
    spec = ALGOS[task][algo]
    kw = dict(spec["fixed"])
    for key, *_ in spec["params"]:
        v = params.get(key)
        if key == "max_depth":
            kw[key] = None if not v else int(v)
        elif key == "class_weight":
            kw[key] = "balanced" if v else None
        elif v is not None:
            kw[key] = v
    est = spec["cls"]
    if "random_state" in est().get_params():
        kw["random_state"] = seed
    return est(**kw)


def detect_task(series: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "classification"
    return "classification" if series.nunique() <= 10 else "regression"


def numeric_columns(df, exclude=()):
    return [c for c in df.columns if c not in exclude
            and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


# ---------------------------------------------------------------- aperçu du prétraitement
def preview_prep(df, features, cfg: PrepConfig):
    """Statistiques avant/après (ajustées sur tout le jeu : simple aperçu, pas l'entraînement)."""
    Xall = df[features].apply(pd.to_numeric, errors="coerce")
    nan_created = {c: int((Xall[c] == 0).sum()) if c in cfg.zero_cols else 0 for c in features}
    Xz = Xall.copy()
    for c in cfg.zero_cols:
        if c in Xz:
            Xz.loc[Xz[c] == 0, c] = np.nan
    dropped = 0
    X = Xall
    if cfg.impute == "drop":
        keep = Xz.notna().all(axis=1)
        dropped = int((~keep).sum())
        X = Xall[keep]
    prep = build_prep(cfg, features)
    after = pd.DataFrame(prep.fit_transform(X.to_numpy(float)), columns=features, index=X.index)
    rows = []
    for c in features:
        b = Xz[c]  # avant : zéros déjà convertis en NaN (les NaN sont ignorés par mean/std/skew)
        rows.append([c, nan_created[c],
                     round(float(b.mean()), 3), round(float(after[c].mean()), 3),
                     round(float(b.std()), 3), round(float(after[c].std()), 3),
                     round(float(b.skew()), 2), round(float(after[c].skew()), 2)])
    cols = ["Colonne", "Zéros→NaN", "Moy. avant", "Moy. après", "σ avant", "σ après",
            "Asym. avant", "Asym. après"]
    return pd.DataFrame(rows, columns=cols), after, dropped


# ---------------------------------------------------------------- entraînement
def _prepare_target(y, task):
    if task == "classification":
        if pd.api.types.is_numeric_dtype(y) and (y.dropna() % 1 == 0).all():
            return y.astype(int)
        return y.astype(str)
    return y.astype(float)


def train(df, target, features, task, algo, params, cfg: PrepConfig, test_size=0.2, cv=5, seed=42):
    d = df[features + [target]].copy()
    d = d[d[target].notna()]
    X_df = d[features].apply(pd.to_numeric, errors="coerce")
    n_start = len(d)
    if cfg.impute == "drop":
        Xz = X_df.copy()
        for c in cfg.zero_cols:
            if c in Xz:
                Xz.loc[Xz[c] == 0, c] = np.nan
        keep = Xz.notna().all(axis=1)
        X_df, d = X_df[keep], d[keep]
    if len(d) < 20:
        raise ValueError(f"Seulement {len(d)} lignes exploitables : trop peu pour entraîner un modèle.")
    y = _prepare_target(d[target], task)
    X = X_df.to_numpy(float)

    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=stratify,
                                                  random_state=seed)
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)

    spec = ALGOS[task][algo]
    est = make_estimator(task, algo, params, seed)
    # Les arbres n'ont pas besoin de mise à l'échelle (seuils de coupure)
    pipe = Pipeline([("prep", build_prep(cfg, features, scale=not spec["tree"])), ("model", est)])
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    model = pipe.named_steps["model"]

    res = dict(pipe=pipe, features=list(features), target=target, task=task, algo=algo,
               params=dict(params), cfg=cfg.copy(), y_test=np.asarray(y_te), y_pred=np.asarray(y_pred),
               n_rows=len(d), n_dropped=n_start - len(d), n_train=len(y_tr), n_test=len(y_te),
               scaled=not spec["tree"] and cfg.scale != "none",
               medians=X_df.median(), mins=X_df.min(), maxs=X_df.max(), proba=None, classes=None)

    # --- métriques
    if task == "classification":
        classes = list(model.classes_)
        res["classes"] = classes
        acc = accuracy_score(y_te, y_pred)
        pr = precision_score(y_te, y_pred, average="macro", zero_division=0)
        rc = recall_score(y_te, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
        auc = None
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X_te)
            res["proba"] = proba
            try:
                auc = roc_auc_score(y_te, proba[:, 1]) if len(classes) == 2 else \
                    roc_auc_score(y_te, proba, multi_class="ovr", average="macro", labels=classes)
            except ValueError:
                auc = None
        scoring = "accuracy"
        res["train_score"] = accuracy_score(y_tr, pipe.predict(X_tr))
        res["test_score"] = acc
        res["secondary"] = f1
        res["kpis"] = [("Accuracy", f"{acc:.3f}"), ("Précision", f"{pr:.3f}"),
                       ("Rappel", f"{rc:.3f}"), ("F1", f"{f1:.3f}"),
                       ("AUC", f"{auc:.3f}" if auc is not None else "—")]
        res["cm"] = confusion_matrix(y_te, y_pred, labels=classes)
        res["report"] = classification_report(y_te, y_pred, zero_division=0)
        res["auc"] = auc
    else:
        r2 = r2_score(y_te, y_pred)
        mae = mean_absolute_error(y_te, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        scoring = "r2"
        res["train_score"] = r2_score(y_tr, pipe.predict(X_tr))
        res["test_score"] = r2
        res["secondary"] = rmse
        res["kpis"] = [("R²", f"{r2:.3f}"), ("MAE", f"{mae:.3f}"), ("RMSE", f"{rmse:.3f}")]

    # --- validation croisée sur l'entraînement uniquement
    res["cv"] = (float("nan"), float("nan"))
    try:
        if task == "classification":
            k = min(cv, int(pd.Series(y_tr).value_counts().min()))
            splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if k >= 2 else None
        else:
            k, splitter = cv, KFold(cv, shuffle=True, random_state=seed)
        if splitter is not None:
            sc = cross_val_score(pipe, X_tr, y_tr, cv=splitter, scoring=scoring)
            res["cv"] = (float(sc.mean()), float(sc.std()))
    except Exception:
        pass
    m, s = res["cv"]
    res["kpis"].append(("CV accuracy" if scoring == "accuracy" else "CV R²", "—" if np.isnan(m) else f"{m:.3f} ± {s:.3f}"))

    # --- importance des variables
    res["importance"], res["imp_kind"] = _importance(pipe, model, features, X_te, y_te, scoring, seed)
    return res


def _importance(pipe, model, features, X_te, y_te, scoring, seed):
    if hasattr(model, "feature_importances_"):
        v, kind = model.feature_importances_, "Importance (réduction d'impureté)"
    elif hasattr(model, "coef_"):
        v = np.abs(np.atleast_2d(model.coef_)).mean(axis=0)
        kind = "Importance (|coefficient|, variables mises à l'échelle)"
    else:
        r = permutation_importance(pipe, X_te, y_te, n_repeats=5, random_state=seed, scoring=scoring)
        v, kind = np.maximum(r.importances_mean, 0), "Importance (permutation sur le test)"
    return pd.Series(v, index=features).sort_values(), kind


# ---------------------------------------------------------------- prédiction
def predict_one(res, values: dict):
    x = np.array([[float(values[f]) for f in res["features"]]])
    pipe = res["pipe"]
    out = {"prediction": pipe.predict(x)[0]}
    if res["task"] == "classification" and hasattr(pipe, "predict_proba"):
        out["proba"] = dict(zip([str(c) for c in res["classes"]], pipe.predict_proba(x)[0]))
    return out


def predict_frame(res, df):
    missing = [f for f in res["features"] if f not in df.columns]
    if missing:
        raise ValueError("Colonnes manquantes dans le fichier : " + ", ".join(missing))
    X = df[res["features"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    out = df.copy()
    out["Prédiction"] = res["pipe"].predict(X)
    if res["task"] == "classification" and hasattr(res["pipe"], "predict_proba"):
        out["Confiance"] = res["pipe"].predict_proba(X).max(axis=1).round(3)
    return out


def history_row(n, res):
    m, s = res["cv"]
    sec = f"{res['secondary']:.3f}"
    return [n, res["algo"], res["target"], len(res["features"]),
            round(res["test_score"], 3), "—" if np.isnan(m) else f"{m:.3f} ± {s:.3f}", sec]


HISTORY_COLS = {
    "classification": ["#", "Modèle", "Cible", "Variables", "Accuracy test", "CV accuracy", "F1 macro"],
    "regression": ["#", "Modèle", "Cible", "Variables", "R² test", "CV R²", "RMSE"],
}
