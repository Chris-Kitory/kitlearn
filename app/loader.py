"""Chargement robuste d'un CSV (séparateur, encodage, présence d'en-têtes)."""
import pandas as pd


def _read(path, header, nrows=None):
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, sep=None, engine="python", header=header,
                               encoding=enc, nrows=nrows)
        except UnicodeDecodeError as e:
            last = e
    raise last


def detect_header(path) -> bool:
    """False si la première ligne ne contient que des nombres (pas d'en-têtes)."""
    first = _read(path, header=None, nrows=1).iloc[0]
    numeric = pd.to_numeric(first, errors="coerce").notna().all()
    return not numeric


def load_csv(path, has_header=None):
    """Retourne (DataFrame, has_header utilisé)."""
    if has_header is None:
        has_header = detect_header(path)
    df = _read(path, header=0 if has_header else None)
    if not has_header:
        df.columns = [f"Col{i + 1}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    return df, has_header
