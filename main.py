import sys


def selftest():
    """Vérifie que le moteur d'apprentissage fonctionne (utile pour tester le .exe compilé).
    Écrit le résultat dans selftest.txt."""
    import numpy as np
    import pandas as pd
    from app import ml
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    df["cls"] = (df.a + rng.normal(size=200) > 0).astype(int)
    df["val"] = df.a * 2 + rng.normal(size=200)
    cfg = ml.PrepConfig(zero_cols=["b"], log_cols=[], scale="standard")
    lines = []
    for task, target in (("classification", "cls"), ("regression", "val")):
        feats = [c for c in "abcd"]
        for algo, spec in ml.ALGOS[task].items():
            params = {p[0]: p[3] for p in spec["params"]}
            r = ml.train(df, target, feats, task, algo, params, cfg, cv=3)
            lines.append(f"OK {task} / {algo} : {r['kpis'][0][0]} = {r['kpis'][0][1]}")
    out = "\n".join(lines) + "\nTOUT EST OK"
    with open("selftest.txt", "w", encoding="utf-8") as f:
        f.write(out)
    print(out)


def main():
    if "--selftest" in sys.argv:
        return selftest()
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from app import theme
    from app.main_window import MainWindow
    qt = QApplication(sys.argv)
    qt.setApplicationName("KitLearn")
    qt.setOrganizationName("KitLearn")
    theme.set_mode(QSettings().value("theme", "dark"))
    qt.setStyleSheet(theme.stylesheet())
    win = MainWindow()
    win.show()
    sys.exit(qt.exec())


if __name__ == "__main__":
    main()
