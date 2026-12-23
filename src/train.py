"""Iki One-Class SVM modelini egitir, final test sonucunu yazdirir ve models/ klasorune kaydeder.
Notebook'taki adimlarin aynisidir; notebook acmaya gerek kalmaz.

Calistirma (proje klasorunde):  python src/train.py
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.preprocess import CAT_COLS, clean, encode, fit_scaler, load_raw, split_normal_only

SEED = 42
TARGET_FPR = 0.05  # esik: dogrulama normallerinin %5'i alarm verecek sekilde secilir

# Set B: yalnizca paket basliklarindan cikarilabilen 11 sutun (one-hot sonrasi 33 kolon)
SET_B = ["duration", "dst_pkts", "conn_state", "proto", "src_bytes", "dst_bytes",
         "src_pkts", "src_ip_bytes", "dst_ip_bytes", "missed_bytes", "service"]

MODELS = [
    {"name": "Tam model", "file": "ocsvm_g10_nu002.joblib",
     "gamma": 10, "nu": 0.02, "features": None},
    {"name": "Gomulu model (Set B)", "file": "ocsvm_setB_g30.joblib",
     "gamma": 30, "nu": 0.02, "features": SET_B},
]


def select_columns(all_columns, features):
    """Ham sutun adlarindan one-hot sonrasi kolonlari bulur (proto -> proto_tcp, proto_udp ...)."""
    if features is None:
        return list(all_columns)
    prefixes = tuple(f + "_" for f in features if f in CAT_COLS)
    return [c for c in all_columns if c in features or c.startswith(prefixes)]


def final_test_mask(y_test):
    """Ayar secerken kullanilan saldirilari (%20) final testten cikarir."""
    y = np.asarray(y_test)
    attacks = np.where(y == 1)[0]
    used = np.random.default_rng(SEED).choice(attacks, size=int(0.2 * len(attacks)), replace=False)
    mask = np.ones(len(y), dtype=bool)
    mask[used] = False
    return mask


def main():
    t0 = time.perf_counter()
    print("Veri okunuyor ve hazirlaniyor...", flush=True)
    df, y, attack_type = clean(load_raw(ROOT / "dataset" / "train_test_network.csv"))
    X_train, X_val, X_test, y_test, _ = split_normal_only(encode(df), y, attack_type, seed=SEED)
    mask = final_test_mask(y_test)
    X_final, y_final = X_test[mask], np.asarray(y_test)[mask]
    print(f"Egitim: {X_train.shape}  Dogrulama: {X_val.shape}  Final test: {X_final.shape}"
          f"  ({time.perf_counter() - t0:.1f} sn)")

    (ROOT / "models").mkdir(exist_ok=True)
    for cfg in MODELS:
        print(f"\n=== {cfg['name']} ===", flush=True)
        cols = select_columns(X_train.columns, cfg["features"])
        scaler = fit_scaler(X_train[cols].values)

        t0 = time.perf_counter()
        model = OneClassSVM(kernel="rbf", gamma=cfg["gamma"], nu=cfg["nu"])
        model.fit(scaler.transform(X_train[cols].values))
        print(f"Egitim suresi: {time.perf_counter() - t0:.1f} sn | kolon: {len(cols)}"
              f" | destek vektoru: {len(model.support_)}", flush=True)

        # Skor buyudukce baglanti daha anormal demektir
        val_scores = -model.decision_function(scaler.transform(X_val[cols].values))
        threshold = float(np.quantile(val_scores, 1 - TARGET_FPR))

        # prepare_for_model() scaler_mean ve scaler_scale bekler
        path = ROOT / "models" / cfg["file"]
        joblib.dump({"model": model, "threshold": threshold, "columns": cols,
                     "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_}, path)
        print(f"Kaydedildi: models/{cfg['file']} ({path.stat().st_size / 1024:.0f} KB)")

        print("Final test hesaplaniyor...", flush=True)
        scores = -model.decision_function(scaler.transform(X_final[cols].values))
        pred = (scores > threshold).astype(int)
        print(f"Yanlis alarm: {pred[y_final == 0].mean():.3f}"
              f" | Precision: {precision_score(y_final, pred):.3f}"
              f" | Recall: {recall_score(y_final, pred):.3f}"
              f" | F1: {f1_score(y_final, pred):.3f}"
              f" | AUC: {roc_auc_score(y_final, scores):.3f}")


if __name__ == "__main__":
    main()
