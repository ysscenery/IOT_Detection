"""Kendi agimizin normal trafigiyle ikinci One-Class SVM modelini egitir (Set B sutunlari).
Girdi, icinde saldiri olmayan bir Zeek conn.log dosyasidir.

Calistirma (proje klasorunde):  python src/train_local.py ~/zeek-normal/conn.log
detect.py'nin atladigi baglantilar (skip_reason) egitime de girmez.
Sonuc models/ocsvm_local.joblib dosyasina yazilir. TON_IoT modeline dokunmaz.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detect import MODEL_FIELDS, RENAME, ConnLog, fix_service, score, skip_reason
from src.preprocess import clean, encode, fit_scaler, load_raw
from src.train import SEED, SET_B

NU = 0.02
GAMMAS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
FOLDS = 5
MIN_ROWS = 100


def read_connections(path):
    """conn.log satirlarini zaman sirasiyla, egitimdeki sutun adlariyla dondurur."""
    rows = sorted(ConnLog(path, from_start=True).read_new(), key=lambda r: float(r["ts"]))
    print(f"Okunan baglanti: {len(rows)}")
    reasons = [skip_reason(r) for r in rows]
    for reason, count in Counter(r for r in reasons if r).items():
        print(f"Atlanan {count} baglanti: {reason}")
    rows = [r for r, reason in zip(rows, reasons) if reason is None]
    df = pd.DataFrame(rows, columns=MODEL_FIELDS).rename(columns=RENAME)
    df["service"] = df["service"].map(fix_service)
    return df


def fit(df, gamma):
    """Modeli egitir; detect.py'nin bekledigi paketi dondurur (esik sonra eklenir)."""
    X = encode(clean(df, dedup=False)[0])
    scaler = fit_scaler(X.values)
    model = OneClassSVM(kernel="rbf", gamma=gamma, nu=NU).fit(scaler.transform(X.values))
    return {"model": model, "columns": list(X.columns),
            "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_}


def scores_of(df, bundle):
    """score() Zeek alan adlarini bekler, sutunlari ona gore geri cevirir."""
    return score(df.rename(columns={v: k for k, v in RENAME.items()}), bundle)


def cv_scores(df, gamma):
    """Her baglantiyi, onu egitimde gormemis bir modelle puanlar (zamana gore 5 blok)."""
    parts = np.array_split(np.arange(len(df)), FOLDS)
    return np.concatenate([scores_of(df.iloc[p], fit(df.drop(df.index[p]), gamma)) for p in parts])


def load_attacks(n):
    """TON_IoT'den saldiri ornekleri: yarisi gamma secimi, yarisi sonuc olcumu icin."""
    raw = load_raw(ROOT / "dataset" / "train_test_network.csv")
    raw = raw.loc[raw["label"] == 1, SET_B].drop_duplicates()
    raw = raw.sample(min(n, len(raw)), random_state=SEED)
    return raw.iloc[::2], raw.iloc[1::2]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, help="normal trafigin conn.log dosyasi")
    parser.add_argument("--fpr", type=float, default=0.02,
                        help="hedef yanlis alarm orani (varsayilan 0.02)")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "ocsvm_local.joblib")
    args = parser.parse_args()
    path = args.log.expanduser()
    if not path.exists():
        raise SystemExit(f"Dosya bulunamadi: {path}")

    df = read_connections(path)
    print(f"Kullanilan baglanti: {len(df)}\n")
    if len(df) < MIN_ROWS:
        raise SystemExit(f"En az {MIN_ROWS} baglanti gerekli. Daha uzun sure trafik toplayin.")
    print(df.groupby(["proto", "service", "conn_state"]).size()
          .sort_values(ascending=False).head(12).to_string())

    # Son %20 yalnizca sonucu olcmek icin ayrilir
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    tune_attacks, test_attacks = load_attacks(4000)
    print(f"\nEgitim: {len(train)}  Test: {len(test)}  (normal baglanti)\n")

    print("gamma   esik     yakalanan saldiri (TON_IoT)")
    results = []
    for gamma in GAMMAS:
        threshold = float(np.quantile(cv_scores(train, gamma), 1 - args.fpr))
        bundle = fit(train, gamma) | {"threshold": threshold}
        recall = (scores_of(tune_attacks, bundle) > threshold).mean()
        results.append((recall, gamma, bundle))
        print(f"{gamma:<7} {threshold:<8.4f} {recall:.3f}", flush=True)

    # En iyiye 0.01 yakin olanlardan en kucuk gamma: yeni normal trafige daha toleransli
    best = max(r[0] for r in results)
    if best == 0:
        raise SystemExit("Hicbir ayar saldirilari ayiramadi, model kaydedilmedi.")
    recall, gamma, bundle = next(r for r in results if r[0] >= best - 0.01)
    threshold = bundle["threshold"]

    false_alarm = (scores_of(test, bundle) > threshold).sum()
    caught = (scores_of(test_attacks, bundle) > threshold).mean()
    print(f"\nSecilen gamma: {gamma} | destek vektoru: {len(bundle['model'].support_)}")
    print(f"Yanlis alarm (ayrilan normal trafik): {false_alarm}/{len(test)}"
          f" (%{100 * false_alarm / len(test):.1f})")
    print(f"Yakalanan saldiri (ayrilan TON_IoT ornekleri): %{100 * caught:.1f}")

    joblib.dump(bundle, args.out)
    print(f"Kaydedildi: {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
