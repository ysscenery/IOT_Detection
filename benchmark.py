"""Kayitli iki modelin hizini, RAM kullanimini ve dosya boyutunu olcer.
Once src/train.py calistirilmis olmalidir.

Calistirma (proje klasorunde):  python benchmark.py
Sonuc ekrana ve results/benchmark_<islemci>.csv dosyasina yazilir.
"""
import argparse
import multiprocessing as mp
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn.svm  # noqa: F401  (RAM olcumunde kutuphane payi modele yazilmasin diye bastan yuklenir)

from src.preprocess import load_raw, prepare_for_model

ROOT = Path(__file__).resolve().parent
MODELS = {"Tam model": "ocsvm_g10_nu002.joblib",
          "Gomulu model (Set B)": "ocsvm_setB_g30.joblib"}
WARMUP = 20


def memory_mb(field):
    """/proc/self/status icinden bellek okur (yalnizca Linux). VmRSS: su an, VmHWM: en yuksek."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def measure(name, path, single, batch):
    """Tek bir modeli olcer. Her model ayri bir surecte calisir ki RAM degerleri karismasin."""
    rss_before = memory_mb("VmRSS")
    bundle = joblib.load(path)
    model, threshold = bundle["model"], bundle["threshold"]

    # 1) Baglantilar tek tek gelir: canli kullanimdaki durum
    rows = [single.iloc[[i]] for i in range(len(single))]
    prep_ms, model_ms = [], []
    for i, row in enumerate(rows[:WARMUP] + rows):
        t0 = time.perf_counter()
        X = prepare_for_model(row, bundle)
        t1 = time.perf_counter()
        _ = -model.decision_function(X) > threshold
        t2 = time.perf_counter()
        if i >= WARMUP:  # ilk turlar isinma, sayilmaz
            prep_ms.append((t1 - t0) * 1000)
            model_ms.append((t2 - t1) * 1000)
    total_ms = np.add(prep_ms, model_ms)

    # 2) Baglantilar toplu gelir: 5 denemenin ortancasi
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = -model.decision_function(prepare_for_model(batch, bundle)) > threshold
        times.append(time.perf_counter() - t0)

    return {
        "Model": name,
        "Kolon": len(bundle["columns"]),
        "Destek vektoru": len(model.support_),
        "Dosya boyutu (KB)": path.stat().st_size / 1024,
        "Hazirlama (ms, ortanca)": np.median(prep_ms),
        "Model (ms, ortanca)": np.median(model_ms),
        "Toplam (ms, ortanca)": np.median(total_ms),
        "Toplam (ms, %95)": np.quantile(total_ms, 0.95),
        "Baglanti/sn (tek tek)": 1000 / total_ms.mean(),
        f"Baglanti/sn ({len(batch)}'lik toplu)": len(batch) / np.median(times),
        "RAM: program toplam, en yuksek (MB)": memory_mb("VmHWM"),
        "RAM: model ve olcumun ekledigi (MB)": memory_mb("VmHWM") - rss_before,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=500, help="tek tek olculecek baglanti sayisi")
    parser.add_argument("--batch", type=int, default=1000, help="toplu olcumdeki baglanti sayisi")
    args = parser.parse_args()

    paths = {name: ROOT / "models" / file for name, file in MODELS.items()}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"Model bulunamadi: {', '.join(missing)}. Once: python src/train.py")

    print("Ornek baglantilar seciliyor...", flush=True)
    raw = load_raw(ROOT / "dataset" / "train_test_network.csv")
    single = raw.sample(args.n, random_state=42)
    batch = raw.sample(args.batch, random_state=43)
    del raw

    results = []
    ctx = mp.get_context("spawn")
    for name, path in paths.items():
        print(f"Olculuyor: {name}", flush=True)
        with ctx.Pool(1) as pool:
            results.append(pool.apply(measure, (name, path, single, batch)))

    table = pd.DataFrame(results).set_index("Model").T
    print(f"\nCihaz: {platform.machine()}, Python {platform.python_version()}\n")
    print(table.map(lambda v: f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}").to_string())

    out = ROOT / "results" / f"benchmark_{platform.machine()}.csv"
    out.parent.mkdir(exist_ok=True)
    table.round(3).to_csv(out)
    print(f"\nKaydedildi: results/{out.name}")


if __name__ == "__main__":
    main()
