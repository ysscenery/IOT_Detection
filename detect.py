"""Zeek'in yazdigi conn.log dosyasini izler, her baglantiyi modele sorar, supheli olanda alarm verir.
Once src/train.py calistirilmis olmalidir (models/ocsvm_setB_g30.joblib).

Calistirma (proje klasorunde):
  python detect.py ~/zeek-live/conn.log          canli izleme, durdurmak icin Ctrl+C
  python detect.py ~/zeek-test/conn.log --once   hazir bir dosyayi bastan sona puanla ve cik

Yerel kesif trafigi ve cevapsiz kalan IPv6 denemeleri modele sorulmaz (skip_reason),
kac tane atlandigi sonda yazilir. --all ile atlananlar da satir satir gorunur.

Alarmlar ekrana ve conn.log'un yanindaki alarms.csv dosyasina yazilir.
"""
import argparse
import csv
import ipaddress
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from src.preprocess import prepare_for_model

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "ocsvm_setB_g30.joblib"

# Zeek'teki alan adi -> egitim verisindeki sutun adi
RENAME = {"orig_bytes": "src_bytes", "resp_bytes": "dst_bytes",
          "orig_pkts": "src_pkts", "resp_pkts": "dst_pkts",
          "orig_ip_bytes": "src_ip_bytes", "resp_ip_bytes": "dst_ip_bytes"}
MODEL_FIELDS = ["proto", "service", "duration", "orig_bytes", "resp_bytes", "conn_state",
                "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
ID_FIELDS = ["ts", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p"]
ALARM_FIELDS = ["time"] + ID_FIELDS[1:] + MODEL_FIELDS + ["score", "threshold"]

LINK_LOCAL = ipaddress.ip_network("fe80::/10")
LINK_MULTICAST = ipaddress.ip_network("ff02::/16")
GLOBAL_IPV6 = ipaddress.ip_network("2000::/3")
# ICMPv6 turleri: 130-132 ve 143 multicast uyeligi, 133-136 yonlendirici ve komsu kesfi
DISCOVERY_ICMPV6 = {"130", "131", "132", "133", "134", "135", "136", "143"}
FLOOD_PACKETS = 60  # bundan cok paket, saniyede 1'den hizli geldiyse atlanmaz

SKIP_DISCOVERY = "yerel kesif (mDNS, DHCPv6, ICMPv6)"
SKIP_IPV6 = "cevapsiz IPv6 denemesi"


def skip_reason(row):
    """Modele sorulmayacak baglantinin atlanma nedeni; sorulacaksa None.
    Kural bilerek dardir: fe80:: adresli SSH gibi gercek baglantilar atlanmaz."""
    try:
        src = ipaddress.ip_address(row["id.orig_h"])
        dst = ipaddress.ip_address(row["id.resp_h"])
        packets = int(row["orig_pkts"]) + int(row["resp_pkts"])
        duration = 0.0 if row["duration"] == "-" else float(row["duration"])
    except ValueError:
        return None
    proto, sport, dport = row["proto"], row["id.orig_p"], row["id.resp_p"]

    # Yonlendirilemeyen fe80:: adresinden internete web baglantisi: cevap gelmesi mumkun degil
    if (proto == "tcp" and row["conn_state"] == "S0" and dport in ("80", "443")
            and src in LINK_LOCAL and dst in GLOBAL_IPV6):
        return SKIP_IPV6

    if packets > FLOOD_PACKETS and packets > duration:
        return None
    mdns = proto == "udp" and sport == dport == "5353" and str(dst) in ("224.0.0.251", "ff02::fb")
    dhcpv6 = proto == "udp" and (sport, dport) == ("546", "547") and str(dst) == "ff02::1:2"
    icmpv6 = (proto == "icmp" and sport in DISCOVERY_ICMPV6
              and (src in LINK_LOCAL or str(src) == "::")
              and (dst in LINK_LOCAL or dst in LINK_MULTICAST))
    return SKIP_DISCOVERY if mdns or dhcpv6 or icmpv6 else None


class ConnLog:
    """conn.log'a eklenen yeni satirlari okur. Dosya henuz yoksa bekler,
    Zeek yeniden baslayip dosyayi bastan yazarsa bunu fark edip bastan okur."""

    def __init__(self, path, from_start):
        self.path = path
        self.file = None
        self.inode = None
        self.tail = b""      # sonu henuz yazilmamis satir
        self.fields = None   # sutun adlari, dosyanin #fields satirindan gelir
        self.skipped = 0     # bozuk satir sayisi
        # Izleme basladiginda dosyada zaten olan satirlar eskidir, canli modda atlanir
        self.skip_old = not from_start and path.exists()

    def _open(self):
        self.file = open(self.path, "rb")
        self.inode = self.path.stat().st_ino
        self.tail, self.fields = b"", None

    def read_new(self):
        """Yeni baglantilari sozluk listesi olarak dondurur."""
        rows = []
        try:
            if self.file is None:
                self._open()
            stat = self.path.stat()
            if stat.st_ino != self.inode or stat.st_size < self.file.tell():
                rows = self._parse(self.file.read())  # eski dosyada kalan son satirlar
                self.file.close()
                self._open()
        except FileNotFoundError:
            return rows
        rows += self._parse(self.file.read())
        if self.skip_old:
            self.skip_old = False
            return []
        return rows

    def _parse(self, data):
        lines = (self.tail + data).split(b"\n")
        self.tail = lines.pop()
        rows = []
        for raw in lines:
            line = raw.decode("utf-8", errors="replace")
            if line.startswith("#"):
                if line.startswith("#fields"):
                    self.fields = line.split("\t")[1:]
                    missing = set(ID_FIELDS + MODEL_FIELDS) - set(self.fields)
                    if missing:
                        raise SystemExit(f"Bu dosya conn.log degil, eksik alan: {sorted(missing)}")
                continue
            if not line:
                continue
            values = line.split("\t")
            if self.fields is None or len(values) != len(self.fields):
                self.skipped += 1
                continue
            rows.append(dict(zip(self.fields, values)))
        return rows


def fix_service(value):
    """Zeek birden cok servisi virgulle yazar, egitim verisinde 'smb;gssapi' diye gecer."""
    if set(value.split(",")) == {"smb", "gssapi"}:
        return "smb;gssapi"
    return value


def score(rows, bundle):
    """Baglantilarin anomali puanlari. Puan buyudukce baglanti daha anormal demektir."""
    df = pd.DataFrame(rows, columns=MODEL_FIELDS).rename(columns=RENAME)
    df["service"] = df["service"].map(fix_service)
    return -bundle["model"].decision_function(prepare_for_model(df, bundle))


def describe(row, status, detail):
    when = datetime.fromtimestamp(float(row["ts"])).strftime("%H:%M:%S")
    return (f"{status} {when}  "
            f"{row['id.orig_h']}:{row['id.orig_p']} -> {row['id.resp_h']}:{row['id.resp_p']}  "
            f"{row['proto']}/{row['service']} {row['conn_state']}  {detail}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path, help="Zeek'in yazdigi conn.log dosyasi")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="model paketi (.joblib)")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="kac saniyede bir yeni baglantilara bakilir (varsayilan 1)")
    parser.add_argument("--once", action="store_true", help="dosyayi bastan oku, puanla ve cik")
    parser.add_argument("--all", action="store_true", help="normal ve atlanan baglantilari da ekrana yaz")
    args = parser.parse_args()
    log_path = args.log.expanduser()

    if not args.model.exists():
        raise SystemExit(f"Model bulunamadi: {args.model}. Once: python src/train.py")
    if args.once and not log_path.exists():
        raise SystemExit(f"Dosya bulunamadi: {log_path}")
    if not log_path.parent.is_dir():
        raise SystemExit(f"Klasor bulunamadi: {log_path.parent}")

    bundle = joblib.load(args.model)
    threshold = bundle["threshold"]
    log = ConnLog(log_path, from_start=args.once)

    alarm_path = log_path.parent / "alarms.csv"
    is_new = not alarm_path.exists()
    total = alarms = 0
    skipped = Counter()
    with open(alarm_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALARM_FIELDS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        print(f"Model: {args.model.name} | Izlenen dosya: {log_path}", flush=True)
        if not args.once:
            print("Canli izleme basladi. Durdurmak icin Ctrl+C.", flush=True)
        try:
            while True:
                rows = []
                for row in log.read_new():
                    reason = skip_reason(row)
                    if reason is None:
                        rows.append(row)
                        continue
                    skipped[reason] += 1
                    if args.all:
                        print(describe(row, "atlandi", reason), flush=True)
                if rows:
                    for row, value in zip(rows, score(rows, bundle)):
                        alarm = value > threshold
                        total += 1
                        if alarm:
                            alarms += 1
                            when = datetime.fromtimestamp(float(row["ts"]))
                            writer.writerow({**row, "time": when.isoformat(timespec="seconds"),
                                             "score": f"{value:.6f}", "threshold": f"{threshold:.6f}"})
                        if alarm or args.all:
                            status = "ALARM " if alarm else "normal"
                            print(describe(row, status, f"puan {value:.4f} (esik {threshold:.4f})"),
                                  flush=True)
                    f.flush()
                if args.once:
                    if log.fields is None:
                        raise SystemExit("Bu dosya conn.log degil: #fields satiri yok.")
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print()

    rate = f" (%{100 * alarms / total:.0f})" if total else ""
    print(f"Toplam {total} baglanti, {alarms} alarm{rate}. Alarm kaydi: {alarm_path}")
    for reason, count in skipped.items():
        print(f"Atlanan {count} baglanti: {reason}")
    if log.skipped:
        print(f"Okunamayan satir: {log.skipped}")


if __name__ == "__main__":
    main()
