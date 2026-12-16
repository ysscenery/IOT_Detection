"""TON_IoT network verisi icin veri hazirlama fonksiyonlari.
Hem notebook'larda hem de Raspberry Pi tarafinda ayni adimlar kullanilsin diye burada."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DROP_COLS = ["ts", "src_ip", "dst_ip", "src_port", "dst_port",
             "dns_query", "ssl_subject", "ssl_issuer", "http_uri",
             "http_user_agent", "weird_name", "weird_addl"]
BOOL_COLS = ["dns_AA", "dns_RD", "dns_RA", "dns_rejected",
             "ssl_resumed", "ssl_established", "weird_notice"]
CAT_COLS = ["proto", "service", "conn_state", "ssl_version", "ssl_cipher",
            "http_method", "http_version", "http_orig_mime_types", "http_resp_mime_types"]
SKEWED = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts",
          "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
          "http_request_body_len", "http_response_body_len"]


def load_raw(path):
    return pd.read_csv(path, low_memory=False)


def clean(df, dedup=True):
    """Gereksiz sutunlari siler, '-' degerlerini doldurur, T/F'yi 1/0 yapar.
    Dondurur: (ozellikler, label, type). Canli veride label/type yoksa None doner."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = df.replace("-", np.nan)
    if dedup:
        df = df.drop_duplicates()
    y = df.pop("label") if "label" in df.columns else None
    attack_type = df.pop("type") if "type" in df.columns else None

    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = df[c].map({"T": 1, "F": 0}).fillna(0)
    if "http_trans_depth" in df.columns:
        df["http_trans_depth"] = pd.to_numeric(df["http_trans_depth"], errors="coerce")

    cat = [c for c in CAT_COLS if c in df.columns]
    num = [c for c in df.columns if c not in cat]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    df[cat] = df[cat].fillna("none")
    return df, y, attack_type


def encode(df, columns=None):
    """One-hot + log1p. columns verilirse sutunlar egitimdekiyle ayni siraya getirilir
    (canli veride bazi kategoriler hic gorunmeyebilir, eksikler 0 olur)."""
    X = pd.get_dummies(df, columns=[c for c in CAT_COLS if c in df.columns], dtype=int)
    for c in SKEWED:
        if c in X.columns:
            X[c] = np.log1p(X[c].astype(float).clip(lower=0))
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def split_normal_only(X, y, attack_type, seed=42):
    """Normalleri %70 egitim / %15 dogrulama / %15 test bolur, tum saldirilar teste gider."""
    norm = X[y == 0]
    X_train, X_rest = train_test_split(norm, test_size=0.30, random_state=seed)
    X_val, X_test_norm = train_test_split(X_rest, test_size=0.50, random_state=seed)
    X_test = pd.concat([X_test_norm, X[y == 1]])
    return X_train, X_val, X_test, y.loc[X_test.index], attack_type.loc[X_test.index]


def fit_scaler(X_train):
    return StandardScaler().fit(X_train)


def prepare_for_model(df_raw, bundle):
    """Kaydedilen model paketiyle (ornegin ocsvm_setB_g30.joblib) canli veriyi
    modele hazir hale getirir. Pi tarafinda kullanilacak fonksiyon bu."""
    df, _, _ = clean(df_raw, dedup=False)
    X = encode(df, columns=bundle["columns"])
    return (X.values - bundle["scaler_mean"]) / bundle["scaler_scale"]