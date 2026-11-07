# Pemuatan data dan model, serta fungsi prediksi. Hasil di-cache agar aplikasi cepat.
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

from utils.konstanta import FITUR, BERKAS_WAJIB

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL = ROOT / "models"


def berkas_hilang():
    hilang = [b for b in BERKAS_WAJIB if not (ROOT / b).exists()]
    for nama in ("uji", "final"):
        ada_json = (MODEL / f"model_xgboost_ahh_{nama}.json").exists()
        ada_joblib = (MODEL / f"model_xgboost_ahh_{nama}.joblib").exists()
        if not (ada_json or ada_joblib):
            hilang.append(f"models/model_xgboost_ahh_{nama}.json")
    return hilang


@st.cache_data
def muat_config():
    with open(MODEL / "model_config.json") as f:
        return json.load(f)


@st.cache_resource
def muat_model(nama):
    # Format JSON diutamakan karena tidak bergantung pada versi XGBoost
    path_json = MODEL / f"model_xgboost_ahh_{nama}.json"
    if path_json.exists():
        model = XGBRegressor()
        model.load_model(str(path_json))
        return model
    return joblib.load(MODEL / f"model_xgboost_ahh_{nama}.joblib")


def rf_tersedia():
    return all((MODEL / f"model_rf_ahh_{n}.npz").exists() for n in ("uji", "final"))


@st.cache_resource
def muat_rf(nama):
    # Random Forest disimpan sebagai larik pohon (.npz) sehingga tidak bergantung pada versi scikit-learn
    a = np.load(MODEL / f"model_rf_ahh_{nama}.npz")
    return {k: a[k] for k in ("kiri", "kanan", "fitur", "ambang", "nilai", "akar")}


def prediksi_rf(nama, X):
    m = muat_rf(nama)
    X = np.asarray(X[FITUR] if hasattr(X, "columns") else X, dtype=np.float32)
    n = X.shape[0]
    total = np.zeros(n)
    for r in m["akar"]:
        idx = np.full(n, r, dtype=np.int64)
        while True:
            f = m["fitur"][idx]
            ii = np.where(f >= 0)[0]
            if ii.size == 0:
                break
            x = X[ii, f[ii]]
            idx[ii] = np.where(x <= m["ambang"][idx[ii]], m["kiri"][idx[ii]], m["kanan"][idx[ii]])
        total += m["nilai"][idx]
    return total / len(m["akar"])


@st.cache_data
def muat_data():
    # Data historis 2022-2024 (ada AHH aktual) dan 2025 (belum ada AHH aktual)
    hist = pd.read_csv(DATA / "dataset_ahh_preprocessed.csv")
    hist["Jenis"] = np.where(hist["Tahun"] <= 2023, "Latih", "Uji")
    hist["Model_Dipakai"] = "uji"

    d25 = pd.read_csv(DATA / "dataset_indikator_2025.csv")
    d25["AHH"] = np.nan
    d25["Jenis"] = "Estimasi"
    d25["Model_Dipakai"] = "final"

    kolom = ["Kabupaten_Kota", "Provinsi", "Tahun", "Jenis", "Model_Dipakai"] + FITUR + ["AHH"]
    df = pd.concat([hist[kolom], d25[kolom]], ignore_index=True)
    return df.rename(columns={"AHH": "AHH_Aktual"})


@st.cache_data
def muat_hasil():
    # Prediksi tiap baris: model uji untuk 2022-2024, model final untuk 2025
    df = muat_data().copy()
    df["AHH_Prediksi"] = np.nan
    for nama in ("uji", "final"):
        m = df["Model_Dipakai"] == nama
        if m.any():
            df.loc[m, "AHH_Prediksi"] = muat_model(nama).predict(df.loc[m, FITUR])
    df["Selisih"] = df["AHH_Prediksi"] - df["AHH_Aktual"]   # prediksi dikurangi aktual
    df["AHH_Prediksi_RF"] = np.nan
    if rf_tersedia():
        for nama in ("uji", "final"):
            m = df["Model_Dipakai"] == nama
            if m.any():
                df.loc[m, "AHH_Prediksi_RF"] = prediksi_rf(nama, df.loc[m, FITUR])
    df["Selisih_RF"] = df["AHH_Prediksi_RF"] - df["AHH_Aktual"]
    return df


def model_untuk_tahun(tahun):
    # Konsisten dengan seluruh aplikasi: 2022-2024 memakai model uji, 2025 memakai model final
    return "final" if int(tahun) >= 2025 else "uji"


def prediksi_manual(nilai, tahun=2025):
    x = pd.DataFrame([nilai])[FITUR].astype(float)
    return float(muat_model(model_untuk_tahun(tahun)).predict(x)[0])


def cek_rentang(nilai):
    # Daftar nilai di luar rentang data latih: (fitur, nilai, min, max)
    rentang = muat_config()["rentang_fitur"]
    pesan = []
    for f in FITUR:
        if nilai.get(f) is None:
            continue
        lo, hi = rentang[f]["min"], rentang[f]["max"]
        v = float(nilai[f])
        if not (lo <= v <= hi):
            pesan.append((f, v, lo, hi))
    return pesan


def hitung_metrik(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    mape = float(np.mean(np.abs(y_true - y_pred) / np.abs(y_true)) * 100)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}
