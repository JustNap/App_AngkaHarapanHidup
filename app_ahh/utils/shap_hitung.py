# Perhitungan nilai SHAP memakai TreeSHAP bawaan XGBoost (pred_contribs).
# Algoritmanya sama dengan shap.TreeExplainer, dan hasilnya sudah dicocokkan dengan File 3.
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from utils.konstanta import FITUR, NAMA_PENDEK
from utils.muat import muat_data, muat_model, model_untuk_tahun


def hitung_shap(model, X):
    # Mengembalikan (nilai SHAP per fitur, base value) untuk setiap baris X
    booster = model.get_booster()
    dm = xgb.DMatrix(X[FITUR].astype(float).values, feature_names=booster.feature_names)
    kontribusi = booster.predict(dm, pred_contribs=True)      # kolom terakhir = base value
    return kontribusi[:, :-1], kontribusi[:, -1]


def shap_satu(nilai, tahun):
    # SHAP untuk satu input (dataset atau manual). Model mengikuti tahun: 2022-2024 uji, 2025 final.
    nama_model = model_untuk_tahun(tahun)
    model = muat_model(nama_model)
    X = pd.DataFrame([nilai])[FITUR].astype(float)
    sv, base = hitung_shap(model, X)
    pred = float(model.predict(X)[0])
    sv = sv[0]
    base = float(base[0])
    selisih = abs(base + float(sv.sum()) - pred)
    return {"sv": sv, "base": base, "pred": pred, "model": nama_model, "selisih_additivity": selisih}


@st.cache_data
def shap_global():
    # Model final pada seluruh baris (2022-2025): dasar analisis global
    df = muat_data().copy()
    sv, base = hitung_shap(muat_model("final"), df)
    for j, f in enumerate(FITUR):
        df[f"SHAP_{f}"] = sv[:, j]
    df["Base_Value"] = base
    return df


def shap_untuk_df(df):
    # SHAP untuk banyak baris. Model mengikuti kolom Model_Dipakai (uji atau final)
    sv = np.zeros((len(df), len(FITUR)))
    base = np.zeros(len(df))
    for nama in ("uji", "final"):
        m = (df["Model_Dipakai"] == nama).values
        if m.any():
            s_, b_ = hitung_shap(muat_model(nama), df.loc[m, FITUR])
            sv[m] = s_
            base[m] = b_
    return sv, base


@st.cache_data
def importance_global():
    # Pentingnya indikator: model final pada data 2022-2024 (sama dengan File 3)
    sg = shap_global()
    sub = sg[sg["Tahun"] <= 2024]
    imp = pd.DataFrame(
        {"Fitur": FITUR, "Mean_Abs_SHAP": [sub[f"SHAP_{f}"].abs().mean() for f in FITUR]}
    ).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    imp["Persentase"] = imp["Mean_Abs_SHAP"] / imp["Mean_Abs_SHAP"].sum() * 100
    imp["Indikator"] = imp["Fitur"].map(NAMA_PENDEK)
    return imp


def narasi_shap(base, sv, pred, kata="prediksi"):
    naik = [(f, v) for f, v in sorted(zip(FITUR, sv), key=lambda t: -t[1]) if v > 0][:2]
    turun = [(f, v) for f, v in sorted(zip(FITUR, sv), key=lambda t: t[1]) if v < 0][:2]
    arah = "di atas" if pred >= base else "di bawah"
    kalimat = (
        f"{kata.capitalize()} {pred:.2f} tahun berada {abs(pred - base):.2f} tahun {arah} "
        f"nilai dasar (base value) sebesar {base:.2f} tahun. "
    )
    if naik:
        kalimat += "Indikator yang paling menaikkan: " + ", ".join(f"{NAMA_PENDEK[f]} ({v:+.2f})" for f, v in naik) + ". "
    if turun:
        kalimat += "Indikator yang paling menurunkan: " + ", ".join(f"{NAMA_PENDEK[f]} ({v:+.2f})" for f, v in turun) + "."
    return kalimat.strip()
