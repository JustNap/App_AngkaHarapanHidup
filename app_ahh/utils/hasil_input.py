# Logika untuk data baru: validasi unggahan CSV, perhitungan prediksi, dan penyimpanan hasil selama sesi.
import io
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from utils.konstanta import FITUR, INDIKATOR
from utils.muat import muat_config, muat_model, model_untuk_tahun, prediksi_rf, rf_tersedia

WAJIB = ["Kabupaten_Kota", "Tahun"] + FITUR
MAKS_BARIS = 5000

KOLOM_HASIL = (
    ["ID", "Waktu", "Sumber", "Kabupaten_Kota", "Provinsi", "Tahun"]
    + FITUR
    + ["AHH_Aktual", "AHH_Prediksi", "AHH_Prediksi_RF", "Selisih", "Selisih_RF", "Model_Dipakai", "Di_Luar_Rentang", "Catatan_Rentang"]
)


def _kunci(teks):
    return re.sub(r"[^a-z0-9]", "", str(teks).lower())


# Nama kolom yang dikenali (tidak peka huruf besar/kecil dan tanda baca)
ALIAS = {
    "kabupatenkota": "Kabupaten_Kota",
    "kabkota": "Kabupaten_Kota",
    "wilayah": "Kabupaten_Kota",
    "tahun": "Tahun",
    "provinsi": "Provinsi",
    "ahh": "AHH_Aktual",
    "ahhaktual": "AHH_Aktual",
}
for _f in FITUR:
    ALIAS[_kunci(_f)] = _f


# ---------------------------------------------------------------- Templat dan pembacaan
def templat_csv(contoh):
    # contoh: DataFrame berisi beberapa baris contoh dengan kolom WAJIB + Provinsi + AHH_Aktual
    kolom = ["Kabupaten_Kota", "Provinsi", "Tahun"] + FITUR + ["AHH_Aktual"]
    return contoh[kolom].to_csv(index=False).encode("utf-8")


def baca_csv(berkas):
    mentah = berkas.getvalue()
    try:
        teks = mentah.decode("utf-8-sig")
    except UnicodeDecodeError:
        teks = mentah.decode("latin-1")
    return pd.read_csv(io.StringIO(teks), sep=None, engine="python", dtype=str)


def _ke_angka(seri):
    s = seri.astype(str).str.strip()
    s = s.str.replace(r"^(-?\d+),(\d+)$", r"\1.\2", regex=True)      # koma desimal menjadi titik
    s = s.where(~s.str.lower().isin(["", "nan", "none", "null", "-"]), None)
    return pd.to_numeric(s, errors="coerce")


def _baris(idx, batas=8):
    nomor = [int(i) + 2 for i in idx]                                   # +2: baris judul dan awal 1
    teks = ", ".join(str(n) for n in nomor[:batas])
    return teks + (f", dan {len(nomor) - batas} baris lain" if len(nomor) > batas else "")


# ---------------------------------------------------------------- Validasi
def validasi_unggahan(df_mentah):
    # Mengembalikan (DataFrame bersih atau None, daftar galat, daftar peringatan)
    galat, peringatan = [], []
    df = df_mentah.copy()
    df.columns = [str(c).strip() for c in df.columns]

    peta, dipakai = {}, set()
    for c in df.columns:
        baku = ALIAS.get(_kunci(c))
        if baku and baku not in dipakai:
            peta[c] = baku
            dipakai.add(baku)
    diabaikan = [c for c in df.columns if c not in peta]
    if diabaikan:
        peringatan.append("Kolom berikut tidak dikenali dan diabaikan: " + ", ".join(diabaikan) + ".")
    df = df[list(peta.keys())].rename(columns=peta)

    kurang = [c for c in WAJIB if c not in df.columns]
    if kurang:
        galat.append("Kolom wajib belum ada: " + ", ".join(kurang) + ". Gunakan templat CSV agar nama kolom sesuai.")
        return None, galat, peringatan
    if df.empty:
        return None, ["File tidak berisi baris data."], peringatan
    if len(df) > MAKS_BARIS:
        return None, [f"Jumlah baris ({len(df)}) melebihi batas {MAKS_BARIS} baris."], peringatan

    # Nama wilayah
    nama = df["Kabupaten_Kota"].astype(str).str.strip()
    kosong = df["Kabupaten_Kota"].isna() | (nama == "") | (nama.str.lower() == "nan")
    if kosong.any():
        galat.append(f"Nama kabupaten/kota kosong pada baris {_baris(df.index[kosong])}.")
    df["Kabupaten_Kota"] = nama

    # Tahun
    tahun = _ke_angka(df["Tahun"])
    salah = tahun.isna() | (tahun % 1 != 0) | (tahun < 1990) | (tahun > 2100)
    if salah.any():
        galat.append(f"Tahun tidak valid (harus bilangan bulat) pada baris {_baris(df.index[salah])}.")
    else:
        df["Tahun"] = tahun.astype(int)
        di_luar = df["Tahun"] < 2022
        if di_luar.any():
            peringatan.append("Ada tahun sebelum 2022. Model dilatih dengan data 2022 sampai 2024.")
        if (df["Tahun"] > 2025).any():
            peringatan.append(
                "Ada tahun setelah 2025. Model dilatih dengan data 2022 sampai 2024, sehingga nilai indikator yang "
                "melampaui rentang data latih tidak dapat diekstrapolasi dan hasilnya perlu ditafsirkan hati-hati."
            )

    # Indikator
    for f in FITUR:
        mentah = df[f]
        angka = _ke_angka(mentah)
        ada_isi = mentah.notna() & (mentah.astype(str).str.strip() != "")
        tidak_terbaca = angka.isna() & ada_isi & ~mentah.astype(str).str.strip().str.lower().isin(["nan", "none", "null", "-"])
        kosong_nilai = angka.isna() & ~tidak_terbaca
        nama_f = INDIKATOR[f]["nama"]
        if tidak_terbaca.any():
            galat.append(f"{nama_f}: nilai bukan angka pada baris {_baris(df.index[tidak_terbaca])}. Gunakan titik sebagai pemisah desimal.")
        if kosong_nilai.any():
            galat.append(f"{nama_f}: nilai kosong pada baris {_baris(df.index[kosong_nilai])}.")
        negatif = angka < 0
        if negatif.any():
            galat.append(f"{nama_f}: nilai negatif pada baris {_baris(df.index[negatif])}.")
        df[f] = angka

    # AHH aktual (opsional)
    if "AHH_Aktual" in df.columns:
        mentah = df["AHH_Aktual"]
        angka = _ke_angka(mentah)
        ada_isi = mentah.notna() & (mentah.astype(str).str.strip() != "") & ~mentah.astype(str).str.strip().str.lower().isin(["nan", "none", "null", "-"])
        tidak_terbaca = angka.isna() & ada_isi
        if tidak_terbaca.any():
            galat.append(f"AHH_Aktual bukan angka pada baris {_baris(df.index[tidak_terbaca])}.")
        wajar = angka.dropna()
        if ((wajar <= 0) | (wajar > 120)).any():
            galat.append("AHH_Aktual harus berada di antara 0 dan 120 tahun.")
        if angka.isna().all():
            df["AHH_Aktual"] = np.nan
        else:
            if angka.isna().any():
                peringatan.append("Sebagian AHH_Aktual kosong. Perbandingan hanya dihitung untuk baris yang terisi.")
            df["AHH_Aktual"] = angka
    else:
        df["AHH_Aktual"] = np.nan

    # Provinsi (opsional)
    if "Provinsi" not in df.columns:
        df["Provinsi"] = "(tidak diisi)"
    else:
        df["Provinsi"] = df["Provinsi"].fillna("(tidak diisi)").astype(str).str.strip().replace("", "(tidak diisi)")

    # Duplikat
    if "Tahun" in df.columns and df["Tahun"].dtype != object:
        dup = df.duplicated(["Kabupaten_Kota", "Tahun"], keep=False)
        if dup.any():
            galat.append(f"Ada baris ganda (kabupaten/kota dan tahun sama) pada baris {_baris(df.index[dup])}.")

    if galat:
        return None, galat, peringatan

    # Peringatan rentang
    rentang = muat_config()["rentang_fitur"]
    for f in FITUR:
        lo, hi = rentang[f]["min"], rentang[f]["max"]
        luar = (df[f] < lo) | (df[f] > hi)
        if luar.any():
            peringatan.append(
                f"{INDIKATOR[f]['nama']}: {int(luar.sum())} baris di luar rentang data latih ({lo:g} sampai {hi:g})."
            )

    kolom = ["Kabupaten_Kota", "Provinsi", "Tahun"] + FITUR + ["AHH_Aktual"]
    return df[kolom].reset_index(drop=True), galat, peringatan


# ---------------------------------------------------------------- Perhitungan
def hitung_hasil(df, sumber):
    out = df.copy()
    out["Tahun"] = out["Tahun"].astype(int)
    out["Model_Dipakai"] = [model_untuk_tahun(t) for t in out["Tahun"]]
    out["AHH_Prediksi"] = np.nan
    for nama in ("uji", "final"):
        m = (out["Model_Dipakai"] == nama).values
        if m.any():
            out.loc[m, "AHH_Prediksi"] = muat_model(nama).predict(out.loc[m, FITUR].astype(float))
    if "AHH_Aktual" not in out.columns:
        out["AHH_Aktual"] = np.nan
    out["Selisih"] = out["AHH_Prediksi"] - out["AHH_Aktual"]
    out["AHH_Prediksi_RF"] = np.nan
    if rf_tersedia():
        for nama in ("uji", "final"):
            m = (out["Model_Dipakai"] == nama).values
            if m.any():
                out.loc[m, "AHH_Prediksi_RF"] = prediksi_rf(nama, out.loc[m, FITUR].astype(float))
    out["Selisih_RF"] = out["AHH_Prediksi_RF"] - out["AHH_Aktual"]

    rentang = muat_config()["rentang_fitur"]
    catatan = []
    for _, r in out.iterrows():
        luar = [
            INDIKATOR[f]["nama"]
            for f in FITUR
            if not (rentang[f]["min"] <= float(r[f]) <= rentang[f]["max"])
        ]
        catatan.append(", ".join(luar))
    out["Catatan_Rentang"] = catatan
    out["Di_Luar_Rentang"] = [c != "" for c in catatan]
    out["Sumber"] = sumber
    out["Waktu"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return out


# ---------------------------------------------------------------- Penyimpanan sesi
def ambil_hasil_input():
    h = st.session_state.get("hasil_input")
    if h is None:
        return pd.DataFrame(columns=KOLOM_HASIL)
    return h


def simpan_hasil(df_hasil, mode):
    ada = ambil_hasil_input()
    nomor = int(ada["ID"].max()) + 1 if len(ada) else 1
    baru = df_hasil.copy()
    baru["ID"] = range(nomor, nomor + len(baru))
    baru = baru[KOLOM_HASIL]
    st.session_state["hasil_input"] = pd.concat([ada, baru], ignore_index=True) if len(ada) else baru.reset_index(drop=True)
    st.session_state["run_terakhir"] = {"mode": mode, "ids": baru["ID"].tolist()}


def hapus_hasil_input():
    st.session_state.pop("hasil_input", None)
    st.session_state.pop("run_terakhir", None)


def hasil_terakhir():
    run = st.session_state.get("run_terakhir")
    ada = ambil_hasil_input()
    if not run or ada.empty:
        return None, None
    return run["mode"], ada[ada["ID"].isin(run["ids"])].copy()
