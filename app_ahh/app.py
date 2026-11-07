import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from utils.muat import berkas_hilang

st.set_page_config(page_title="Prediksi AHH Kabupaten/Kota", layout="wide")

hilang = berkas_hilang()
if hilang:
    st.error("Berkas berikut belum ada di folder aplikasi:")
    for b in hilang:
        st.write(f"- `{b}`")
    st.info("Salin berkas hasil File 1 dan File 2 ke folder `data/` dan `models/`. Lihat README.")
    st.stop()

halaman = [
    st.Page("halaman/beranda.py", title="Beranda", default=True),
    st.Page("halaman/pilih_wilayah.py", title="Input Data"),
    st.Page("halaman/prediksi.py", title="Prediksi"),
    st.Page("halaman/hasil_prediksi.py", title="Hasil Prediksi"),
    st.Page("halaman/explainable_ai.py", title="Explainable AI"),
    st.Page("halaman/evaluasi_model.py", title="Evaluasi Model"),
    st.Page("halaman/unduh_hasil.py", title="Unduh Hasil"),
    st.Page("halaman/petunjuk.py", title="Petunjuk Penggunaan"),
    st.Page("halaman/tentang.py", title="Tentang"),
]
pg = st.navigation(halaman)

with st.sidebar:
    st.divider()
    st.caption("Sumber data: Badan Pusat Statistik (BPS), 2022 sampai 2025.")
    st.caption("Model: XGBoost.")

pg.run()
