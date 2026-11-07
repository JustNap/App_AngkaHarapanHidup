import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.konstanta import CATATAN_SERI_AHH, FITUR, IKON_INDIKATOR as IKON, INDIKATOR, NAMA_PENDEK, WARNA
from utils.muat import muat_data


HIJAU = WARNA["xgb"]

df = muat_data()

st.title("Prediksi Angka Harapan Hidup (AHH) Kabupaten/Kota")
st.caption("Penelitian skripsi | XGBoost dan SHAP | Data BPS 2022 sampai 2025")

st.write(
    "Aplikasi ini memprediksi **Angka Harapan Hidup (AHH) kabupaten/kota di Indonesia** dari tujuh indikator "
    "pendidikan, ekonomi, dan kesejahteraan yang bersumber dari Badan Pusat Statistik (BPS), memakai algoritma "
    "**Extreme Gradient Boosting (XGBoost)**. Setiap hasil dilengkapi penjelasan **SHAP** yang menunjukkan indikator "
    "mana yang mendorong prediksi naik atau turun, serta evaluasi kinerja model terhadap pembanding Random Forest."
)

st.subheader("Cakupan data")
k = st.columns(4)
k[0].metric("Kabupaten/kota", f"{df['Kabupaten_Kota'].nunique()}")
k[1].metric("Provinsi", f"{df['Provinsi'].nunique()}")
k[2].metric("Indikator prediktor", f"{len(FITUR)}")
k[3].metric("Periode data", f"{int(df['Tahun'].min())} sampai {int(df['Tahun'].max())}")

t1, t2, t3 = st.columns(3)
t1.info("**2022 sampai 2023**\n\nData latih model")
t2.success("**2024**\n\nData uji (dibandingkan dengan AHH aktual BPS)")
t3.warning("**2025**\n\nEstimasi (AHH aktual kabupaten/kota belum terbit)")

jumlah = df.drop_duplicates("Kabupaten_Kota").groupby("Provinsi").size().sort_values()
fig = go.Figure(go.Bar(y=jumlah.index, x=jumlah.values, orientation="h", marker_color=HIJAU))
fig.update_layout(
    height=max(420, 18 * len(jumlah) + 80), margin=dict(l=10, r=10, t=10, b=10),
    xaxis=dict(title="Jumlah kabupaten/kota"), yaxis=dict(title="", dtick=1),
)
with st.expander("Jumlah kabupaten/kota per provinsi dalam data"):
    st.plotly_chart(fig, width="stretch")
    st.caption("Grafik ini hanya menunjukkan cakupan wilayah data, bukan hasil prediksi.")


st.subheader("Alur penelitian")
st.graphviz_chart(
    """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12,
        color="#0F766E", fillcolor="#F0FDFA", fontcolor="#0F172A", margin="0.2,0.12"];
  edge [color="#64748B"];
  A [label="7 indikator BPS\\n(pendidikan, ekonomi,\\nkesejahteraan)"];
  B [label="Latih model XGBoost\\n(data 2022-2023)"];
  C [label="Uji pada 2024\\nvs AHH aktual BPS"];
  D [label="Latih ulang 2022-2024\\nestimasi AHH 2025"];
  E [label="SHAP:\\nindikator pendorong\\nhasil"];
  A -> B -> C -> D -> E;
}
"""
)


st.subheader("Tujuh indikator yang digunakan")
kolom_ind = st.columns(len(FITUR))
for c, f in zip(kolom_ind, FITUR):
    with c.container(border=True):
        st.markdown(f"## {IKON[f]}")
        st.markdown(f"**{NAMA_PENDEK[f]}**")
        st.caption(f"{INDIKATOR[f]['kelompok']} | {INDIKATOR[f]['satuan']}")

with st.expander("Penjelasan tiap indikator"):
    st.dataframe(
        pd.DataFrame([{"Indikator": INDIKATOR[f]["nama"], "Satuan": INDIKATOR[f]["satuan"], "Keterangan": INDIKATOR[f]["keterangan"]} for f in FITUR]),
        hide_index=True, width="stretch",
    )


st.subheader("Mulai menggunakan")
langkah = [
    ("halaman/pilih_wilayah.py", "1. Input Data", "Isi manual atau unggah CSV"),
    ("halaman/prediksi.py", "2. Prediksi", "Lihat hasil dan pembanding"),
    ("halaman/explainable_ai.py", "3. Explainable AI", "Pahami indikator pendorong"),
    ("halaman/hasil_prediksi.py", "Jelajahi hasil", "Tabel, grafik, dan peta 2022-2025"),
]
for c, (halaman, judul, ket) in zip(st.columns(4), langkah):
    with c.container(border=True):
        st.markdown(f"**{judul}**")
        st.caption(ket)
        st.page_link(halaman, label="Buka")

st.page_link("halaman/tentang.py", label="Tentang aplikasi ini")

with st.expander("Hal yang perlu diketahui"):
    st.markdown(
        "Model mempelajari pola antarwilayah dari tujuh indikator, sehingga hasilnya bukan pengganti data resmi BPS "
        "dan bukan hubungan sebab-akibat.\n\n" + CATATAN_SERI_AHH
    )
