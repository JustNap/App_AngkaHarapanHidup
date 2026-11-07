import streamlit as st

from utils.konstanta import FITUR, INDIKATOR, CATATAN_SERI_AHH
from utils.muat import muat_config, muat_data


df = muat_data()
config = muat_config()

st.title("Tentang Aplikasi")
st.write(
    "Aplikasi web untuk memprediksi Angka Harapan Hidup (AHH) kabupaten/kota di Indonesia dan menjelaskan hasilnya "
    "dengan Explainable AI. Aplikasi ini dikembangkan sebagai bagian dari penelitian skripsi."
)


st.subheader("Deskripsi")
st.write(
    "Aplikasi menjalankan model **XGBoost** yang mempelajari hubungan tujuh indikator pendidikan, ekonomi, dan "
    "kesejahteraan dengan AHH pada tingkat kabupaten/kota. Hasil prediksi disajikan dalam tabel, grafik, dan peta, "
    "dilengkapi interpretasi **SHAP** serta evaluasi kinerja model (MAE, RMSE, dan R²) yang dibandingkan dengan "
    "baseline Random Forest."
)


st.subheader("Latar belakang")
st.write(
    "AHH menggambarkan rata-rata tahun hidup yang masih akan dijalani penduduk berdasarkan kondisi kematian yang "
    "berlaku, sehingga menjadi salah satu indikator kesehatan dan umur panjang. Capaian nasional terus meningkat, "
    "tetapi kondisi tiap daerah berbeda, sehingga kajian pada tingkat kabupaten/kota diperlukan agar karakteristik "
    "wilayah dapat dianalisis lebih rinci."
)
st.write(
    "AHH juga berkaitan dengan kondisi sosial ekonomi. Penelitian ini memakai tujuh indikator BPS yang saling "
    "melengkapi: Harapan Lama Sekolah dan Rata-rata Lama Sekolah (pendidikan), pengeluaran per kapita disesuaikan dan "
    "PDRB (ekonomi), persentase penduduk miskin dan prevalensi ketidakcukupan konsumsi pangan (kesejahteraan), serta "
    "Tingkat Partisipasi Angkatan Kerja (ketenagakerjaan). Karena model berbasis ensemble pohon sulit dibaca secara "
    "langsung, SHAP dipakai agar pengguna dapat melihat kontribusi tiap indikator pada hasil prediksi."
)


st.subheader("Tujuan")
st.markdown(
    "1. Menerapkan XGBoost untuk memprediksi AHH kabupaten/kota berdasarkan tujuh indikator.\n"
    "2. Menyajikan hasil prediksi dan interpretasi SHAP melalui aplikasi web interaktif.\n"
    "3. Menjelaskan kontribusi tiap indikator terhadap hasil prediksi, baik secara keseluruhan maupun pada wilayah tertentu.\n"
    "4. Mengevaluasi kinerja model dengan MAE, RMSE, dan R², serta membandingkannya dengan model baseline."
)


st.subheader("Manfaat")
m1, m2, m3 = st.columns(3)
with m1.container(border=True):
    st.markdown("**Pemerintah daerah dan instansi terkait**")
    st.caption("Bahan pendukung analisis kondisi AHH dan perencanaan pembangunan daerah.")
with m2.container(border=True):
    st.markdown("**Peneliti, akademisi, dan mahasiswa**")
    st.caption("Contoh penerapan XGBoost dan SHAP pada data kabupaten/kota dalam bentuk aplikasi web.")
with m3.container(border=True):
    st.markdown("**Masyarakat umum dan penggiat data**")
    st.caption("Sarana informasi, bukan pengganti data resmi BPS.")


st.subheader("Data dan metode")
st.markdown(
    f"- **Sumber data:** Badan Pusat Statistik (BPS), {df['Kabupaten_Kota'].nunique()} kabupaten/kota di "
    f"{df['Provinsi'].nunique()} provinsi.\n"
    "- **Variabel target:** AHH kabupaten/kota 2022 sampai 2024. Untuk 2025, tujuh indikator tersedia tetapi AHH aktual belum terbit.\n"
    f"- **Variabel prediktor:** {', '.join(INDIKATOR[f]['nama'] for f in FITUR)}.\n"
    "- **Pembagian data:** berdasarkan tahun. Latih 2022 sampai 2023, uji 2024, lalu model dilatih ulang dengan 2022 sampai 2024 untuk estimasi 2025.\n"
    "- **Model:** XGBoost, dengan Random Forest sebagai pembanding (baseline).\n"
    "- **Interpretasi:** SHAP (TreeExplainer): ringkasan global, dependence plot, serta waterfall dan force plot per wilayah.\n"
    "- **Evaluasi:** MAE, RMSE, dan R² pada data uji 2024.\n"
    "- **Pengembangan:** model waterfall; Python dan Streamlit."
)


st.subheader("Batasan penggunaan")
st.markdown(
    "- Hasil untuk 2025 adalah **estimasi model**, bukan angka resmi BPS, dan belum dapat diuji karena AHH aktualnya belum terbit.\n"
    "- SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat. Indikator yang saling berkorelasi, misalnya HLS dan RLS, "
    "membagi kontribusi satu sama lain.\n"
    "- Model berbasis pohon tidak dapat mengekstrapolasi di luar rentang data latih.\n"
    f"- {CATATAN_SERI_AHH}"
)


