import streamlit as st

from utils.konstanta import CATATAN_SERI_AHH, DEF_NILAI_DASAR
from utils.muat import muat_config

config = muat_config()
mae_uji = config["metrik_uji_2024"]["MAE"]

st.title("Petunjuk Penggunaan")
st.write("Panduan singkat menggunakan aplikasi, dari memasukkan data sampai mengunduh hasil.")

st.subheader("Gambaran singkat")
st.write(
    "Aplikasi memprediksi Angka Harapan Hidup (AHH) kabupaten/kota dari tujuh indikator memakai model XGBoost. "
    "Data tahun 2022 sampai 2025 sudah tersedia di sistem. Pengguna dapat menjalankan model pada data baru melalui "
    "input manual atau unggah CSV."
)

st.subheader("Alur penggunaan")
st.markdown(
    "1. **Ingin melihat hasil yang sudah ada?** Buka **Hasil Prediksi**, tab *Data tersedia*. Pilih tahun dan provinsi.\n"
    "2. **Ingin memprediksi data baru?** Buka **Input Data**. Isi satu wilayah secara manual atau unggah file CSV berisi banyak wilayah.\n"
    "3. Setelah menekan *Hitung prediksi* atau *Jalankan prediksi*, halaman **Prediksi** menampilkan hasilnya.\n"
    "4. Buka **Explainable AI** untuk melihat indikator yang paling memengaruhi prediksi.\n"
    "5. Buka **Evaluasi Model** untuk melihat kinerja model.\n"
    "6. Buka **Unduh Hasil** untuk menyimpan hasil sebagai Excel, PNG, atau PDF."
)

with st.expander("Input Data: input manual"):
    st.markdown(
        "- Pilih provinsi, kabupaten/kota, dan tahun. Untuk wilayah yang belum ada di daftar, centang *Wilayah tidak ada dalam daftar* lalu ketik namanya.\n"
        "- Isi ketujuh indikator satu per satu. Setiap kolom menampilkan rentang data latih sebagai petunjuk.\n"
        "- Tombol *Isi otomatis dari data* mengisi kolom dengan nilai dataset (khusus 2022 sampai 2025), berguna untuk latihan. Angka dapat diubah.\n"
        "- AHH aktual bersifat opsional. Bila diisi, aplikasi menghitung galat prediksi (prediksi dikurangi aktual).\n"
        "- Tombol *Hitung prediksi* aktif setelah nama wilayah dan ketujuh indikator terisi."
    )

with st.expander("Input Data: unggah CSV"):
    st.markdown(
        "- Unduh **templat CSV** pada halaman Input Data, lalu ganti isinya dengan data Anda.\n"
        "- Kolom wajib: `Kabupaten_Kota`, `Tahun`, dan ketujuh indikator. Kolom opsional: `Provinsi` dan `AHH_Aktual`.\n"
        "- Gunakan titik sebagai pemisah desimal dan jangan memakai pemisah ribuan.\n"
        "- Aplikasi memeriksa kolom, nilai kosong, angka negatif, tahun, dan baris ganda, lalu menampilkan pesan yang jelas.\n"
        "- Nilai di luar rentang data latih tidak menghalangi proses, tetapi diberi peringatan.\n"
        "- Setelah file valid dan pratinjau tampil, tekan *Jalankan prediksi*."
    )

with st.expander("Membaca hasil prediksi"):
    st.markdown(
        "- **AHH prediksi** adalah keluaran model dalam tahun. Untuk 2025 ke atas, yang AHH aktualnya belum terbit, hasilnya disebut **estimasi**.\n"
        "- **Galat** adalah prediksi dikurangi aktual. Nilai positif berarti prediksi lebih tinggi dari aktual. Galat hanya ada bila AHH aktual tersedia.\n"
        "- **Peringkat** (misalnya *lebih tinggi daripada 95% kabupaten/kota*) adalah perbandingan antarwilayah, bukan persentase kenaikan.\n"
        "- **Jenis data:** 2022 dan 2023 adalah data latih, 2024 adalah hasil uji, 2025 ke atas adalah estimasi.\n"
        f"- Estimasi 2025 ke atas bukan angka resmi dan belum dapat diuji karena AHH aktualnya belum ada. Rata-rata galat model pada data uji 2024 sekitar {mae_uji:.2f} tahun per kabupaten/kota."
    )

with st.expander("Perbandingan XGBoost dan Random Forest (baseline)"):
    st.markdown(
        "- Setiap hasil prediksi ditampilkan untuk **dua model**: XGBoost (model utama) dan Random Forest (baseline).\n"
        "- Pada **satu wilayah** dengan AHH aktual, aplikasi menampilkan galat absolut dan galat persentase kedua model, "
        "beserta model yang lebih dekat. Untuk satu wilayah, MAE dan RMSE sama dengan galat absolut, dan R² tidak dapat dihitung.\n"
        "- Pada **banyak wilayah**, aplikasi menampilkan MAE, RMSE, R², dan MAPE kedua model berdampingan.\n"
        "- **Evaluasi wilayah pilihan** memungkinkan Anda memilih sendiri satu atau beberapa wilayah untuk dihitung metriknya.\n"
        "- Penjelasan SHAP hanya tersedia untuk XGBoost."
    )

with st.expander("Peta sebaran"):
    st.markdown(
        "- Buka **Hasil Prediksi**, tab *Data tersedia*, lalu sub-tab **Peta**.\n"
        "- Pilih yang ditampilkan: AHH prediksi (XGBoost atau Random Forest), AHH aktual, galat, atau salah satu indikator.\n"
        "- Pilih provinsi pada filter untuk memperbesar tampilan, lalu arahkan kursor untuk melihat nilai tiap wilayah.\n"
        "- Peta membutuhkan berkas `data/kabupaten_kota_indonesia.geojson` (lihat `PETUNJUK_PETA.md`)."
    )

with st.expander("Membaca penjelasan SHAP"):
    st.markdown(
        f"- {DEF_NILAI_DASAR}\n"
        "- **Kontribusi SHAP** menunjukkan seberapa jauh sebuah indikator menaikkan (merah) atau menurunkan (biru) prediksi dari nilai dasar.\n"
        "- **Prediksi = nilai dasar + jumlah kontribusi tujuh indikator.**\n"
        "- **Summary plot** memperlihatkan pengaruh indikator pada banyak wilayah. **Force plot** dan **waterfall** menjelaskan satu wilayah.\n"
        "- SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat."
    )

with st.expander("Membaca evaluasi model"):
    st.markdown(
        "- **MAE:** rata-rata selisih absolut prediksi dan aktual (tahun). Semakin kecil semakin baik.\n"
        "- **RMSE:** seperti MAE tetapi lebih peka terhadap galat besar.\n"
        "- **R²:** proporsi variasi AHH antarwilayah yang dijelaskan model. Semakin mendekati 1 semakin baik.\n"
        "- Model dievaluasi pada 2024 yang tidak dipakai saat pelatihan, dan dibandingkan dengan baseline Random Forest."
    )

with st.expander("Unduh Hasil"):
    st.markdown(
        "- **Excel:** tabel lengkap, nilai SHAP, ringkasan, rata-rata per provinsi, pentingnya indikator, dan catatan.\n"
        "- **PNG:** satu grafik per unduhan dengan resolusi tinggi.\n"
        "- **PDF:** laporan ringkas berisi bagian yang dipilih.\n"
        "- Tekan tombol *Siapkan* terlebih dahulu, lalu tombol unduh muncul. Bila pilihan data berubah, siapkan ulang berkas."
    )

st.subheader("Batasan yang perlu diketahui")
st.markdown(
    "- Model hanya memakai ketujuh indikator. Wilayah dan tahun pada input hanya menjadi label dan pembanding.\n"
    "- Model dilatih dengan data 2022 sampai 2024. Nilai indikator di luar rentang data latih tidak dapat diekstrapolasi, sehingga hasilnya perlu ditafsirkan hati-hati.\n"
    "- Perubahan kecil pada satu indikator dapat menghasilkan perubahan prediksi yang sangat kecil. Aplikasi ini bukan simulator dampak kebijakan.\n"
    f"- {CATATAN_SERI_AHH}\n"
    "- Hasil input tersimpan hanya selama sesi aplikasi berjalan. Unduh hasil bila ingin menyimpannya."
)
