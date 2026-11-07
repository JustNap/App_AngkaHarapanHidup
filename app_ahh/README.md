# Aplikasi Prediksi Angka Harapan Hidup (AHH) Kabupaten/Kota

Aplikasi Streamlit untuk skripsi. Halaman: Beranda, Input Data (input manual dan unggah CSV), Prediksi, Hasil Prediksi
(data tersedia, hasil input, peta), Explainable AI (SHAP), Evaluasi Model, Unduh Hasil (Excel, PNG, PDF), Petunjuk Penggunaan, dan Tentang.

## Struktur folder

```
app_ahh/
  app.py                  # titik masuk aplikasi dan menu
  requirements.txt
  PETUNJUK_PETA.md        # cara menyiapkan berkas peta
  .streamlit/config.toml  # tema
  halaman/                # satu berkas per halaman
  utils/                  # data, model, SHAP, unggahan, unduhan, peta
  skrip/                  # skrip penyiap GeoJSON peta
  contoh/                 # dua CSV contoh untuk fitur unggah
  data/                   # data hasil File 1 dan File 2
  models/                 # model hasil File 2
```

## Berkas yang harus dimasukkan

| Folder | Berkas | Asal |
|---|---|---|
| `data/` | `dataset_ahh_preprocessed.csv`, `dataset_indikator_2025.csv` | File 1 |
| `data/` | `prediksi_aplikasi.csv`, `hasil_evaluasi_model.csv` | File 2 |
| `models/` | `model_xgboost_ahh_uji.json`, `model_xgboost_ahh_final.json` | File 2 |
| `models/` | `model_rf_ahh_uji.npz`, `model_rf_ahh_final.npz` | File 2 |
| `models/` | `model_config.json` | File 2 |
| `data/` | `kabupaten_kota_indonesia.geojson` (opsional, untuk peta) | Lihat `PETUNJUK_PETA.md` |

Folder ini sudah berisi hasil percobaan saya, kecuali berkas peta. **Timpa** berkas-berkas di atas dengan hasil dari Colab Anda.

Bila berkas Random Forest belum ada, aplikasi tetap berjalan tanpa perbandingan baseline. Bila berkas peta belum ada, tab peta
menampilkan pesan petunjuk.

## Menjalankan secara lokal

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501.

## Catatan

- Model XGBoost dimuat dari format JSON dan Random Forest dari format `.npz`. Keduanya tidak bergantung pada versi pustaka.
- Nilai SHAP dihitung dengan TreeSHAP bawaan XGBoost (tanpa pustaka tambahan) dan sudah dicocokkan dengan File 3.
- Tahun 2022-2023 ditampilkan sebagai data latih, 2024 sebagai hasil uji, dan 2025 ke atas sebagai estimasi.
- Hasil input dan unggahan tersimpan selama sesi aplikasi berjalan saja.

## Contoh file unggahan

| File | Isi | Gunanya |
|---|---|---|
| `contoh/contoh_unggah_2025.csv` | 514 wilayah, indikator 2025 | Memprediksi 2025 dari file unggahan |
| `contoh/contoh_unggah_2024_dengan_aktual.csv` | 514 wilayah, indikator 2024 dan `AHH_Aktual` | Menguji akurasi (MAE, RMSE, R²) pada data unggahan |

## Istilah baku dan komponen tampilan (revisi)

Semua istilah dan komponen tampilan yang dipakai berulang dipusatkan agar penulisan konsisten:

- `utils/konstanta.py`: `NILAI_DASAR`, `DEF_NILAI_DASAR`, `RUMUS_SHAP`, palet `WARNA`, `IKON_INDIKATOR`, dan `label_hasil(tahun)`.
- `utils/tampil.py`: `banner_status(tahun, ada_aktual)` (status hasil), `penjelasan_grafik(apa, cara_baca, poin)` (penjelasan di bawah grafik), dan `rapikan(fig)` (tata letak grafik seragam).

Aturan istilah: "prediksi" untuk keluaran model, "estimasi" hanya untuk hasil yang belum punya AHH aktual (2025 ke atas), "galat" untuk prediksi dikurangi AHH aktual, dan "nilai dasar (base value)" untuk titik awal SHAP. Rincian perubahan ada pada `CATATAN_PERBAIKAN.md`.
