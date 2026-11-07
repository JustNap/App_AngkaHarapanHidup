# Konstanta dan keterangan yang dipakai di seluruh halaman aplikasi.

FITUR = [
    "HLS",
    "RLS",
    "Pengeluaran_per_Kapita",
    "Persentase_Penduduk_Miskin",
    "TPAK",
    "PDRB",
    "Prevalensi_Ketidakcukupan_Pangan",
]

INDIKATOR = {
    "HLS": {
        "nama": "Harapan Lama Sekolah (HLS)",
        "kelompok": "Pendidikan",
        "satuan": "tahun",
        "step": 0.1,
        "format": "%.2f",
        "keterangan": "Lama sekolah (tahun) yang diharapkan akan dijalani anak pada umur tertentu.",
    },
    "RLS": {
        "nama": "Rata-rata Lama Sekolah (RLS)",
        "kelompok": "Pendidikan",
        "satuan": "tahun",
        "step": 0.1,
        "format": "%.2f",
        "keterangan": "Rata-rata lama sekolah penduduk usia 25 tahun ke atas.",
    },
    "Pengeluaran_per_Kapita": {
        "nama": "Pengeluaran per Kapita Disesuaikan",
        "kelompok": "Ekonomi",
        "satuan": "ribu rupiah/orang/tahun",
        "step": 100.0,
        "format": "%.0f",
        "keterangan": "Rata-rata konsumsi penduduk per tahun yang telah disesuaikan dengan inflasi dan paritas daya beli.",
    },
    "Persentase_Penduduk_Miskin": {
        "nama": "Persentase Penduduk Miskin",
        "kelompok": "Kesejahteraan",
        "satuan": "%",
        "step": 0.1,
        "format": "%.2f",
        "keterangan": "Proporsi penduduk dengan pengeluaran di bawah garis kemiskinan.",
    },
    "TPAK": {
        "nama": "Tingkat Partisipasi Angkatan Kerja (TPAK)",
        "kelompok": "Ketenagakerjaan",
        "satuan": "%",
        "step": 0.1,
        "format": "%.2f",
        "keterangan": "Persentase angkatan kerja terhadap penduduk usia kerja.",
    },
    "PDRB": {
        "nama": "PDRB Atas Dasar Harga Konstan",
        "kelompok": "Ekonomi",
        "satuan": "miliar rupiah",
        "step": 100.0,
        "format": "%.2f",
        "keterangan": "Nilai tambah ekonomi wilayah per tahun (ADHK). Merupakan PDRB total, bukan per kapita.",
    },
    "Prevalensi_Ketidakcukupan_Pangan": {
        "nama": "Prevalensi Ketidakcukupan Konsumsi Pangan",
        "kelompok": "Kesejahteraan",
        "satuan": "%",
        "step": 0.1,
        "format": "%.2f",
        "keterangan": "Proporsi penduduk dengan konsumsi energi makanan di bawah kebutuhan minimum.",
    },
}

# Status tahun pada data
STATUS_TAHUN = {
    2022: "data latih",
    2023: "data latih",
    2024: "hasil uji",
    2025: "estimasi",
}

JENIS_KETERANGAN = {
    "Latih": (
        "Data tahun ini dipakai untuk melatih model, sehingga galat prediksi terhadap AHH aktual "
        "cenderung lebih kecil daripada kemampuan prediksi yang sebenarnya."
    ),
    "Uji": (
        "Model dilatih tanpa data tahun ini. Galat prediksi terhadap AHH aktual menggambarkan "
        "kemampuan prediksi model yang sebenarnya."
    ),
    "Estimasi": (
        "AHH kabupaten/kota untuk tahun ini belum diterbitkan BPS. Nilai yang ditampilkan adalah "
        "estimasi model, bukan angka resmi."
    ),
}

CATATAN_SERI_AHH = (
    "Nilai AHH pada aplikasi mengikuti seri AHH kabupaten/kota (Tabel Dinamis BPS, rata-rata laki-laki "
    "dan perempuan), sehingga tidak sebanding langsung dengan UHH provinsi atau nasional pada publikasi IPM."
)

BERKAS_WAJIB = [
    "data/dataset_ahh_preprocessed.csv",
    "data/dataset_indikator_2025.csv",
    "models/model_config.json",
]

NAMA_PENDEK = {
    "HLS": "HLS",
    "RLS": "RLS",
    "Pengeluaran_per_Kapita": "Pengeluaran per kapita",
    "Persentase_Penduduk_Miskin": "Penduduk miskin (%)",
    "TPAK": "TPAK",
    "PDRB": "PDRB",
    "Prevalensi_Ketidakcukupan_Pangan": "Ketidakcukupan pangan (%)",
}


# ----------------------------------------------------------------------------
# ISTILAH BAKU (dipakai di semua halaman agar penulisan konsisten)
#   - "Prediksi"  : keluaran model secara umum (nama menu, proses, kolom, grafik).
#   - "Estimasi"  : label status untuk hasil yang BELUM punya AHH aktual (2025 ke atas).
#   - "Galat"     : prediksi dikurangi AHH aktual (hanya ada bila AHH aktual tersedia).
#   - "Nilai dasar (base value)" : titik awal SHAP; ditulis lengkap pada judul/label,
#                                  dan "nilai dasar" pada kalimat.
# ----------------------------------------------------------------------------
NILAI_DASAR = "Nilai dasar (base value)"
DEF_NILAI_DASAR = (
    "Nilai dasar (base value) adalah rata-rata prediksi model pada data latih, "
    "yaitu titik awal sebelum pengaruh tujuh indikator dihitung."
)
RUMUS_SHAP = "Prediksi = nilai dasar + jumlah kontribusi tujuh indikator."

# Palet warna tunggal untuk seluruh grafik
WARNA = {
    "xgb": "#0F766E",     # XGBoost / data aktual
    "rf": "#F59E0B",      # Random Forest / estimasi
    "abu": "#94A3B8",     # pembanding / netral
    "naik": "#E11D48",    # menaikkan prediksi (SHAP), garis acuan
    "turun": "#2563EB",   # menurunkan prediksi (SHAP)
    "teks": "#64748B",
}

IKON_INDIKATOR = {
    "HLS": "🎓",
    "RLS": "📚",
    "Pengeluaran_per_Kapita": "🛒",
    "Persentase_Penduduk_Miskin": "🏚️",
    "TPAK": "👷",
    "PDRB": "🏭",
    "Prevalensi_Ketidakcukupan_Pangan": "🍚",
}


def label_hasil(tahun):
    # "prediksi" bila AHH aktualnya sudah ada (<= 2024), "estimasi" bila belum (>= 2025)
    return "estimasi" if int(tahun) >= 2025 else "prediksi"
