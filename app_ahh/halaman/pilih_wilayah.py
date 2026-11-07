import pandas as pd
import streamlit as st

from utils.hasil_input import (
    WAJIB, MAKS_BARIS, ambil_hasil_input, baca_csv, hitung_hasil, simpan_hasil, templat_csv, validasi_unggahan,
)
from utils.konstanta import FITUR, INDIKATOR, STATUS_TAHUN
from utils.muat import muat_config, muat_data, cek_rentang

df = muat_data()
config = muat_config()

st.title("Input Data")
st.write(
    "Halaman ini untuk menjalankan model pada **data baru yang belum ada di sistem**, misalnya indikator tahun "
    "berikutnya, wilayah yang belum tercatat, atau nilai yang direvisi. Data 2022 sampai 2025 yang sudah tersedia "
    "dapat dilihat pada halaman Hasil Prediksi."
)

tab_manual, tab_unggah = st.tabs(["Input manual (satu wilayah)", "Unggah CSV (banyak wilayah)"])


with tab_manual:
    st.markdown("**1. Wilayah dan tahun**")
    baru = st.checkbox("Wilayah tidak ada dalam daftar (misalnya wilayah baru)", key="m_baru")

    k1, k2, k3 = st.columns(3)
    if not baru:
        daftar_provinsi = sorted(df["Provinsi"].unique())
        provinsi = k1.selectbox("Provinsi", daftar_provinsi, key="m_prov")
        daftar_kab = sorted(df.loc[df["Provinsi"] == provinsi, "Kabupaten_Kota"].unique())
        kabkota = k2.selectbox("Kabupaten/Kota", daftar_kab, key="m_kab")
    else:
        provinsi = k1.text_input("Provinsi (opsional)", key="m_prov_baru")
        kabkota = k2.text_input("Nama kabupaten/kota", key="m_kab_baru")
    tahun = int(k3.number_input("Tahun", min_value=2022, max_value=2100, value=2025, step=1, key="m_tahun"))

    if tahun == 2025:
        st.info(
            "AHH kabupaten/kota 2025 belum diterbitkan BPS (yang tersedia baru tingkat nasional dan provinsi), "
            "sehingga hasilnya berupa estimasi model."
        )
    elif tahun > 2025:
        st.warning(
            "Tahun setelah 2025: model dilatih dengan data 2022 sampai 2024 dan tidak dapat mengekstrapolasi. "
            "Hasil perlu ditafsirkan dengan hati-hati, terutama bila nilai indikator melampaui rentang data latih."
        )
    elif tahun == 2024:
        st.info("Tahun 2024 adalah data uji: model uji (dilatih 2022 sampai 2023) dipakai, sehingga hasilnya dapat dibandingkan dengan AHH aktual.")
    else:
        st.info("Tahun 2022 dan 2023 termasuk data latih, sehingga hasilnya cenderung lebih baik daripada kemampuan prediksi yang sebenarnya.")

    st.caption("Model hanya memakai ketujuh angka indikator. Wilayah dan tahun berfungsi sebagai label hasil dan pembanding.")

    st.markdown("**2. Nilai ketujuh indikator**")

    ada_data = (not baru) and bool(((df["Kabupaten_Kota"] == kabkota) & (df["Tahun"] == tahun)).any())

    def isi_otomatis(kab, thn):
        r = df[(df["Kabupaten_Kota"] == kab) & (df["Tahun"] == thn)].iloc[0]
        for f in FITUR:
            st.session_state[f"manual_{f}"] = float(r[f])

    def kosongkan():
        for f in FITUR:
            st.session_state[f"manual_{f}"] = None
        st.session_state["manual_AHH"] = None

    b1, b2, _ = st.columns([1.5, 1, 3])
    b1.button(
        "Isi otomatis dari data",
        on_click=isi_otomatis,
        args=(kabkota, tahun),
        disabled=not ada_data,
        help="Mengisi ketujuh kolom dengan nilai pada dataset untuk wilayah dan tahun yang dipilih (khusus 2022 sampai 2025). "
             "Berguna untuk latihan atau demo, lalu angkanya dapat Anda ubah.",
    )
    b2.button("Kosongkan", on_click=kosongkan)

    kolom = st.columns(2)
    nilai = {}
    for i, f in enumerate(FITUR):
        meta = INDIKATOR[f]
        lo = config["rentang_fitur"][f]["min"]
        hi = config["rentang_fitur"][f]["max"]
        with kolom[i % 2]:
            nilai[f] = st.number_input(
                f"{meta['nama']} ({meta['satuan']})",
                min_value=0.0,
                value=None,
                step=meta["step"],
                format=meta["format"],
                key=f"manual_{f}",
                placeholder=f"{lo:g} sampai {hi:g}",
                help=meta["keterangan"],
            )

    st.markdown("**3. AHH aktual (opsional)**")
    aktual = st.number_input(
        "AHH aktual (tahun)",
        min_value=0.0,
        max_value=120.0,
        value=None,
        step=0.1,
        format="%.2f",
        key="manual_AHH",
        placeholder="Kosongkan bila belum ada",
        help="Jika diisi, aplikasi menghitung galat (prediksi dikurangi nilai ini). Gunakan seri yang sama "
             "(AHH kabupaten/kota, rata-rata laki-laki dan perempuan).",
    )

    terisi = {f: v for f, v in nilai.items() if v is not None}
    lengkap = len(terisi) == len(FITUR)
    nama_ok = bool(str(kabkota).strip())

    peringatan = [p for p in cek_rentang(nilai) if p[0] in terisi] if terisi else []
    if peringatan:
        st.warning(
            "Beberapa nilai berada di luar rentang data latih. Model berbasis pohon keputusan tidak dapat "
            "mengekstrapolasi, sehingga hasilnya perlu ditafsirkan dengan hati-hati."
        )
        for f, v, lo, hi in peringatan:
            st.caption(f"{INDIKATOR[f]['nama']}: {v:g} (rentang data latih {lo:g} sampai {hi:g})")

    if not nama_ok:
        st.caption("Isi nama kabupaten/kota terlebih dahulu.")
    elif not lengkap:
        st.caption(f"Terisi {len(terisi)} dari {len(FITUR)} indikator. Tombol aktif setelah semuanya terisi.")

    if st.button("Hitung prediksi", type="primary", disabled=not (lengkap and nama_ok), key="hitung_manual"):
        baris = {
            "Kabupaten_Kota": str(kabkota).strip(),
            "Provinsi": str(provinsi).strip() or "(tidak diisi)",
            "Tahun": tahun,
            **{f: float(nilai[f]) for f in FITUR},
            "AHH_Aktual": float(aktual) if aktual is not None else float("nan"),
        }
        hasil = hitung_hasil(pd.DataFrame([baris]), "Input manual")
        simpan_hasil(hasil, "manual")
        st.switch_page("halaman/prediksi.py")


with tab_unggah:
    st.markdown("**Format file**")
    st.write(
        "File CSV berisi satu baris untuk setiap kabupaten/kota dan tahun. Nama kolom tidak peka huruf besar/kecil. "
        f"Maksimal {MAKS_BARIS} baris."
    )
    format_tabel = pd.DataFrame(
        [
            {"Kolom": "Kabupaten_Kota", "Wajib": "Ya", "Keterangan": "Nama wilayah (hanya sebagai label hasil)"},
            {"Kolom": "Tahun", "Wajib": "Ya", "Keterangan": "Bilangan bulat, misalnya 2025"},
            {"Kolom": "Provinsi", "Wajib": "Tidak", "Keterangan": "Untuk pengelompokan hasil"},
            *[
                {"Kolom": f, "Wajib": "Ya", "Keterangan": f"{INDIKATOR[f]['nama']} ({INDIKATOR[f]['satuan']})"}
                for f in FITUR
            ],
            {"Kolom": "AHH_Aktual", "Wajib": "Tidak", "Keterangan": "Jika ada, aplikasi menghitung galat, MAE, RMSE, dan R2"},
        ]
    )
    st.dataframe(format_tabel, hide_index=True, width="stretch")

    contoh = df[df["Tahun"] == 2025].head(3).copy()
    contoh["AHH_Aktual"] = float("nan")
    st.download_button(
        "Unduh templat CSV",
        data=templat_csv(contoh),
        file_name="templat_unggah_indikator.csv",
        mime="text/csv",
        help="Berisi nama kolom yang benar dan tiga baris contoh. Ganti isinya dengan data Anda.",
    )
    st.caption("Gunakan titik sebagai pemisah desimal dan jangan menambahkan pemisah ribuan. Pemisah kolom koma atau titik koma dikenali otomatis.")

    berkas = st.file_uploader("Pilih file CSV", type=["csv"], key="unggah_csv")

    if berkas is not None:
        try:
            mentah = baca_csv(berkas)
        except Exception as e:
            st.error(f"File tidak dapat dibaca sebagai CSV: {e}")
            st.stop()

        bersih, galat, catatan = validasi_unggahan(mentah)

        if galat:
            st.error("File belum dapat diproses. Perbaiki hal berikut lalu unggah ulang:")
            for g in galat:
                st.markdown(f"- {g}")
        else:
            st.success(f"File valid: {len(bersih)} baris, {bersih['Kabupaten_Kota'].nunique()} kabupaten/kota.")

        if catatan:
            st.warning("Perhatian:\n\n" + "\n".join(f"- {c}" for c in catatan))

        if not galat:
            st.markdown("**Pratinjau data (20 baris pertama)**")
            st.dataframe(
                bersih.head(20),
                hide_index=True,
                width="stretch",
                column_config={f: st.column_config.NumberColumn(format="%.2f") for f in FITUR + ["AHH_Aktual"]},
            )
            tahun_unik = sorted(bersih["Tahun"].unique())
            st.caption(
                "Tahun pada file: " + ", ".join(str(t) for t in tahun_unik) + ". "
                "Tahun 2022 sampai 2024 memakai model uji, tahun 2025 ke atas memakai model final."
            )
            if st.button("Jalankan prediksi", type="primary", key="jalankan_unggah"):
                hasil = hitung_hasil(bersih, "Unggahan CSV")
                simpan_hasil(hasil, "unggah")
                st.switch_page("halaman/prediksi.py")

    tersimpan = ambil_hasil_input()
    if len(tersimpan):
        st.caption(f"Hasil input yang tersimpan pada sesi ini: {len(tersimpan)} baris.")
        st.page_link("halaman/hasil_prediksi.py", label="Lihat di Hasil Prediksi (tab Hasil input saya)")
