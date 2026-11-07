from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from utils import unduh as U
from utils.hasil_input import ambil_hasil_input
from utils.konstanta import FITUR, INDIKATOR, NAMA_PENDEK, NILAI_DASAR, STATUS_TAHUN, label_hasil
from utils.muat import muat_hasil
from utils.peta import muat_geojson, nama_di_peta, peta_tersedia
from utils.shap_hitung import importance_global, narasi_shap, shap_satu, shap_untuk_df

hasil = muat_hasil()

st.title("Unduh Hasil")
st.write(
    "Unduh hasil prediksi dan penjelasan SHAP dalam format **Excel** (tabel lengkap), **PNG** (gambar grafik), "
    "atau **PDF** (laporan ringkas). Pilih dulu data yang ingin diunduh."
)


sumber = st.radio("Data yang diunduh", ["Data tersedia (2022 sampai 2025)", "Hasil input saya"], horizontal=True, key="un_sumber")

if sumber.startswith("Data tersedia"):
    u1, u2 = st.columns(2)
    tahun_pilih = u1.multiselect(
        "Tahun", [2022, 2023, 2024, 2025], default=[2024, 2025],
        format_func=lambda t: f"{t} ({STATUS_TAHUN[t]})", key="un_tahun",
    )
    daftar_prov = ["Semua provinsi"] + sorted(hasil["Provinsi"].unique())
    provinsi = u2.selectbox("Provinsi", daftar_prov, key="un_prov")
    d = hasil[hasil["Tahun"].isin(tahun_pilih)].copy()
    if provinsi != "Semua provinsi":
        d = d[d["Provinsi"] == provinsi]
    sumber_teks = "Data tersedia 2022 sampai 2025 (hasil model pada dataset)"
    filter_teks = f"Tahun {', '.join(str(t) for t in sorted(tahun_pilih))}; {provinsi}"
else:
    h_in = ambil_hasil_input()
    if h_in.empty:
        st.info("Belum ada hasil input. Isi data pada halaman Input Data terlebih dahulu.")
        st.page_link("halaman/pilih_wilayah.py", label="Ke halaman Input Data")
        st.stop()
    pilihan_sumber = st.multiselect("Sumber", sorted(h_in["Sumber"].unique()), default=sorted(h_in["Sumber"].unique()), key="un_sumber_input")
    d = h_in[h_in["Sumber"].isin(pilihan_sumber)].copy()
    d["Jenis"] = d["Sumber"]
    provinsi = "Semua"
    tahun_pilih = sorted(int(t) for t in d["Tahun"].unique())
    sumber_teks = "Hasil input pengguna pada sesi aplikasi (" + ", ".join(pilihan_sumber) + ")"
    filter_teks = "Seluruh hasil input yang dipilih"

if d.empty:
    st.warning("Tidak ada data pada pilihan ini. Ubah filter di atas.")
    st.stop()

d = d.reset_index(drop=True)
ada_aktual = d["AHH_Aktual"].notna().sum() >= 2

st.caption(f"{len(d)} baris, {d['Kabupaten_Kota'].nunique()} kabupaten/kota akan diunduh.")
with st.expander("Pratinjau data (10 baris pertama)"):
    st.dataframe(U.siapkan_tabel(d).head(10), hide_index=True, width="stretch")


with st.expander("Wilayah untuk penjelasan SHAP (dipakai pada gambar waterfall dan PDF)"):
    if sumber.startswith("Data tersedia"):
        s1, s2 = st.columns(2)
        kab_opsi = sorted(d["Kabupaten_Kota"].unique())
        kab_pilih = s1.selectbox("Kabupaten/Kota", kab_opsi, key="un_shap_kab")
        thn_opsi = sorted(d.loc[d["Kabupaten_Kota"] == kab_pilih, "Tahun"].astype(int).unique())
        thn_pilih = s2.selectbox("Tahun", thn_opsi, key="un_shap_tahun")
        baris_shap = d[(d["Kabupaten_Kota"] == kab_pilih) & (d["Tahun"] == thn_pilih)].iloc[0]
    else:
        d["_label"] = "#" + d["ID"].astype(str) + " | " + d["Kabupaten_Kota"] + " | " + d["Tahun"].astype(int).astype(str)
        pilih = st.selectbox("Pilih hasil input", d["_label"].tolist(), index=len(d) - 1, key="un_shap_input")
        baris_shap = d[d["_label"] == pilih].iloc[0]
    st.caption(f"Dipilih: {baris_shap['Kabupaten_Kota']}, {baris_shap['Provinsi']}, {int(baris_shap['Tahun'])}.")


def info_shap():
    nilai = {f: float(baris_shap[f]) for f in FITUR}
    tahun = int(baris_shap["Tahun"])
    res = shap_satu(nilai, tahun)
    label = f"{baris_shap['Kabupaten_Kota']}, {baris_shap['Provinsi']}, {tahun}"
    kata = label_hasil(tahun)
    png = U.png_waterfall(res["base"], res["sv"], nilai, res["pred"], f"{label} ({baris_shap['Jenis']})", kata)
    tabel = pd.DataFrame(
        {
            "Indikator": [INDIKATOR[f]["nama"] for f in FITUR],
            "Nilai": [nilai[f] for f in FITUR],
            "Kontribusi SHAP (tahun)": [float(v) for v in res["sv"]],
            "Pengaruh": ["Menaikkan prediksi" if v > 0 else "Menurunkan prediksi" for v in res["sv"]],
        }
    )
    tabel["_u"] = tabel["Kontribusi SHAP (tahun)"].abs()
    tabel = tabel.sort_values("_u", ascending=False).drop(columns="_u")
    return {"label": label, "base": res["base"], "pred": res["pred"], "tabel": tabel,
            "narasi": narasi_shap(res["base"], res["sv"], res["pred"], kata), "png": png, "kata": kata}


def data_peta_unduh():
    # Satu nilai per wilayah (tahun terbaru pada pilihan), hanya wilayah yang ada di berkas peta
    if not peta_tersedia():
        return None, ""
    x = d.sort_values("Tahun").drop_duplicates("Kabupaten_Kota", keep="last")
    x = x[x["Kabupaten_Kota"].isin(nama_di_peta())]
    if len(x) < 5:
        return None, ""
    tahun_teks = str(int(x["Tahun"].max())) if x["Tahun"].nunique() == 1 else f"tahun terbaru pada pilihan ({int(x['Tahun'].max())})"
    return x, tahun_teks


def buat_png_peta():
    x, tahun_teks = data_peta_unduh()
    return U.png_peta(x, "AHH_Prediksi", f"AHH prediksi (XGBoost), {tahun_teks}", muat_geojson(), "AHH (tahun)")


PETA_OK = data_peta_unduh()[0] is not None



sidik = (sumber, tuple(tahun_pilih), provinsi, len(d), round(float(d["AHH_Prediksi"].sum()), 4),
         str(baris_shap["Kabupaten_Kota"]), int(baris_shap["Tahun"]))
stempel = datetime.now().strftime("%Y%m%d_%H%M")


def blok_unduh(kunci, label_siapkan, pembuat, nama_berkas, mime, tampilkan_gambar=False, ekstra=()):
    cache = st.session_state.setdefault("unduh_cache", {})
    sig = sidik + tuple(ekstra)
    if st.button(label_siapkan, key=f"siapkan_{kunci}", type="primary"):
        with st.spinner("Menyiapkan berkas..."):
            cache[kunci] = (sig, pembuat(), nama_berkas)
    if kunci in cache and cache[kunci][0] == sig:
        if tampilkan_gambar:
            st.image(cache[kunci][1], width="stretch")
        st.download_button(f"Unduh {cache[kunci][2]}", data=cache[kunci][1], file_name=cache[kunci][2], mime=mime, key=f"unduh_{kunci}")
    elif kunci in cache:
        st.caption("Pilihan data berubah. Tekan tombol di atas untuk menyiapkan ulang berkas.")


tab_excel, tab_png, tab_pdf = st.tabs(["Excel", "PNG (gambar)", "PDF (laporan)"])


with tab_excel:
    st.markdown(
        "Berkas Excel berisi enam lembar:\n"
        "- **Hasil Prediksi:** tabel lengkap (wilayah, tahun, tujuh indikator, AHH aktual, prediksi, galat)\n"
        "- **Nilai SHAP:** kontribusi tiap indikator untuk setiap baris, beserta nilai dasar (base value)\n"
        "- **Ringkasan:** jumlah data, rata-rata, rentang, dan MAE/RMSE/R² bila ada AHH aktual\n"
        "- **Per Provinsi:** rata-rata AHH prediksi dan aktual per provinsi dan tahun\n"
        "- **Pentingnya Indikator:** rata-rata |SHAP| tiap indikator\n"
        "- **Catatan:** sumber data, model, dan batasan interpretasi"
    )

    def buat_excel():
        tabel = U.siapkan_tabel(d)
        if "Catatan_Rentang" in d.columns:
            tabel["Catatan rentang indikator"] = d["Catatan_Rentang"].values
        sv, base = shap_untuk_df(d)
        shp = d[["Kabupaten_Kota", "Provinsi", "Tahun", "Model_Dipakai"]].copy()
        shp[NILAI_DASAR] = base
        for j, f in enumerate(FITUR):
            shp[f"SHAP {NAMA_PENDEK[f]}"] = sv[:, j]
        shp["Jumlah kontribusi"] = sv.sum(axis=1)
        shp["AHH prediksi"] = d["AHH_Prediksi"].values
        imp = importance_global()[["Indikator", "Mean_Abs_SHAP", "Persentase"]].rename(
            columns={"Mean_Abs_SHAP": "Rata-rata |SHAP| (tahun)", "Persentase": "Persentase (%)"})
        catatan = pd.DataFrame(U.catatan_standar(sumber_teks, filter_teks), columns=["Keterangan", "Isi"])
        return U.excel_bytes({
            "Hasil Prediksi": tabel,
            "Nilai SHAP": shp.round(4),
            "Ringkasan": U.ringkasan_df(d),
            "Per Provinsi": U.per_provinsi_df(d),
            "Pentingnya Indikator": imp.round(4),
            "Catatan": catatan,
        })

    blok_unduh("excel", "Siapkan berkas Excel", buat_excel, f"hasil_prediksi_ahh_{stempel}.xlsx",
               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


with tab_png:
    st.write("Pilih grafik, tekan tombol untuk membuat gambar, lalu unduh. Gambar beresolusi tinggi (200 dpi) sehingga cocok untuk skripsi.")
    pilihan_gambar = {
        "Pentingnya indikator (SHAP global)": ("pentingnya_indikator", lambda: U.png_importance(importance_global()), True),
        "AHH aktual vs prediksi": ("aktual_vs_prediksi", lambda: U.png_scatter(d), ada_aktual),
        "Rata-rata AHH per provinsi": ("ahh_per_provinsi", lambda: U.png_provinsi(d), True),
        "Sebaran AHH prediksi": ("sebaran_ahh", lambda: U.png_histogram(d), True),
        "Penjelasan SHAP wilayah terpilih (waterfall)": ("shap_waterfall", lambda: info_shap()["png"], True),
        "Peta sebaran AHH prediksi": ("peta_ahh", buat_png_peta, PETA_OK),
    }
    nama_gambar = st.selectbox("Grafik", list(pilihan_gambar.keys()), key="un_png_pilih")
    slug, pembuat, tersedia = pilihan_gambar[nama_gambar]
    if not tersedia and slug == "peta_ahh":
        st.info("Peta membutuhkan berkas `data/kabupaten_kota_indonesia.geojson` dan minimal lima wilayah yang ada di peta. Lihat `PETUNJUK_PETA.md`.")
    elif not tersedia:
        st.info("Grafik ini membutuhkan minimal dua baris yang memiliki AHH aktual. Pilih tahun 2022 sampai 2024 atau unggahan yang berisi AHH_Aktual.")
    else:
        blok_unduh(f"png_{slug}", "Buat gambar", pembuat, f"{slug}_{stempel}.png", "image/png", tampilkan_gambar=True)


with tab_pdf:
    st.write("Laporan PDF berisi bagian yang Anda pilih. Tabel pada PDF dibatasi 30 baris, tabel lengkap ada pada berkas Excel.")
    p1, p2 = st.columns(2)
    cb_ringkas = p1.checkbox("Ringkasan", value=True, key="pdf_ringkas")
    cb_tabel = p1.checkbox("Tabel hasil prediksi (30 baris pertama)", value=True, key="pdf_tabel")
    cb_imp = p1.checkbox("Grafik pentingnya indikator", value=True, key="pdf_imp")
    cb_scatter = p2.checkbox("Grafik aktual vs prediksi", value=ada_aktual, disabled=not ada_aktual, key="pdf_scatter")
    cb_prov = p2.checkbox("Grafik rata-rata AHH per provinsi", value=False, key="pdf_prov")
    cb_peta = p2.checkbox("Peta sebaran AHH prediksi", value=False, disabled=not PETA_OK, key="pdf_peta",
                          help="Aktif bila berkas peta tersedia.")
    cb_shap = p2.checkbox("Penjelasan SHAP wilayah terpilih", value=True, key="pdf_shap")

    def buat_pdf():
        gambar = []
        if cb_imp:
            gambar.append(("Pentingnya indikator", U.png_importance(importance_global())))
        if cb_scatter and ada_aktual:
            gambar.append(("AHH aktual vs prediksi", U.png_scatter(d)))
        if cb_prov:
            gambar.append(("Rata-rata AHH per provinsi", U.png_provinsi(d)))
        if cb_peta and PETA_OK:
            gambar.append(("Peta sebaran AHH prediksi", buat_png_peta()))
        tabel = None
        if cb_tabel:
            tabel = U.siapkan_tabel(d.sort_values(["Provinsi", "Kabupaten_Kota"]))[
                ["Kabupaten/Kota", "Provinsi", "Tahun", "Jenis data", "AHH aktual (tahun)", "AHH prediksi (tahun)", "Galat (prediksi - aktual)"]
            ]
        return U.pdf_bytes(
            "Laporan Hasil Prediksi Angka Harapan Hidup",
            f"{sumber_teks} | {filter_teks} | dibuat {datetime.now():%Y-%m-%d %H:%M}",
            U.ringkasan_df(d) if cb_ringkas else None,
            tabel,
            gambar,
            info_shap() if cb_shap else None,
            U.catatan_standar(sumber_teks, filter_teks),
        )

    blok_unduh("pdf", "Siapkan laporan PDF", buat_pdf, f"laporan_prediksi_ahh_{stempel}.pdf", "application/pdf",
               ekstra=(cb_ringkas, cb_tabel, cb_imp, cb_scatter, cb_prov, cb_peta, cb_shap))

st.caption(
    "Hasil 2025 ke atas adalah estimasi model: AHH aktualnya belum terbit, sehingga kesesuaiannya belum dapat diuji dan bukan angka resmi BPS. "
    "Nilai SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat."
)
