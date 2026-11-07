import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.hasil_input import hasil_terakhir
from utils.konstanta import FITUR, INDIKATOR, CATATAN_SERI_AHH, WARNA, label_hasil
from utils.muat import hitung_metrik, muat_config, muat_hasil, rf_tersedia
from utils.tampil import (
    banner_status, evaluasi_pilihan, penjelasan_grafik, perbandingan_estimasi, rapikan,
    tampilkan_metrik_dua_model, tampilkan_satu_wilayah,
)

st.title("Prediksi")

mode, hasil_in = hasil_terakhir()
if hasil_in is None:
    st.info("Belum ada data yang dihitung. Isi data pada halaman Input Data terlebih dahulu.")
    st.page_link("halaman/pilih_wilayah.py", label="Ke halaman Input Data")
    st.stop()

data = muat_hasil()
config = muat_config()


def tautan():
    st.markdown("**Langkah berikutnya**")
    st.page_link("halaman/explainable_ai.py", label="Lihat penjelasan SHAP untuk hasil ini")
    st.page_link("halaman/hasil_prediksi.py", label="Bandingkan dengan wilayah lain (tab Hasil input saya)")
    st.page_link("halaman/unduh_hasil.py", label="Unduh hasil (Excel, PNG, PDF)")
    st.page_link("halaman/pilih_wilayah.py", label="Ubah atau tambah input")



if mode == "manual":
    r = hasil_in.iloc[0]
    kab, prov, tahun = r["Kabupaten_Kota"], r["Provinsi"], int(r["Tahun"])
    pred = float(r["AHH_Prediksi"])
    nama_model = r["Model_Dipakai"]

    kata = label_hasil(tahun)
    st.subheader(f"{kata.capitalize()} AHH {kab}, {prov}, {tahun}")
    st.markdown(
        f"Jenis data: :orange[**input manual**] | Model: "
        f"**{'final (dilatih 2022 sampai 2024)' if nama_model == 'final' else 'uji (dilatih 2022 sampai 2023)'}**"
    )

    # Pembanding dari dataset (bila wilayah dan tahun ada di dataset)
    baris_data = data[(data["Kabupaten_Kota"] == kab) & (data["Tahun"] == tahun)]
    baris_data = baris_data.iloc[0] if len(baris_data) else None
    aktual_2024 = data[(data["Kabupaten_Kota"] == kab) & (data["Tahun"] == 2024)]["AHH_Aktual"]
    aktual_2024 = float(aktual_2024.iloc[0]) if len(aktual_2024) else None

    aktual_user = None if pd.isna(r["AHH_Aktual"]) else float(r["AHH_Aktual"])
    aktual_data = None
    if baris_data is not None and tahun <= 2024 and pd.notna(baris_data["AHH_Aktual"]):
        aktual_data = float(baris_data["AHH_Aktual"])
    pembanding = aktual_user if aktual_user is not None else aktual_data

    # Status hasil: apakah sudah bisa diuji terhadap AHH aktual
    banner_status(tahun, pembanding is not None)
    st.caption(
        "Model hanya memakai ketujuh angka indikator yang dimasukkan. Wilayah dan tahun berfungsi sebagai label "
        "hasil dan sebagai pembanding."
    )

    populasi_tahun = tahun if tahun in (2022, 2023, 2024, 2025) else 2025
    populasi = data.loc[data["Tahun"] == populasi_tahun, "AHH_Prediksi"]
    persen = float((populasi < pred).mean() * 100)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"AHH {kata} {tahun}", f"{pred:.2f} tahun")
    if pembanding is not None:
        sumber_aktual = "dari input Anda" if aktual_user is not None else "dataset"
        c2.metric(f"AHH aktual {tahun} ({sumber_aktual})", f"{pembanding:.2f} tahun")
        c3.metric("Galat (prediksi dikurangi aktual)", f"{pred - pembanding:+.2f} tahun",
                  help="Positif berarti prediksi lebih tinggi dari AHH aktual.")
    elif aktual_2024 is not None:
        c2.metric("AHH aktual 2024 (pembanding)", f"{aktual_2024:.2f} tahun")
        c3.metric("Perbedaan dari AHH aktual 2024", f"{pred - aktual_2024:+.2f} tahun",
                  help="Ini perbedaan dua tahun yang berbeda, bukan galat dan bukan kenaikan AHH yang sebenarnya.")
    else:
        c2.metric("AHH aktual", "Tidak tersedia")
        c3.metric("Galat", "-", help="Galat hanya dapat dihitung bila AHH aktual tersedia.")

    if pembanding is None and aktual_2024 is not None:
        st.caption(
            f"AHH aktual {tahun} belum tersedia, jadi {kata} ini dibandingkan dengan AHH aktual 2024 hanya sebagai gambaran. "
            "Perbedaannya bukan ukuran kinerja model."
        )
    st.caption(
        f"Peringkat: {kata} ini lebih tinggi daripada {persen:.0f}% dari {len(populasi)} prediksi kabupaten/kota "
        f"pada tahun {populasi_tahun}. Ini perbandingan antarwilayah, bukan persentase kenaikan."
    )

    if rf_tersedia() and pd.notna(r.get("AHH_Prediksi_RF", np.nan)):
        st.markdown("**Perbandingan XGBoost dan Random Forest (baseline)**")
        pred_rf = float(r["AHH_Prediksi_RF"])
        b1, b2, b3 = st.columns(3)
        b1.metric("AHH XGBoost", f"{pred:.2f} tahun")
        b2.metric("AHH Random Forest (baseline)", f"{pred_rf:.2f} tahun")
        b3.metric("Perbedaan antar model (XGBoost - RF)", f"{pred - pred_rf:+.2f} tahun")
        if pembanding is not None:
            tampilkan_satu_wilayah(pd.Series({"AHH_Aktual": pembanding, "AHH_Prediksi": pred, "AHH_Prediksi_RF": pred_rf}))
        else:
            st.caption("AHH aktual belum tersedia, sehingga galat kedua model belum dapat dihitung. Isi AHH aktual pada halaman Input Data bila ada.")

    if tahun >= 2025:
        mae_uji = config["metrik_uji_2024"]["MAE"]
        st.caption(
            f"Sebagai gambaran ketelitian, rata-rata galat model pada data uji 2024 sekitar {mae_uji:.2f} tahun per kabupaten/kota, "
            "sehingga perbedaan terhadap AHH tahun lain tidak boleh ditafsirkan sebagai kenaikan atau penurunan AHH yang sebenarnya."
        )

    if r["Di_Luar_Rentang"]:
        st.warning(
            "Beberapa nilai input berada di luar rentang data latih, sehingga hasil perlu ditafsirkan dengan hati-hati: "
            + r["Catatan_Rentang"] + "."
        )

    st.markdown("**Nilai indikator yang dimasukkan**")
    rentang = config["rentang_fitur"]
    kolom_data = f"Nilai pada dataset ({tahun})"
    tabel = pd.DataFrame(
        {
            "Indikator": [INDIKATOR[f]["nama"] for f in FITUR],
            "Nilai dimasukkan": [float(r[f]) for f in FITUR],
            kolom_data: [float(baris_data[f]) if baris_data is not None else np.nan for f in FITUR],
            "Satuan": [INDIKATOR[f]["satuan"] for f in FITUR],
            "Rentang data latih": [f"{rentang[f]['min']:g} sampai {rentang[f]['max']:g}" for f in FITUR],
        }
    )
    if baris_data is None:
        tabel = tabel.drop(columns=kolom_data)
    st.dataframe(
        tabel, hide_index=True, width="stretch",
        column_config={
            "Nilai dimasukkan": st.column_config.NumberColumn(format="%.2f"),
            kolom_data: st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        "Perubahan kecil pada satu indikator dapat menghasilkan perubahan prediksi yang sangat kecil, karena model "
        "mempelajari pola antarwilayah. Hasil ini bukan simulasi dampak kebijakan dan bukan hubungan sebab-akibat."
    )
    st.caption(CATATAN_SERI_AHH)
    tautan()


else:
    st.subheader("Hasil prediksi dari file unggahan")
    n = len(hasil_in)
    st.markdown(f"Jenis data: :orange[**unggahan CSV**] | {n} baris, {hasil_in['Kabupaten_Kota'].nunique()} kabupaten/kota")
    st.caption(
        "Model mengikuti tahun: 2022 sampai 2024 memakai model uji, 2025 ke atas memakai model final. "
        "Wilayah pada file hanya menjadi label hasil."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah baris", f"{n}")
    c2.metric("Rata-rata AHH prediksi (XGBoost)", f"{hasil_in['AHH_Prediksi'].mean():.2f} tahun")
    c3.metric("Rentang AHH prediksi", f"{hasil_in['AHH_Prediksi'].min():.1f} sampai {hasil_in['AHH_Prediksi'].max():.1f}")
    c4.metric("Baris di luar rentang data latih", f"{int(hasil_in['Di_Luar_Rentang'].sum())}")

    hasil_in = hasil_in.copy()
    hasil_in["Label"] = hasil_in["Kabupaten_Kota"] + " (" + hasil_in["Tahun"].astype(int).astype(str) + ")"
    ada_aktual = hasil_in.dropna(subset=["AHH_Aktual"])

    if len(ada_aktual) >= 2:
        st.markdown(f"**Perbandingan dengan AHH aktual pada file ({len(ada_aktual)} baris)**")
        tampilkan_metrik_dua_model(hasil_in)
        if rf_tersedia() and ada_aktual["AHH_Prediksi_RF"].notna().all():
            lebih_dekat = int(((ada_aktual["AHH_Aktual"] - ada_aktual["AHH_Prediksi"]).abs() < (ada_aktual["AHH_Aktual"] - ada_aktual["AHH_Prediksi_RF"]).abs()).sum())
            st.caption(f"XGBoost lebih dekat ke AHH aktual pada {lebih_dekat} dari {len(ada_aktual)} wilayah, Random Forest pada {len(ada_aktual) - lebih_dekat}.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ada_aktual["AHH_Aktual"], y=ada_aktual["AHH_Prediksi"], mode="markers", name="XGBoost",
                                 text=ada_aktual["Label"], marker=dict(color="#0F766E", size=7, opacity=0.75),
                                 hovertemplate="%{text}<br>Aktual: %{x:.2f}<br>XGBoost: %{y:.2f}<extra></extra>"))
        if rf_tersedia() and ada_aktual["AHH_Prediksi_RF"].notna().all():
            fig.add_trace(go.Scatter(x=ada_aktual["AHH_Aktual"], y=ada_aktual["AHH_Prediksi_RF"], mode="markers", name="Random Forest (baseline)",
                                     text=ada_aktual["Label"], marker=dict(color="#F59E0B", size=7, opacity=0.6),
                                     hovertemplate="%{text}<br>Aktual: %{x:.2f}<br>Random Forest: %{y:.2f}<extra></extra>"))
        lo = float(min(ada_aktual["AHH_Aktual"].min(), ada_aktual["AHH_Prediksi"].min()))
        hi = float(max(ada_aktual["AHH_Aktual"].max(), ada_aktual["AHH_Prediksi"].max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Prediksi sama dengan aktual", line=dict(color=WARNA["naik"], dash="dash")))
        rapikan(fig, 450)
        fig.update_layout(xaxis_title="AHH aktual (tahun)", yaxis_title="AHH prediksi (tahun)")
        st.plotly_chart(fig, width="stretch")
        penjelasan_grafik(
            apa="seberapa dekat AHH prediksi model dengan AHH aktual pada baris file Anda yang memiliki AHH aktual.",
            cara_baca=(
                "Satu titik adalah satu baris pada file. Sumbu horizontal adalah AHH aktual dan sumbu vertikal adalah AHH prediksi. "
                "Titik yang dekat garis putus-putus merah berarti prediksi mendekati aktual; di atas garis berarti prediksi lebih tinggi, "
                "di bawah garis berarti lebih rendah. Perbandingan hanya adil bila AHH aktual pada file satu seri dengan data pelatihan "
                "(AHH kabupaten/kota, rata-rata laki-laki dan perempuan)."
            ),
            poin=(
                f"Rata-rata galat absolut XGBoost {(ada_aktual['AHH_Prediksi'] - ada_aktual['AHH_Aktual']).abs().mean():.2f} tahun "
                f"pada {len(ada_aktual)} baris."
            ),
        )
    else:
        ringkas = perbandingan_estimasi(hasil_in)
        if ringkas:
            st.caption(
                f"Tanpa AHH aktual, kedua model dibandingkan satu sama lain: rata-rata selisih absolut XGBoost dan Random Forest "
                f"{ringkas['mae_antar_model']:.2f} tahun (maksimum {ringkas['maks']:.2f} tahun)."
            )

    if 0 < len(ada_aktual) < len(hasil_in):
        st.caption(
            f"{len(hasil_in) - len(ada_aktual)} dari {len(hasil_in)} baris tidak memiliki AHH aktual, sehingga tidak ikut dihitung "
            "pada perbandingan di atas. Kesesuaian hasil baris tersebut belum dapat diuji."
        )

    with st.expander("Evaluasi untuk wilayah pilihan"):
        st.write("Pilih satu atau beberapa wilayah dari file untuk melihat galat atau metrik kelompok tersebut.")
        evaluasi_pilihan(hasil_in, "Label", "ev_unggah")

    if hasil_in["Tahun"].max() >= 2025:
        st.warning("Baris tahun 2025 ke atas adalah estimasi model: AHH aktualnya belum terbit, sehingga kesesuaian hasilnya belum dapat diuji dan bukan angka resmi BPS.")
    if hasil_in["Di_Luar_Rentang"].any():
        st.warning("Sebagian baris memiliki indikator di luar rentang data latih. Lihat kolom Catatan rentang pada tabel.")

    kolom = ["Kabupaten_Kota", "Provinsi", "Tahun", "AHH_Aktual", "AHH_Prediksi", "AHH_Prediksi_RF", "Selisih", "Selisih_RF", "Model_Dipakai", "Catatan_Rentang"]
    tampil = hasil_in[kolom].rename(
        columns={"Kabupaten_Kota": "Kabupaten/Kota", "AHH_Aktual": "AHH aktual", "AHH_Prediksi": "AHH XGBoost",
                 "AHH_Prediksi_RF": "AHH Random Forest", "Selisih": "Galat XGBoost", "Selisih_RF": "Galat Random Forest",
                 "Model_Dipakai": "Model", "Catatan_Rentang": "Catatan rentang"}
    )
    if not rf_tersedia() or tampil["AHH Random Forest"].isna().all():
        tampil = tampil.drop(columns=["AHH Random Forest", "Galat Random Forest"])
    st.markdown("**Tabel hasil**")
    st.dataframe(
        tampil, hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["AHH aktual", "AHH XGBoost", "AHH Random Forest"] if c in tampil.columns}
        | {c: st.column_config.NumberColumn(format="%+.2f") for c in ["Galat XGBoost", "Galat Random Forest"] if c in tampil.columns},
    )
    st.caption(CATATAN_SERI_AHH)
    tautan()
