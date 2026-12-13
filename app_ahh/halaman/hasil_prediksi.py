import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.hasil_input import ambil_hasil_input, hapus_hasil_input
from utils.konstanta import FITUR, INDIKATOR, STATUS_TAHUN, CATATAN_SERI_AHH, WARNA
from utils.muat import hitung_metrik, muat_hasil, rf_tersedia
from utils.peta import PESAN_TIDAK_ADA, buat_peta, nama_di_peta, peta_tersedia
from utils.tampil import (
    banner_status, evaluasi_pilihan, penjelasan_grafik, perbandingan_estimasi, rapikan, tampilkan_metrik_dua_model,
)

hasil = muat_hasil()
ADA_RF = rf_tersedia()

st.title("Hasil Prediksi")

tab_tersedia, tab_input = st.tabs(["Data tersedia (2022 sampai 2025)", "Hasil input saya"])


with tab_tersedia:
    st.write("Bandingkan AHH hasil prediksi dengan AHH aktual BPS untuk banyak wilayah sekaligus.")

    daftar_tahun = sorted(int(t) for t in hasil["Tahun"].unique())
    daftar_provinsi = ["Semua provinsi"] + sorted(hasil["Provinsi"].unique())

    f1, f2 = st.columns(2)
    tahun = f1.selectbox(
        "Tahun", daftar_tahun, index=daftar_tahun.index(2024),
        format_func=lambda t: f"{t} ({STATUS_TAHUN.get(t, '')})", key="ht_tahun",
    )
    provinsi = f2.selectbox("Provinsi", daftar_provinsi, key="ht_prov")

    sub = hasil[hasil["Tahun"] == tahun].copy()
    if provinsi != "Semua provinsi":
        sub = sub[sub["Provinsi"] == provinsi]

    jenis = sub["Jenis"].iloc[0]
    ada_aktual = sub["AHH_Aktual"].notna().all()
    banner_status(tahun, ada_aktual)
    if ada_aktual:
        m = hitung_metrik(sub["AHH_Aktual"], sub["AHH_Prediksi"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jumlah kabupaten/kota", f"{len(sub)}")
        c2.metric("MAE XGBoost", f"{m['MAE']:.3f} tahun")
        c3.metric("RMSE XGBoost", f"{m['RMSE']:.3f} tahun")
        c4.metric("R² XGBoost", f"{m['R2']:.3f}")
        if ADA_RF:
            st.markdown("**Perbandingan dengan Random Forest (model pembanding)**")
            tampilkan_metrik_dua_model(sub)
        catatan_metrik = ["MAE dan RMSE: makin kecil makin baik. R²: makin besar makin baik."]
        if jenis == "Latih":
            catatan_metrik.append("Pada data latih, nilai evaluasi cenderung lebih baik daripada kemampuan prediksi yang sebenarnya.")
        if provinsi != "Semua provinsi":
            catatan_metrik.append(
                "R² pada satu provinsi bisa sangat rendah karena variasi AHH di dalam satu provinsi kecil. "
                "Untuk perbandingan antarprovinsi, gunakan MAE dan RMSE."
            )
        with st.expander("Catatan membaca metrik"):
            st.markdown("\n\n".join(catatan_metrik))
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah kabupaten/kota", f"{len(sub)}")
        c2.metric("Rata-rata AHH estimasi (XGBoost)", f"{sub['AHH_Prediksi'].mean():.2f} tahun")
        c3.metric("Rentang AHH estimasi", f"{sub['AHH_Prediksi'].min():.1f} sampai {sub['AHH_Prediksi'].max():.1f}")
        ringkas = perbandingan_estimasi(sub)
        if ringkas:
            st.caption(
                f"Tanpa AHH aktual, kedua model dibandingkan satu sama lain: rata-rata selisih absolut XGBoost dan "
                f"Random Forest {ringkas['mae_antar_model']:.2f} tahun (maksimum {ringkas['maks']:.2f} tahun)."
            )

    t_tabel, t_line, t_banding, t_tren, t_eval, t_peta = st.tabs(
        ["Tabel", "Aktual vs Prediksi", "Perbandingan wilayah", "Perkembangan AHH", "Evaluasi wilayah pilihan", "Peta"]
    )

    
    with t_tabel:
        kolom = ["Kabupaten_Kota", "Provinsi", "Tahun", "Jenis", "AHH_Aktual", "AHH_Prediksi", "AHH_Prediksi_RF", "Selisih", "Selisih_RF"]
        tampil = sub[kolom].copy()
        tampil["Tahun"] = tampil["Tahun"].astype(int)
        tampil = tampil.sort_values(["Provinsi", "Kabupaten_Kota"]).rename(
            columns={"Kabupaten_Kota": "Kabupaten/Kota", "AHH_Aktual": "AHH aktual", "AHH_Prediksi": "AHH XGBoost",
                     "AHH_Prediksi_RF": "AHH Random Forest", "Selisih": "Galat XGBoost", "Selisih_RF": "Galat Random Forest"}
        )
        if not ADA_RF:
            tampil = tampil.drop(columns=["AHH Random Forest", "Galat Random Forest"])
        st.dataframe(
            tampil, hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["AHH aktual", "AHH XGBoost", "AHH Random Forest"] if c in tampil.columns}
            | {c: st.column_config.NumberColumn(format="%+.2f") for c in ["Galat XGBoost", "Galat Random Forest"] if c in tampil.columns},
        )
        st.caption(
            "Galat adalah prediksi dikurangi AHH aktual (positif berarti prediksi lebih tinggi dari aktual). "
            "Baris tanpa AHH aktual tidak memiliki galat. " + CATATAN_SERI_AHH
        )


    with t_line:
        if ada_aktual:
            tampil_rf = ADA_RF and st.checkbox("Tampilkan juga Random Forest (model pembanding)", value=False, key="ht_line_rf")
            urut = sub.dropna(subset=["AHH_Aktual"]).sort_values("AHH_Aktual").reset_index(drop=True)
            urut["Label_Wilayah"] = urut["Kabupaten_Kota"]
            if provinsi == "Semua provinsi":
                urut["Label_Wilayah"] = urut["Kabupaten_Kota"] + " (" + urut["Provinsi"] + ")"
                st.caption("Pilih satu provinsi pada filter di atas agar nama wilayah lebih mudah dibaca. Pada tampilan nasional, perbesar grafik atau arahkan kursor ke garis untuk melihat nama wilayah.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=urut["Label_Wilayah"], y=urut["AHH_Aktual"], mode="lines", name="AHH aktual (BPS)", text=urut["Kabupaten_Kota"],
                customdata=urut["Provinsi"], line=dict(color="#E11D48", width=2.5),
                hovertemplate="%{text} (%{customdata})<br>Aktual: %{y:.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(
                x=urut["Label_Wilayah"], y=urut["AHH_Prediksi"], mode="lines", name="XGBoost", text=urut["Kabupaten_Kota"],
                customdata=urut["Provinsi"], line=dict(color="#0F766E", width=1.8),
                hovertemplate="%{text} (%{customdata})<br>XGBoost: %{y:.2f}<extra></extra>"))
            if tampil_rf:
                fig.add_trace(go.Scatter(
                    x=urut["Label_Wilayah"], y=urut["AHH_Prediksi_RF"], mode="lines", name="Random Forest (model pembanding)", text=urut["Kabupaten_Kota"],
                    customdata=urut["Provinsi"], line=dict(color="#F59E0B", width=1.5),
                    hovertemplate="%{text} (%{customdata})<br>Random Forest: %{y:.2f}<extra></extra>"))
            rapikan(fig, 520)

            fig.update_layout(
                title=f"Aktual dan Prediksi AHH {tahun} — {provinsi}",
                xaxis_title="Kabupaten/Kota",
                yaxis_title="AHH (tahun)",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                margin=dict(l=20, r=20, t=100, b=100)
            )

            fig.update_xaxes(
                type="category",
                showticklabels=(provinsi != "Semua provinsi"),
                tickangle=-30,
                tickfont=dict(size=10),
                automargin=True
            )
            fig.update_traces(mode="lines+markers" if len(urut) <= 30 else "lines")
            st.plotly_chart(fig, width="stretch")
            galat_abs = (urut["AHH_Prediksi"] - urut["AHH_Aktual"]).abs()
            penjelasan_grafik(
                apa="seberapa dekat AHH prediksi model dengan AHH aktual BPS untuk setiap kabupaten/kota.",
                cara_baca=(
                    "Sumbu horizontal menunjukkan nama kabupaten/kota "
                    "yang diurutkan berdasarkan AHH aktual terendah ke tertinggi. "
                    "Sumbu vertikal menunjukkan AHH dalam satuan tahun. "
                    "Pada tampilan nasional, label wilayah disembunyikan "
                    "agar grafik lebih mudah dibaca. Nama wilayah dapat "
                    "dilihat dengan mengarahkan kursor pada grafik. "
                    "Garis merah menunjukkan AHH aktual dan garis berwarna "
                    "menunjukkan AHH prediksi. Makin berimpit garisnya, "
                    "makin dekat prediksi dengan aktual. "
                    "Garis prediksi di atas garis aktual menunjukkan "
                    "prediksi lebih tinggi, sedangkan di bawahnya menunjukkan "
                    "prediksi lebih rendah."
                    + (
                        " Pada data latih, garis prediksi cenderung lebih "
                        "berimpit dibandingkan pada data uji."
                        if jenis == "Latih" else ""
                    )
                ),
                poin=f"Rata-rata galat absolut {galat_abs.mean():.2f} tahun; galat terbesar {galat_abs.max():.2f} tahun pada {urut.loc[galat_abs.idxmax(), 'Kabupaten_Kota']}.",
            )

        else:
            st.info("AHH aktual untuk tahun ini belum tersedia, sehingga perbandingan aktual vs prediksi belum dapat ditampilkan.")
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=sub["AHH_Prediksi"], nbinsx=40, name="XGBoost", marker_color="#0F766E", opacity=0.8))
            if ADA_RF:
                fig.add_trace(go.Histogram(x=sub["AHH_Prediksi_RF"], nbinsx=40, name="Random Forest (model pembanding)", marker_color="#F59E0B", opacity=0.55))
            rapikan(fig, 450)
            fig.update_layout(title=f"Distribusi estimasi AHH {tahun} — {provinsi}", barmode="overlay", xaxis_title="AHH estimasi (tahun)", yaxis_title="Jumlah kabupaten/kota")
            st.plotly_chart(fig, width="stretch")
            penjelasan_grafik(
                apa=f"sebaran AHH estimasi {tahun} pada seluruh kabupaten/kota yang dipilih. Karena AHH aktual tidak tersedia dalam dataset penelitian, grafik ini tidak dapat membuktikan hasilnya sesuai.",
                cara_baca=(
                    "Sumbu horizontal adalah AHH estimasi dan sumbu vertikal adalah jumlah kabupaten/kota pada rentang itu. "
                    "Batang yang tinggi berarti banyak wilayah memiliki estimasi di sekitar nilai tersebut."
                ),
                poin=(
                    f"Estimasi berkisar {sub['AHH_Prediksi'].min():.1f} sampai {sub['AHH_Prediksi'].max():.1f} tahun "
                    f"dengan rata-rata {sub['AHH_Prediksi'].mean():.2f} tahun."
                ),
            )

    
    with t_banding:
        if provinsi == "Semua provinsi":
            agg = sub.groupby("Provinsi").agg(Prediksi=("AHH_Prediksi", "mean"), Aktual=("AHH_Aktual", "mean")).sort_values("Prediksi")
            judul, tinggi = "Rata-rata AHH per provinsi", 900
        else:
            agg = sub.set_index("Kabupaten_Kota")[["AHH_Prediksi", "AHH_Aktual"]].rename(
                columns={"AHH_Prediksi": "Prediksi", "AHH_Aktual": "Aktual"}).sort_values("Prediksi")
            judul, tinggi = f"AHH per kabupaten/kota, {provinsi}", max(420, 26 * len(agg) + 120)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=agg.index, x=agg["Prediksi"], name="Prediksi (XGBoost)", orientation="h", marker_color="#0F766E"))
        if ada_aktual:
            fig.add_trace(go.Bar(y=agg.index, x=agg["Aktual"], name="Aktual", orientation="h", marker_color="#94A3B8"))
        rapikan(fig, tinggi, legenda_bawah=False)
        fig.update_layout(title=dict(text=f"{judul} ({tahun})", x=0), barmode="group", margin=dict(l=10, r=10, t=70, b=10))
        fig.update_xaxes(title="AHH (tahun)", range=[0, float(np.nanmax(agg.values)) + 3])
        fig.update_yaxes(title="Provinsi" if provinsi == "Semua provinsi" else "Kabupaten/Kota")
        st.plotly_chart(fig, width="stretch")
        tertinggi, terendah = agg["Prediksi"].idxmax(), agg["Prediksi"].idxmin()
        penjelasan_grafik(
            apa=f"{judul.lower()}, dibandingkan antara AHH prediksi model" + (" dan AHH aktual BPS." if ada_aktual else ". AHH aktual belum tersedia sehingga hanya prediksi (estimasi) yang ditampilkan."),
            cara_baca=(
                "Setiap baris adalah satu wilayah, diurutkan dari AHH prediksi terendah di bagian bawah sampai tertinggi di bagian atas. "
                "Batang hijau adalah prediksi" + (" dan batang abu-abu adalah aktual; makin pendek selisih kedua batang, makin dekat prediksinya." if ada_aktual else ".")
                + " Sumbu dimulai dari nol; arahkan kursor ke batang untuk melihat nilai secara tepat."
            ),
            poin=f"AHH prediksi tertinggi: {tertinggi} ({agg.loc[tertinggi, 'Prediksi']:.2f} tahun); terendah: {terendah} ({agg.loc[terendah, 'Prediksi']:.2f} tahun).",
            terbuka=False,
        )

    
    with t_tren:
        st.subheader("Perkembangan AHH per kabupaten/kota")
        st.caption("Grafik menggunakan seluruh tahun yang tersedia, terlepas dari filter tahun di atas.")
        prov_tren = sorted(hasil["Provinsi"].dropna().unique())
        a, b = st.columns(2)
        p_tren = a.selectbox("Provinsi", prov_tren,
                             index=prov_tren.index(provinsi) if provinsi in prov_tren else 0,
                             key="ht_tren_prov")
        data_prov = hasil[hasil["Provinsi"] == p_tren]
        kab_tren = b.selectbox("Kabupaten/Kota", sorted(data_prov["Kabupaten_Kota"].unique()), key="ht_tren_kab")
        tren = data_prov[data_prov["Kabupaten_Kota"] == kab_tren].sort_values("Tahun").copy()
        tren["Tahun"] = tren["Tahun"].astype(int)
        rf_tren = ADA_RF and st.checkbox("Tampilkan Random Forest (model pembanding)", value=True, key="ht_tren_rf")
        fig = go.Figure()
        aktual = tren[tren["AHH_Aktual"].notna() & (tren["Tahun"] <= 2024)]
        fig.add_trace(go.Scatter(x=aktual["Tahun"], y=aktual["AHH_Aktual"], mode="lines+markers", name="AHH aktual",
                                 line=dict(color="#E11D48", width=2.5), hovertemplate="%{x}: %{y:.2f} tahun<extra></extra>"))
        seri = [("AHH_Prediksi", "XGBoost", "#0F766E")]
        if rf_tren:
            seri.append(("AHH_Prediksi_RF", "Random Forest", "#F59E0B"))
        for kol, label, warna in seri:
            historis = tren[(tren["Tahun"] <= 2024) & tren[kol].notna()]
            estimasi = tren[(tren["Tahun"] == 2025) & tren[kol].notna()]
            fig.add_trace(go.Scatter(x=historis["Tahun"], y=historis[kol], mode="lines+markers", name=label,
                                     line=dict(color=warna, width=2), hovertemplate="%{x}: %{y:.2f} tahun<extra></extra>"))
            if not estimasi.empty:
                akhir = tren[tren["Tahun"].isin([2024, 2025]) & tren[kol].notna()]
                fig.add_trace(go.Scatter(x=akhir["Tahun"], y=akhir[kol], mode="lines+markers", name=f"{label} (estimasi 2025)",
                                         line=dict(color=warna, width=2, dash="dash"), hovertemplate="%{x}: %{y:.2f} tahun<extra></extra>"))
        for x0, x1, label, warna in [(2021.6, 2023.5, "Data latih", "#94A3B8"), (2023.5, 2024.5, "Data uji", "#5085BD"), (2024.5, 2025.4, "Estimasi", "#F59E0B")]:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=warna, opacity=0.08, line_width=0, layer="below", annotation_text=label, annotation_position="top left")
        rapikan(fig, 520)
        fig.update_layout(title=f"Perkembangan AHH — {kab_tren}, {p_tren}", xaxis_title="Tahun", yaxis_title="AHH (tahun)")
        fig.update_xaxes(tickmode="array", tickvals=[2022, 2023, 2024, 2025], range=[2021.6, 2025.4])
        st.plotly_chart(fig, width="stretch")
        st.caption("2022–2023: prediksi data latih; 2024: prediksi data uji (model uji); 2025: estimasi model final. Garis putus-putus menghubungkan keluaran dua model yang berbeda, bukan peramalan time series. AHH aktual 2025 tidak tersedia dalam dataset penelitian.")
        kolom_tren = ["Tahun", "Jenis", "AHH_Aktual", "AHH_Prediksi"] + (["AHH_Prediksi_RF"] if rf_tren else [])
        tabel_tren = tren[kolom_tren].rename(columns={"Jenis": "Status", "AHH_Aktual": "AHH aktual", "AHH_Prediksi": "AHH XGBoost", "AHH_Prediksi_RF": "AHH Random Forest"})
        st.dataframe(tabel_tren, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f") for c in tabel_tren.columns if c.startswith("AHH")})
        st.caption(CATATAN_SERI_AHH)

    with t_eval:
        st.write(
            "Pilih satu wilayah untuk melihat galatnya, atau beberapa wilayah untuk menghitung MAE, RMSE, dan R² "
            "kelompok tersebut, untuk XGBoost dan Random Forest."
        )
        if not ada_aktual:
            st.info("AHH aktual untuk tahun ini belum tersedia, sehingga evaluasi belum dapat dihitung. Pilih tahun 2022 sampai 2024.")
        else:
            evaluasi_pilihan(sub, "Kabupaten_Kota", "ht_eval_pilihan")

    
    with t_peta:
        if not peta_tersedia():
            st.info(PESAN_TIDAK_ADA)
        else:
            opsi = {"AHH prediksi (XGBoost)": ("AHH_Prediksi", "AHH (tahun)", False, "ahh")}
            if ADA_RF:
                opsi["AHH prediksi (Random Forest)"] = ("AHH_Prediksi_RF", "AHH (tahun)", False, "ahh")
            if ada_aktual:
                opsi["AHH aktual"] = ("AHH_Aktual", "AHH (tahun)", False, "ahh")
                opsi["Galat XGBoost (prediksi - aktual)"] = ("Selisih", "Galat (tahun)", True, "selisih")
            for f in FITUR:
                opsi[INDIKATOR[f]["nama"]] = (f, INDIKATOR[f]["satuan"], False, "indikator")
            pilih = st.selectbox("Tampilkan di peta", list(opsi.keys()), key="peta_variabel")
            kol, label_warna, divergen, jenis_skala = opsi[pilih]

            data_peta = sub[["Kabupaten_Kota", "Provinsi", kol]].dropna(subset=[kol]).copy()
            if jenis_skala == "ahh":
                kandidat = [c for c in ("AHH_Prediksi", "AHH_Prediksi_RF", "AHH_Aktual") if c in sub.columns and sub[c].notna().any()]
                rentang = (float(sub[kandidat].min().min()), float(sub[kandidat].max().max()))
            elif jenis_skala == "selisih":
                batas = float(sub["Selisih"].abs().max())
                rentang = (-batas, batas)
            else:
                rentang = None

            hilang = set(data_peta["Kabupaten_Kota"]) - nama_di_peta()
            if hilang:
                st.warning(f"{len(hilang)} wilayah tidak ditemukan pada berkas peta: {', '.join(sorted(hilang)[:5])}.")
            fig = buat_peta(
                data_peta, kol, label_warna, divergen=divergen, rentang=rentang,
                hover={"Provinsi": True, kol: ":.2f"},
            )
            st.plotly_chart(fig, width="stretch")
            if jenis_skala == "selisih":
                cara_peta = (
                    "Warna menunjukkan galat prediksi (prediksi dikurangi aktual). Merah berarti prediksi lebih tinggi dari aktual, "
                    "biru berarti lebih rendah, dan warna netral berarti prediksi dekat dengan aktual."
                )
            elif jenis_skala == "ahh":
                cara_peta = (
                    "Warna menunjukkan AHH: makin terang berarti AHH makin tinggi. Skala warna sama untuk prediksi dan aktual "
                    "agar dapat dibandingkan."
                )
            else:
                cara_peta = "Warna menunjukkan nilai indikator di tiap wilayah: makin terang berarti nilainya makin tinggi."
            penjelasan_grafik(
                apa=f"sebaran spasial {pilih.lower()} untuk tahun {tahun} ({provinsi.lower()}).",
                cara_baca=(
                    cara_peta + " Arahkan kursor ke wilayah untuk melihat nilainya. Wilayah kecil, misalnya kota di Pulau Jawa, tampak kecil "
                    "pada skala nasional; pilih provinsi pada filter di atas untuk memperbesar."
                ),
                poin=f"Nilai terendah {data_peta[kol].min():.2f} dan tertinggi {data_peta[kol].max():.2f} ({label_warna}).",
                terbuka=False,
            )
            st.caption("Sumber batas wilayah: repositori Alf-Anas/batas-administrasi-indonesia (disederhanakan untuk tampilan).")


with tab_input:
    st.write(
        "Hasil dari **input manual** dan **unggahan CSV** pada sesi ini. Data ini tidak ikut tersimpan setelah aplikasi "
        "ditutup, jadi unduh dulu bila perlu."
    )
    h_in = ambil_hasil_input()
    if h_in.empty:
        st.info("Belum ada hasil input. Isi data pada halaman Input Data.")
        st.page_link("halaman/pilih_wilayah.py", label="Ke halaman Input Data")
    else:
        g1, g2 = st.columns(2)
        sumber_pilih = g1.multiselect("Sumber", sorted(h_in["Sumber"].unique()), default=sorted(h_in["Sumber"].unique()), key="hi_sumber")
        tahun_pilih = g2.multiselect("Tahun", sorted(int(t) for t in h_in["Tahun"].unique()),
                                     default=sorted(int(t) for t in h_in["Tahun"].unique()), key="hi_tahun")
        v = h_in[h_in["Sumber"].isin(sumber_pilih) & h_in["Tahun"].isin(tahun_pilih)].copy()

        if v.empty:
            st.warning("Tidak ada baris yang sesuai dengan filter.")
        else:
            v["Label"] = "#" + v["ID"].astype(str) + " " + v["Kabupaten_Kota"] + " (" + v["Tahun"].astype(int).astype(str) + ")"
            c1, c2, c3 = st.columns(3)
            c1.metric("Jumlah baris", f"{len(v)}")
            c2.metric("Rata-rata AHH prediksi (XGBoost)", f"{v['AHH_Prediksi'].mean():.2f} tahun")
            c3.metric("Baris di luar rentang data latih", f"{int(v['Di_Luar_Rentang'].sum())}")

            if v["AHH_Aktual"].notna().sum() >= 1:
                st.markdown("**Perbandingan dengan AHH aktual (baris yang memilikinya)**")
                tampilkan_metrik_dua_model(v)

            kolom = ["ID", "Sumber", "Kabupaten_Kota", "Provinsi", "Tahun", "AHH_Aktual", "AHH_Prediksi", "AHH_Prediksi_RF", "Selisih", "Selisih_RF", "Model_Dipakai", "Catatan_Rentang"]
            tampil = v[kolom].rename(
                columns={"Kabupaten_Kota": "Kabupaten/Kota", "AHH_Aktual": "AHH aktual", "AHH_Prediksi": "AHH XGBoost",
                         "AHH_Prediksi_RF": "AHH Random Forest", "Selisih": "Galat XGBoost", "Selisih_RF": "Galat Random Forest",
                         "Model_Dipakai": "Model", "Catatan_Rentang": "Catatan rentang"})
            if not ADA_RF or tampil["AHH Random Forest"].isna().all():
                tampil = tampil.drop(columns=["AHH Random Forest", "Galat Random Forest"])
            st.dataframe(
                tampil, hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["AHH aktual", "AHH XGBoost", "AHH Random Forest"] if c in tampil.columns}
                | {c: st.column_config.NumberColumn(format="%+.2f") for c in ["Galat XGBoost", "Galat Random Forest"] if c in tampil.columns},
            )

            with st.expander("Evaluasi untuk wilayah pilihan"):
                evaluasi_pilihan(v, "Label", "hi_eval_pilihan")

            st.markdown("**Posisi hasil input terhadap seluruh kabupaten/kota**")
            tahun_banding = st.selectbox(
                "Dibandingkan dengan prediksi kabupaten/kota tahun", [2025, 2024, 2023, 2022], key="hi_banding",
                help="Garis merah menunjukkan prediksi XGBoost dari hasil input Anda.",
            )
            populasi = hasil.loc[hasil["Tahun"] == tahun_banding, "AHH_Prediksi"]
            fig = go.Figure(go.Histogram(x=populasi, nbinsx=40, marker_color=WARNA["abu"], name="Kabupaten/kota"))
            for _, r in v.head(30).iterrows():
                fig.add_vline(x=float(r["AHH_Prediksi"]), line_color=WARNA["naik"], line_width=1.5,
                              annotation_text=f"{r['Kabupaten_Kota']} ({int(r['Tahun'])})", annotation_textangle=-90,
                              annotation_position="top")
            rapikan(fig, 420, legenda_bawah=False)
            fig.update_layout(xaxis_title="AHH prediksi (tahun)", yaxis_title="Jumlah kabupaten/kota",
                              showlegend=False, margin=dict(l=10, r=10, t=90, b=10))
            st.plotly_chart(fig, width="stretch")
            penjelasan_grafik(
                apa=f"posisi hasil input Anda di antara AHH prediksi seluruh kabupaten/kota tahun {tahun_banding}.",
                cara_baca=(
                    "Batang abu-abu adalah sebaran AHH prediksi seluruh kabupaten/kota: sumbu horizontal AHH, sumbu vertikal jumlah wilayah. "
                    "Garis merah adalah hasil input Anda; makin ke kanan berarti AHH prediksinya makin tinggi dibanding wilayah lain. "
                    "Ini perbandingan antarwilayah, bukan penilaian benar atau salah."
                ),
                terbuka=False,
            )
            if len(v) > 30:
                st.caption("Hanya 30 hasil pertama yang ditandai pada grafik.")

        b1, b2, _ = st.columns([1.2, 1.4, 3])
        b1.page_link("halaman/unduh_hasil.py", label="Unduh hasil")
        if b2.button("Hapus semua hasil input", key="hapus_hasil"):
            hapus_hasil_input()
            st.rerun()
