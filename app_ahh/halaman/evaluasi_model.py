import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.muat import DATA, muat_hasil, hitung_metrik, rf_tersedia
from utils.konstanta import WARNA as PALET
from utils.tampil import penjelasan_grafik, rapikan, tampilkan_metrik_dua_model

st.title("Evaluasi Model")
st.write(
    "Model dievaluasi pada data yang **belum pernah dilihat saat pelatihan**: model dilatih dengan data 2022 dan 2023, "
    "lalu diuji pada 2024 yang AHH aktualnya sudah diterbitkan BPS. XGBoost dibandingkan dengan baseline Random Forest."
)
st.info(
    "Evaluasi hanya dapat dilakukan pada tahun yang memiliki AHH aktual (2022 sampai 2024). Hasil untuk 2025 adalah estimasi "
    "dan belum dapat dievaluasi sampai AHH aktualnya diterbitkan, sehingga tidak dinyatakan sesuai atau tidak sesuai."
)

path = DATA / "hasil_evaluasi_model.csv"
if not path.exists():
    st.error("Berkas `data/hasil_evaluasi_model.csv` belum ada. Salin berkas ini dari hasil File 2 (notebook pemodelan).")
    st.stop()

ev = pd.read_csv(path)
NAMA = {
    "Baseline: Random Forest": "Random Forest (baseline)",
    "XGBoost (default)": "XGBoost (default)",
    "XGBoost (tuned)": "XGBoost (tuning)",
}
ev["Model"] = ev["Model"].map(lambda m: NAMA.get(m, m))
WARNA = {"Random Forest (baseline)": PALET["abu"], "XGBoost (default)": "#5EEAD4", "XGBoost (tuning)": PALET["xgb"]}

uji = ev[["Model", "Test_MAE", "Test_RMSE", "Test_R2"]].rename(
    columns={"Test_MAE": "MAE", "Test_RMSE": "RMSE", "Test_R2": "R²"}
)
xgb = uji[uji["Model"] == "XGBoost (tuning)"].iloc[0]
rf = uji[uji["Model"] == "Random Forest (baseline)"].iloc[0]


st.subheader("Hasil pada data uji 2024")
c1, c2, c3 = st.columns(3)
c1.metric("MAE XGBoost", f"{xgb['MAE']:.3f} tahun", delta=f"{xgb['MAE'] - rf['MAE']:+.3f} vs Random Forest", delta_color="inverse")
c2.metric("RMSE XGBoost", f"{xgb['RMSE']:.3f} tahun", delta=f"{xgb['RMSE'] - rf['RMSE']:+.3f} vs Random Forest", delta_color="inverse")
c3.metric("R² XGBoost", f"{xgb['R²']:.3f}", delta=f"{xgb['R²'] - rf['R²']:+.3f} vs Random Forest")
st.caption("Pada MAE dan RMSE, nilai yang lebih kecil berarti lebih baik. Pada R², nilai yang lebih besar berarti lebih baik.")

st.markdown("**Perbandingan model**")
styler = (
    uji.set_index("Model")
    .style.format("{:.3f}")
    .highlight_min(subset=["MAE", "RMSE"], color="#D1FAE5")
    .highlight_max(subset=["R²"], color="#D1FAE5")
)
st.dataframe(styler, width="stretch")
st.caption("Sel yang berwarna hijau menandai nilai terbaik pada setiap ukuran.")

fig = make_subplots(rows=1, cols=3, subplot_titles=("MAE (tahun)", "RMSE (tahun)", "R²"))
for k, metrik in enumerate(["MAE", "RMSE", "R²"], start=1):
    for _, r in uji.iterrows():
        fig.add_trace(
            go.Bar(
                x=[r["Model"]], y=[r[metrik]], marker_color=WARNA.get(r["Model"], "#0F766E"),
                text=[f"{r[metrik]:.3f}"], textposition="outside", showlegend=False,
                hovertemplate=f"{r['Model']}<br>{metrik}: %{{y:.3f}}<extra></extra>",
            ),
            row=1, col=k,
        )
fig.update_yaxes(rangemode="tozero")
rapikan(fig, 380, legenda_bawah=False)
fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
fig.update_xaxes(tickangle=-20)
st.plotly_chart(fig, width="stretch")
penjelasan_grafik(
    apa="perbandingan kinerja tiga model pada data uji 2024 dengan tiga ukuran: MAE, RMSE, dan R².",
    cara_baca=(
        "Setiap panel adalah satu ukuran dan setiap batang adalah satu model. Pada MAE dan RMSE (satuan tahun), batang yang lebih "
        "pendek berarti galat lebih kecil sehingga lebih baik. Pada R², batang yang lebih tinggi berarti variasi AHH antarwilayah "
        "lebih banyak dijelaskan sehingga lebih baik."
    ),
    poin=(
        f"XGBoost (tuning) memiliki MAE {xgb['MAE']:.3f} tahun, sedangkan Random Forest (baseline) {rf['MAE']:.3f} tahun "
        f"(selisih {xgb['MAE'] - rf['MAE']:+.3f} tahun)."
    ),
    terbuka=False,
)


selisih = xgb["MAE"] - rf["MAE"]
if abs(selisih) < 0.1:
    kesimpulan = "Selisih ini kecil dibandingkan galat rata-rata kedua model, sehingga keduanya dapat dianggap sebanding."
elif selisih < 0:
    kesimpulan = "XGBoost memiliki galat rata-rata yang lebih kecil daripada Random Forest."
else:
    kesimpulan = "Random Forest memiliki galat rata-rata yang lebih kecil daripada XGBoost."
st.info(
    f"Pada data uji 2024, XGBoost (tuning) memiliki MAE {xgb['MAE']:.3f} tahun, RMSE {xgb['RMSE']:.3f} tahun, "
    f"dan R² {xgb['R²']:.3f}. Baseline Random Forest memiliki MAE {rf['MAE']:.3f} tahun, RMSE {rf['RMSE']:.3f} tahun, "
    f"dan R² {rf['R²']:.3f}. Selisih MAE keduanya {selisih:+.3f} tahun. {kesimpulan}"
)

with st.expander("Cara membaca MAE, RMSE, dan R²"):
    st.markdown(
        "- **MAE** adalah rata-rata selisih absolut antara AHH prediksi dan AHH aktual. "
        f"MAE {xgb['MAE']:.2f} berarti rata-rata prediksi meleset sekitar {xgb['MAE']:.1f} tahun dari AHH aktual.\n"
        "- **RMSE** serupa dengan MAE tetapi lebih peka terhadap kesalahan yang besar. Bila RMSE jauh di atas MAE, "
        "berarti ada beberapa wilayah dengan galat besar.\n"
        f"- **R²** menunjukkan seberapa besar variasi AHH antarwilayah yang dapat dijelaskan model. R² {xgb['R²']:.2f} "
        "berarti sekitar "
        f"{xgb['R²'] * 100:.0f}% variasi dijelaskan, dan sisanya tidak tertangkap oleh tujuh indikator."
    )

with st.expander("Hasil validasi 2023 (dasar pemilihan parameter)"):
    val = ev[["Model", "Val2023_MAE", "Val2023_RMSE", "Val2023_R2"]].rename(
        columns={"Val2023_MAE": "MAE", "Val2023_RMSE": "RMSE", "Val2023_R2": "R²"}
    )
    st.dataframe(val.set_index("Model").style.format("{:.3f}"), width="stretch")
    st.caption(
        "Validasi 2023: model dilatih dengan data 2022 lalu diuji pada 2023. Hasil ini dipakai untuk memilih parameter "
        "XGBoost, sehingga data uji 2024 tidak ikut memengaruhi pemilihan."
    )


st.subheader("Uji perbandingan berpasangan: XGBoost vs Random Forest (2024)")
_h24 = muat_hasil()
_h24 = _h24[_h24["Tahun"] == 2024].dropna(subset=["AHH_Aktual", "AHH_Prediksi", "AHH_Prediksi_RF"]) if rf_tersedia() else None
if _h24 is None or _h24.empty:
    st.info("Uji Wilcoxon membutuhkan prediksi Random Forest pada data uji 2024, yang belum tersedia.")
else:
    from scipy.stats import wilcoxon

    g_x = (_h24["AHH_Prediksi"] - _h24["AHH_Aktual"]).abs()
    g_r = (_h24["AHH_Prediksi_RF"] - _h24["AHH_Aktual"]).abs()
    uji_w = wilcoxon(g_r, g_x)
    n_x, n_r = int((g_x < g_r).sum()), int((g_r < g_x).sum())
    n = len(_h24)
    signifikan = uji_w.pvalue < 0.05
    lebih_baik = "XGBoost" if g_x.mean() < g_r.mean() else "Random Forest"

    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Statistik Wilcoxon", f"{uji_w.statistic:,.0f}".replace(",", ""))
    w2.metric("p-value", f"{uji_w.pvalue:.4f}")
    w3.metric("Wilayah galat lebih kecil: XGBoost", f"{n_x} dari {n}")
    w4.metric("Wilayah galat lebih kecil: Random Forest", f"{n_r} dari {n}")

    if signifikan:
        tafsir = (
            f"P-value di bawah 0.05, sehingga selisih galat absolut kedua model pada 2024 signifikan secara statistik. "
            f"Arahnya menguntungkan **{lebih_baik}**: MAE XGBoost {g_x.mean():.3f} tahun dan MAE Random Forest {g_r.mean():.3f} tahun."
        )
    else:
        tafsir = (
            f"P-value di atas 0.05, sehingga selisih galat absolut kedua model pada 2024 tidak signifikan secara statistik "
            f"(MAE XGBoost {g_x.mean():.3f} tahun, Random Forest {g_r.mean():.3f} tahun)."
        )
    st.markdown(tafsir)
    st.caption(
        "Uji Wilcoxon signed-rank membandingkan galat absolut kedua model pada kabupaten/kota yang sama (data berpasangan) "
        "tanpa mengasumsikan galat berdistribusi normal, dengan taraf signifikansi 0.05. Uji ini melengkapi MAE, RMSE, dan R², "
        "dan tidak menggantikannya. Signifikan secara statistik tidak berarti selisihnya besar secara praktis."
    )


st.subheader("Detail hasil uji XGBoost (2024)")
hasil = muat_hasil()
d24 = hasil[hasil["Tahun"] == 2024].copy()
m = hitung_metrik(d24["AHH_Aktual"], d24["AHH_Prediksi"])
st.caption(
    f"Dihitung ulang dari model dan data pada aplikasi untuk {len(d24)} kabupaten/kota: "
    f"MAE {m['MAE']:.3f}, RMSE {m['RMSE']:.3f}, R² {m['R2']:.3f}."
)

t1, t2, t3, t4 = st.tabs(["Aktual vs prediksi", "Sebaran galat", "Galat per provinsi", "XGBoost vs Random Forest per wilayah"])

with t1:
    # Line chart: wilayah diurutkan dari AHH aktual terendah ke tertinggi, lalu dua garis dibandingkan
    urut = d24.sort_values("AHH_Aktual").reset_index(drop=True)
    urut["Urutan"] = urut.index + 1
    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(
        x=urut["Urutan"], y=urut["AHH_Aktual"], mode="lines", name="AHH aktual (BPS)",
        line=dict(color=PALET["naik"], width=2.5), text=urut["Kabupaten_Kota"], customdata=urut["Provinsi"],
        hovertemplate="%{text} (%{customdata})<br>Aktual: %{y:.2f}<extra></extra>",
    ))
    fig_s.add_trace(go.Scatter(
        x=urut["Urutan"], y=urut["AHH_Prediksi"], mode="lines", name="AHH prediksi (XGBoost)",
        line=dict(color=PALET["xgb"], width=1.8), text=urut["Kabupaten_Kota"], customdata=urut["Provinsi"],
        hovertemplate="%{text} (%{customdata})<br>Prediksi: %{y:.2f}<extra></extra>",
    ))
    rapikan(fig_s, 500)
    fig_s.update_layout(xaxis_title="Urutan kabupaten/kota (dari AHH aktual terendah ke tertinggi)", yaxis_title="AHH 2024 (tahun)")
    st.plotly_chart(fig_s, width="stretch")
    penjelasan_grafik(
        apa="perbandingan AHH prediksi model dengan AHH aktual BPS pada data uji 2024.",
        cara_baca=(
            "Sumbu horizontal adalah urutan kabupaten/kota yang diurutkan dari AHH aktual terendah ke tertinggi, "
            "sumbu vertikal adalah nilai AHH. Garis abu-abu adalah AHH aktual dan garis hijau adalah AHH prediksi. "
            "Makin berimpit kedua garis, makin dekat prediksi ke aktual; bila garis prediksi berada di atas garis aktual, "
            "prediksi lebih tinggi dari aktual, dan sebaliknya."
        ),
        poin=f"Dari {len(d24)} kabupaten/kota, rata-rata galat absolut {(d24['AHH_Prediksi'] - d24['AHH_Aktual']).abs().mean():.2f} tahun.",
    )

with t2:
    d24["Galat"] = d24["AHH_Prediksi"] - d24["AHH_Aktual"]
    fig_h = px.histogram(d24, x="Galat", nbins=40, labels={"Galat": "Galat (prediksi dikurangi aktual, tahun)"},
                         color_discrete_sequence=[PALET["xgb"]])
    fig_h.add_vline(x=0, line_dash="dash", line_color=PALET["naik"])
    rapikan(fig_h, 420, legenda_bawah=False)
    fig_h.update_layout(yaxis_title="Jumlah kabupaten/kota")
    st.plotly_chart(fig_h, width="stretch")
    lebih_rendah = int((d24["Galat"] < 0).sum())
    penjelasan_grafik(
        apa="sebaran galat prediksi (prediksi dikurangi aktual) pada seluruh kabupaten/kota data uji 2024.",
        cara_baca=(
            "Sumbu horizontal adalah besar galat dalam tahun dan sumbu vertikal adalah jumlah kabupaten/kota. Garis putus-putus di angka 0 "
            "berarti prediksi tepat sama dengan aktual. Batang di kanan garis berarti prediksi lebih tinggi dari aktual, di kiri berarti lebih rendah. "
            "Sebaran yang sempit dan berpusat di 0 berarti model konsisten dan tidak cenderung melebihkan atau mengurangi."
        ),
        poin=(
            f"Rata-rata galat {d24['Galat'].mean():+.2f} tahun. Sebanyak {lebih_rendah} dari {len(d24)} kabupaten/kota "
            "diprediksi lebih rendah dari AHH aktualnya."
        ),
    )

with t3:
    d24["Galat_Abs"] = d24["Galat"].abs()
    prov = (
        d24.groupby("Provinsi")
        .agg(Jumlah=("Kabupaten_Kota", "count"), MAE=("Galat_Abs", "mean"))
        .sort_values("MAE", ascending=False)
        .reset_index()
    )
    atas = prov.head(15).sort_values("MAE")
    fig_p = go.Figure(go.Bar(y=atas["Provinsi"], x=atas["MAE"], orientation="h", marker_color=PALET["xgb"],
                             text=[f"{v:.2f}" for v in atas["MAE"]], textposition="outside"))
    rapikan(fig_p, 520, legenda_bawah=False)
    fig_p.update_layout(showlegend=False)
    fig_p.update_xaxes(title="MAE (tahun)", range=[0, float(atas["MAE"].max()) * 1.2])
    fig_p.update_yaxes(title="")
    st.plotly_chart(fig_p, width="stretch")
    penjelasan_grafik(
        apa="provinsi tempat model paling banyak meleset, diukur dengan MAE (rata-rata galat absolut) pada data uji 2024.",
        cara_baca=(
            "Setiap batang adalah satu provinsi, dengan MAE terbesar di paling atas. Makin panjang batang, makin besar rata-rata "
            "selisih prediksi dan AHH aktual di provinsi itu. Grafik hanya memuat 15 provinsi dengan galat tertinggi; daftar lengkap ada pada tabel di bawahnya."
        ),
        poin=f"Galat tertinggi ada di {atas.iloc[-1]['Provinsi']} ({atas.iloc[-1]['MAE']:.2f} tahun). Provinsi dengan sedikit kabupaten/kota dapat memiliki MAE yang kurang stabil.",
    )
    st.dataframe(prov, hide_index=True, width="stretch",
                 column_config={"MAE": st.column_config.NumberColumn(format="%.3f")})


with t4:
    if not rf_tersedia():
        st.info("Berkas Random Forest (`models/model_rf_ahh_uji.npz`) belum ada. Jalankan ulang File 2 dan salin berkasnya.")
    else:
        st.write("Perbandingan kedua model pada setiap kabupaten/kota data uji 2024, dihitung langsung dari model.")
        tampilkan_metrik_dua_model(d24)
        gx = (d24["AHH_Aktual"] - d24["AHH_Prediksi"]).abs()
        gr = (d24["AHH_Aktual"] - d24["AHH_Prediksi_RF"]).abs()
        n_x = int((gx < gr).sum())
        n_r = int((gr < gx).sum())
        k1, k2, k3 = st.columns(3)
        k1.metric("XGBoost lebih dekat ke aktual", f"{n_x} wilayah", f"{n_x / len(d24) * 100:.0f}%", delta_color="off")
        k2.metric("Random Forest lebih dekat ke aktual", f"{n_r} wilayah", f"{n_r / len(d24) * 100:.0f}%", delta_color="off")
        k3.metric("Selisih rata-rata galat absolut (RF - XGBoost)", f"{gr.mean() - gx.mean():+.3f} tahun")
        beda = gx - gr
        fig_b = px.histogram(beda, nbins=40, labels={"value": "Galat absolut XGBoost dikurangi galat absolut Random Forest (tahun)"},
                             color_discrete_sequence=[PALET["xgb"]])
        fig_b.add_vline(x=0, line_dash="dash", line_color=PALET["naik"])
        rapikan(fig_b, 380, legenda_bawah=False)
        fig_b.update_layout(yaxis_title="Jumlah kabupaten/kota", showlegend=False)
        st.plotly_chart(fig_b, width="stretch")
        penjelasan_grafik(
            apa="wilayah mana yang lebih dekat ke AHH aktual: diprediksi XGBoost atau Random Forest.",
            cara_baca=(
                "Setiap wilayah dihitung selisih galat absolutnya (XGBoost dikurangi Random Forest). Nilai negatif berarti XGBoost lebih dekat "
                "ke AHH aktual, nilai positif berarti Random Forest lebih dekat, dan nilai sekitar 0 berarti keduanya sama dekat."
            ),
            poin=(
                f"XGBoost lebih dekat pada {n_x} wilayah dan Random Forest pada {n_r} wilayah. Kedua model sama-sama mempelajari pola dari "
                "tujuh indikator, sehingga kemampuannya tidak berbeda jauh."
            ),
        )

st.caption(
    "Catatan: AHH sangat stabil antar tahun, sedangkan ketujuh indikator hanya menjelaskan sebagian variasi AHH "
    "antarwilayah. Hasil evaluasi ini menggambarkan kemampuan model memprediksi AHH dari indikator pada tahun yang "
    "memiliki AHH aktual. Estimasi 2025 belum dapat dievaluasi sampai AHH aktualnya terbit."
)
