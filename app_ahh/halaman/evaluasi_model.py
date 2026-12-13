import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.muat import DATA, muat_hasil, hitung_metrik, rf_tersedia
from utils.konstanta import WARNA as PALET
from utils.tampil import penjelasan_grafik, rapikan

st.title("Evaluasi Model")
st.write(
    "Model dievaluasi pada data yang **belum pernah dilihat saat pelatihan**: model dilatih dengan data 2022 dan 2023, "
    "lalu diuji pada 2024 yang AHH aktualnya tersedia dalam dataset penelitian. XGBoost dibandingkan dengan Random Forest sebagai model pembanding."
)
st.caption("Target AHH penelitian merupakan rata-rata aritmatika AHH laki-laki dan perempuan dari data BPS, bukan angka agregat resmi BPS.")
st.info(
    "Evaluasi hanya dapat dilakukan pada tahun yang memiliki AHH aktual (2022 sampai 2024). Hasil untuk 2025 adalah estimasi "
    "dan belum dapat dievaluasi karena AHH aktual 2025 tidak tersedia dalam dataset penelitian, sehingga tidak dinyatakan sesuai atau tidak sesuai."
)

path = DATA / "hasil_evaluasi_model.csv"
if not path.exists():
    st.error("Berkas `data/hasil_evaluasi_model.csv` belum ada. Salin berkas ini dari hasil File 2 (notebook pemodelan).")
    st.stop()

ev = pd.read_csv(path)
NAMA = {
    "Baseline: Random Forest": "Random Forest (Model Pembanding)",
    "XGBoost (default)": "XGBoost (default)",
    "XGBoost (tuned)": "XGBoost (tuning)",
}
ev["Model"] = ev["Model"].map(lambda m: NAMA.get(m, m))
WARNA = {"Random Forest (Model Pembanding)": PALET["abu"], "XGBoost (default)": "#5EEAD4", "XGBoost (tuning)": PALET["xgb"]}

def baca_csv(nama):
    path_csv = DATA / nama
    if not path_csv.exists():
        st.warning(f"Berkas data/{nama} belum tersedia.")
        return None
    return pd.read_csv(path_csv)

uji = baca_csv("evaluasi_model_2024.csv")
if uji is None:
    st.stop()
uji = uji.rename(columns={"R2": "R²", "Pearson_r": "Pearson r"})
uji["Model"] = uji["Model"].replace(NAMA)
xgb = uji[uji["Model"] == "XGBoost (tuning)"].iloc[0]
rf = uji[uji["Model"] == "Random Forest (Model Pembanding)"].iloc[0]


st.subheader("Hasil pada data uji 2024")
c1, c2, c3, c4 = st.columns(4)
c1.metric("MAE XGBoost", f"{xgb['MAE']:.3f} tahun", delta=f"{xgb['MAE'] - rf['MAE']:+.3f} vs Random Forest", delta_color="inverse")
c2.metric("RMSE XGBoost", f"{xgb['RMSE']:.3f} tahun", delta=f"{xgb['RMSE'] - rf['RMSE']:+.3f} vs Random Forest", delta_color="inverse")
c3.metric("R² XGBoost", f"{xgb['R²']:.3f}", delta=f"{xgb['R²'] - rf['R²']:+.3f} vs Random Forest")
c4.metric("Pearson r XGBoost", f"{xgb['Pearson r']:.3f}", delta=f"{xgb['Pearson r'] - rf['Pearson r']:+.3f} vs Random Forest")
st.caption("Pada MAE dan RMSE, nilai yang lebih kecil berarti lebih baik. Pada R², nilai yang lebih besar berarti lebih baik.")

st.markdown("**Perbandingan model**")
styler = (
    uji.set_index("Model")
    .style.format("{:.3f}")
    .highlight_min(subset=["MAE", "RMSE"], color="#D1FAE5")
    .highlight_max(subset=["R²", "Pearson r"], color="#D1FAE5")
)
st.dataframe(styler, width="stretch")
st.caption("Sel yang berwarna hijau menandai nilai terbaik pada setiap ukuran.")

fig = make_subplots(rows=1, cols=4, subplot_titles=("MAE (tahun)", "RMSE (tahun)", "R²", "Pearson r"))
for k, metrik in enumerate(["MAE", "RMSE", "R²", "Pearson r"], start=1):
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
    apa="perbandingan kinerja tiga model pada data uji 2024 dengan empat ukuran: MAE, RMSE, R², dan Pearson r.",
    cara_baca=(
        "Setiap panel adalah satu ukuran dan setiap batang adalah satu model. Pada MAE dan RMSE (satuan tahun), batang yang lebih "
        "pendek berarti galat lebih kecil sehingga lebih baik. Pada R², batang yang lebih tinggi berarti variasi AHH antarwilayah "
        "lebih banyak dijelaskan. Pearson r menunjukkan hubungan linear aktual dan prediksi, bukan akurasi."
    ),
    poin=(
        f"XGBoost (tuning) memiliki MAE {xgb['MAE']:.3f} tahun, sedangkan Random Forest (Model Pembanding) {rf['MAE']:.3f} tahun "
        f"(selisih {xgb['MAE'] - rf['MAE']:+.3f} tahun)."
    ),
    terbuka=False,
)


selisih = xgb["MAE"] - rf["MAE"]
st.info(
    f"Pada data uji 2024, Random Forest memperoleh MAE dan RMSE lebih rendah serta R² dan Pearson r lebih tinggi. "
    f"Selisih MAE XGBoost tuning terhadap Random Forest adalah {selisih:+.3f} tahun. "
    "XGBoost tetap menjadi model utama sesuai ruang lingkup penelitian; Random Forest dengan 300 pohon digunakan sebagai model pembanding tanpa tuning tambahan. "
    "Penelitian ini tidak bertujuan menentukan algoritma terbaik secara menyeluruh."
)

with st.expander("Cara membaca MAE, RMSE, R², dan Pearson r"):
    st.markdown(
        "- **MAE** adalah rata-rata selisih absolut antara AHH prediksi dan AHH aktual. "
        f"MAE {xgb['MAE']:.2f} berarti rata-rata prediksi meleset sekitar {xgb['MAE']:.1f} tahun dari AHH aktual.\n"
        "- **RMSE** serupa dengan MAE tetapi lebih peka terhadap kesalahan yang besar. Bila RMSE jauh di atas MAE, "
        "berarti ada beberapa wilayah dengan galat besar.\n"
        f"- **R²** menunjukkan seberapa besar variasi AHH antarwilayah yang dapat dijelaskan model. R² {xgb['R²']:.2f} "
        "berarti sekitar "
        f"{xgb['R²'] * 100:.0f}% variasi dijelaskan relatif terhadap prediksi rata-rata aktual.\n"
        "- **Pearson r** mengukur hubungan linear aktual dan prediksi, bukan kesamaan nilai atau persentase akurasi."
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
            f"Secara deskriptif, MAE lebih rendah pada **{lebih_baik}**: MAE XGBoost {g_x.mean():.3f} tahun dan MAE Random Forest {g_r.mean():.3f} tahun."
        )
    else:
        tafsir = (
            f"P-value minimal 0.05, sehingga selisih galat absolut kedua model pada 2024 tidak signifikan secara statistik "
            f"(MAE XGBoost {g_x.mean():.3f} tahun, Random Forest {g_r.mean():.3f} tahun)."
        )
    st.markdown(tafsir)
    st.caption(
        "Uji Wilcoxon signed-rank membandingkan galat absolut kedua model pada kabupaten/kota yang sama (data berpasangan) "
        "tanpa mengasumsikan galat berdistribusi normal, dengan taraf signifikansi 0.05. Uji ini melengkapi MAE, RMSE, dan R², "
        "dan tidak menggantikannya. Signifikan secara statistik tidak berarti selisihnya besar secara praktis."
    )


st.subheader("Cross Validation (5 fold)")
st.caption("Kedua skema menggunakan data pengembangan 2022–2023 (1.028 observasi), dengan parameter model tetap. Data uji 2024 tidak digunakan. Ini bukan nested cross validation atau validasi temporal.")
warna_cv = {"XGBoost (tuned)": PALET["xgb"], "XGBoost (default)": "#5EEAD4", "Random Forest": PALET["abu"]}

def label_model(df):
    return df.replace({"Random Forest": "Random Forest (Model Pembanding)", "XGBoost (tuned)": "XGBoost (tuning)"})

cv_tabs = st.tabs(["KFold", "GroupKFold"])
for tab, metode, suffix in zip(cv_tabs, ["KFold", "GroupKFold"], ["kfold", "groupkfold"]):
    with tab:
        if metode == "KFold":
            st.write("KFold dengan pengacakan (seed 42). Wilayah yang sama dapat muncul pada data latih dan validasi di tahun berbeda.")
        else:
            st.write("GroupKFold mengelompokkan berdasarkan kabupaten/kota sehingga wilayah validasi tidak muncul pada data latih dalam fold yang sama.")
        detail = baca_csv(f"hasil_{suffix}.csv")
        ringkas = baca_csv(f"ringkasan_{suffix}.csv")
        if detail is not None and ringkas is not None:
            tabel = ringkas[["Model"]].copy()
            for met in ["MAE", "RMSE", "R2"]:
                tabel[met.replace("R2", "R²")] = ringkas.apply(lambda r: f"{r[f'{met}_Val_Mean']:.4f} ± {r[f'{met}_Val_Std']:.4f}", axis=1)
            st.dataframe(label_model(tabel), hide_index=True, width="stretch")
            st.caption("Rata-rata ± standar deviasi validasi. MAE dan RMSE dalam tahun; R² tanpa satuan.")
            met = st.selectbox("Metrik performa per fold", ["MAE", "RMSE", "R²"], key=f"cv_{suffix}")
            kol = met.replace("R²", "R2") + "_Val"
            fig_cv = px.bar(detail, x="Fold", y=kol, color="Model", barmode="group", color_discrete_map=warna_cv, labels={kol: met + (" (tahun)" if met != "R²" else "")})
            rapikan(fig_cv, 420)
            fig_cv.update_xaxes(dtick=1, title="Fold")
            fig_cv.update_yaxes(rangemode="tozero")
            st.plotly_chart(fig_cv, width="stretch")
            st.caption("Random Forest memiliki rata-rata MAE dan RMSE terendah serta R² tertinggi pada skema ini.")
st.info("GroupKFold menghasilkan galat lebih tinggi daripada KFold pada ketiga model. Hal ini menunjukkan generalisasi ke wilayah yang tidak terlihat lebih menantang; perbedaan skema pembagian juga memengaruhi hasil.")

with st.expander("Analisis overfitting: data latih vs validasi / uji"):
    skema = st.selectbox("Skema evaluasi", ["Temporal 2024", "KFold", "GroupKFold"], key="overfit_skema")
    temporal = skema == "Temporal 2024"
    gap = baca_csv("analisis_overfitting_temporal.csv" if temporal else "analisis_overfitting.csv")
    if gap is not None:
        if not temporal:
            gap = gap[gap["Metode"] == skema].copy()
        met = st.selectbox("Metrik", ["MAE", "RMSE", "R²"], key="overfit_metrik")
        k = met.replace("R²", "R2")
        train = f"{k}_Train" if temporal else f"{k}_Train_Mean"
        test = f"{k}_Test" if temporal else f"{k}_Val_Mean"
        g = f"Gap_{k}" if temporal else f"Gap_{k}_Mean"
        nama_test = "Data uji" if temporal else "Rata-rata validasi"
        tab_gap = label_model(gap[["Model", train, test, g]]).rename(columns={train: "Data latih", test: nama_test, g: "Gap"})
        st.dataframe(tab_gap.style.format({"Data latih": "{:.4f}", nama_test: "{:.4f}", "Gap": "{:.4f}"}), hide_index=True, width="stretch")
        fig_gap = go.Figure()
        for kol, warna in [("Data latih", PALET["abu"]), (nama_test, PALET["xgb"])]:
            fig_gap.add_bar(x=tab_gap["Model"], y=tab_gap[kol], name=kol, marker_color=warna)
        rapikan(fig_gap, 420)
        fig_gap.update_layout(barmode="group", yaxis_title=met + (" (tahun)" if met != "R²" else ""))
        fig_gap.update_yaxes(rangemode="tozero")
        st.plotly_chart(fig_gap, width="stretch")
        st.caption("Gap MAE/RMSE = validasi atau uji dikurangi latih; gap R² = latih dikurangi validasi atau uji.")
    st.write("Tuning XGBoost mengurangi gap pada ketiga skema, tetapi tidak menghilangkan indikasi overfitting. Gap GroupKFold juga dapat dipengaruhi perbedaan distribusi wilayah. Pada KFold, rata-rata galat validasi XGBoost tuning sedikit lebih tinggi daripada default.")

with st.expander("Konsistensi performa antar-fold"):
    menang = baca_csv("ringkasan_kemenangan_fold.csv")
    if menang is not None:
        metode = st.selectbox("Skema", ["KFold", "GroupKFold"], key="menang_skema")
        metrik = st.selectbox("Metrik kemenangan", ["MAE", "RMSE", "R2"], key="menang_metrik", format_func=lambda x: x.replace("R2", "R²"))
        st.dataframe(label_model(menang[(menang["Metode"] == metode) & (menang["Metrik"] == metrik)]), hide_index=True, width="stretch")
        st.caption("Menang berarti MAE/RMSE lebih rendah atau R² lebih tinggi pada fold yang sama. Jumlah kemenangan bersifat deskriptif, bukan uji signifikansi.")

st.subheader("Detail hasil uji XGBoost (2024)")
hasil = muat_hasil()
d24 = hasil[hasil["Tahun"] == 2024].copy()
m = hitung_metrik(d24["AHH_Aktual"], d24["AHH_Prediksi"])
st.caption(
    f"Dihitung ulang dari model dan data pada aplikasi untuk {len(d24)} kabupaten/kota: "
    f"MAE {m['MAE']:.3f}, RMSE {m['RMSE']:.3f}, R² {m['R2']:.3f}."
)

t2, t3, t4 = st.tabs(["Sebaran galat", "Galat per provinsi", "XGBoost vs Random Forest per wilayah"])
d24["Galat"] = d24["AHH_Aktual"] - d24["AHH_Prediksi"]
d24["Galat_Abs"] = d24["Galat"].abs()

with t2:
    d24["Galat"] = d24["AHH_Aktual"] - d24["AHH_Prediksi"]
    fig_h = px.histogram(d24, x="Galat", nbins=40, labels={"Galat": "Galat (aktual dikurangi prediksi, tahun)"},
                         color_discrete_sequence=[PALET["xgb"]])
    fig_h.add_vline(x=0, line_dash="dash", line_color=PALET["naik"])
    rapikan(fig_h, 420, legenda_bawah=False)
    fig_h.update_layout(yaxis_title="Jumlah kabupaten/kota")
    st.plotly_chart(fig_h, width="stretch")
    lebih_rendah = int((d24["Galat"] > 0).sum())
    penjelasan_grafik(
        apa="sebaran galat prediksi (aktual dikurangi prediksi) pada seluruh kabupaten/kota data uji 2024.",
        cara_baca=(
            "Sumbu horizontal adalah besar galat dalam tahun dan sumbu vertikal adalah jumlah kabupaten/kota. Garis putus-putus di angka 0 "
            "berarti prediksi tepat sama dengan aktual. Batang di kanan garis berarti prediksi lebih rendah dari aktual, di kiri berarti lebih tinggi. "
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
        st.dataframe(uji[uji["Model"] != "XGBoost (default)"].set_index("Model").style.format("{:.3f}"), width="stretch")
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
                f"XGBoost lebih dekat pada {n_x} wilayah dan Random Forest pada {n_r} wilayah. Jumlah kemenangan ini bersifat deskriptif."
            ),
        )

st.caption(
    "Catatan: AHH sangat stabil antar tahun, sedangkan ketujuh indikator hanya menjelaskan sebagian variasi AHH "
    "antarwilayah. Hasil evaluasi ini menggambarkan kemampuan model memprediksi AHH dari indikator pada tahun yang "
    "memiliki AHH aktual. Estimasi 2025 belum dapat dievaluasi karena AHH aktual 2025 tidak tersedia dalam dataset penelitian."
)
