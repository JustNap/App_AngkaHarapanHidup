import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.hasil_input import ambil_hasil_input
from utils.konstanta import (
    DEF_NILAI_DASAR, FITUR, INDIKATOR, NAMA_PENDEK, NILAI_DASAR, STATUS_TAHUN, WARNA, label_hasil,
)
from utils.muat import muat_data
from utils.shap_hitung import narasi_shap, shap_global, shap_satu
from utils.tampil import banner_status, penjelasan_grafik, rapikan

MERAH = WARNA["naik"]    # menaikkan prediksi
BIRU = WARNA["turun"]    # menurunkan prediksi
ABU = WARNA["teks"]
HIJAU = WARNA["xgb"]


def arah_korelasi(rho):
    # Kalimat arah pengaruh dari korelasi Spearman antara nilai indikator dan kontribusi SHAP-nya
    if pd.isna(rho):
        return "tidak dapat ditentukan"
    if rho > 0.3:
        return "cenderung **menaikkan** prediksi AHH"
    if rho < -0.3:
        return "cenderung **menurunkan** prediksi AHH"
    return "tidak monoton atau pengaruhnya lemah"


df = muat_data()
sg = shap_global()

st.title("Explainable AI (SHAP)")
st.write(
    "SHAP menguraikan setiap prediksi AHH menjadi kontribusi masing-masing indikator. "
    "Kontribusi positif menaikkan prediksi dan kontribusi negatif menurunkannya."
)
with st.expander("Istilah penting", expanded=True):
    st.markdown(
        f"- {DEF_NILAI_DASAR}\n"
        "- **Kontribusi SHAP** adalah seberapa jauh satu indikator menaikkan (merah) atau menurunkan (biru) "
        "prediksi dari nilai dasar, dalam satuan tahun.\n"
        "- **Prediksi = nilai dasar + jumlah kontribusi tujuh indikator.** "
        "Untuk tahun 2025 yang belum memiliki AHH aktual, hasilnya disebut estimasi."
    )
st.caption(
    "SHAP menjelaskan apa yang dipelajari model, bukan hubungan sebab-akibat di dunia nyata. "
    "Nilai SHAP dihitung dengan TreeSHAP dan sama dengan hasil pada notebook."
)

tab_global, tab_dep, tab_lokal = st.tabs(
    ["Gambaran umum (global)", "Pengaruh tiap indikator", "Penjelasan satu wilayah"]
)


with tab_global:
    st.caption(
        "Analisis SHAP global menggunakan model XGBoost final "
        "yang dilatih dengan data 2022–2024. "
        "Penjelasan pada periode tersebut menggambarkan pola "
        "yang dipelajari model pada data latih, bukan hasil "
        "evaluasi pada data uji independen."
    )
    pilihan_data = st.selectbox(
        "Data yang dianalisis (model final)",
        ["2022 sampai 2024", "2022", "2023", "2024", "2025"],
        key="xai_global_tahun",
    )
    if pilihan_data == "2022 sampai 2024":
        sub = sg[sg["Tahun"] <= 2024]
    else:
        sub = sg[sg["Tahun"] == int(pilihan_data)]
    if pilihan_data == "2025":
        st.warning(
            "Data 2025 belum memiliki AHH aktual, sehingga SHAP di sini menjelaskan estimasi model, "
            "bukan hasil yang sudah terbukti sesuai dengan AHH aktual."
        )

    imp = pd.DataFrame(
        {"Fitur": FITUR, "Mean_Abs_SHAP": [sub[f"SHAP_{f}"].abs().mean() for f in FITUR]}
    ).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    imp["Persentase"] = imp["Mean_Abs_SHAP"] / imp["Mean_Abs_SHAP"].sum() * 100
    imp["Indikator"] = imp["Fitur"].map(NAMA_PENDEK)
    top = imp.head(3)

    
    st.markdown("#### Indikator mana yang paling berpengaruh?")
    fig_bar = go.Figure(
        go.Bar(
            y=imp["Indikator"],
            x=imp["Mean_Abs_SHAP"],
            orientation="h",
            marker_color=HIJAU,
            text=[f"{v:.2f} ({p:.0f}%)" for v, p in zip(imp["Mean_Abs_SHAP"], imp["Persentase"])],
            textposition="outside",
            hovertemplate="%{y}<br>Rata-rata |SHAP|: %{x:.3f} tahun<extra></extra>",
        )
    )
    rapikan(fig_bar, 380, legenda_bawah=False)
    fig_bar.update_layout(showlegend=False)
    fig_bar.update_yaxes(autorange="reversed", title="")
    fig_bar.update_xaxes(title="Rata-rata |SHAP| (tahun)", range=[0, float(imp["Mean_Abs_SHAP"].max()) * 1.25])
    st.plotly_chart(fig_bar, width="stretch")
    penjelasan_grafik(
        apa=(
            "besarnya rata-rata kontribusi absolut setiap indikator "
            "terhadap prediksi AHH, diurutkan dari yang terbesar."
        ),
        cara_baca=(
            "Satu batang adalah satu indikator. Makin panjang batang, "
            "makin besar rata-rata kontribusi absolut indikator "
            "terhadap prediksi AHH dalam satuan tahun. "
            "Angka dalam kurung menunjukkan proporsi kepentingan "
            "indikator terhadap total rata-rata nilai absolut SHAP "
            "ketujuh indikator."
        ),
        poin=(
            f"Tiga indikator teratas "
            f"({', '.join(r.Indikator for r in top.itertuples())}) "
            f"memiliki total proporsi kepentingan sebesar "
            f"{top['Persentase'].sum():.0f}%. "
            "Urutan ini menunjukkan pola yang dipelajari model, "
            "bukan hubungan sebab-akibat."
        ),
    )

    
    st.markdown("#### Ke arah mana pengaruh tiap indikator?")
    urut = imp["Fitur"].tolist()
    rng = np.random.default_rng(42)
    fig_sw = go.Figure()
    for i, f in enumerate(urut):
        pct = sub[f].rank(pct=True)
        y = i + rng.uniform(-0.3, 0.3, size=len(sub))
        fig_sw.add_trace(
            go.Scattergl(
                x=sub[f"SHAP_{f}"],
                y=y,
                mode="markers",
                marker=dict(
                    size=5,
                    color=pct,
                    colorscale=[[0, BIRU], [0.5, "#CBD5E1"], [1, MERAH]],
                    cmin=0,
                    cmax=1,
                    opacity=0.75,
                    showscale=(i == 0),
                    colorbar=dict(title="Nilai indikator", tickvals=[0, 1], ticktext=["Rendah", "Tinggi"], len=0.7),
                ),
                text=sub["Kabupaten_Kota"] + " (" + sub["Tahun"].astype(int).astype(str) + ")",
                customdata=np.stack([sub[f], sub[f"SHAP_{f}"]], axis=-1),
                hovertemplate="%{text}<br>Nilai: %{customdata[0]:.2f}<br>SHAP: %{customdata[1]:+.2f} tahun<extra></extra>",
                showlegend=False,
            )
        )
    fig_sw.add_vline(x=0, line_dash="dash", line_color=ABU)
    rapikan(fig_sw, 520, legenda_bawah=False)
    fig_sw.update_yaxes(
        tickmode="array", tickvals=list(range(len(urut))), ticktext=[NAMA_PENDEK[f] for f in urut],
        autorange="reversed", title="",
    )
    fig_sw.update_xaxes(title="Nilai SHAP (kontribusi terhadap prediksi AHH, tahun)")
    st.plotly_chart(fig_sw, width="stretch")

    f1 = urut[0]
    rho1 = sub[f1].corr(sub[f"SHAP_{f1}"], method="spearman")
    penjelasan_grafik(
        apa="sebaran pengaruh setiap indikator pada seluruh kabupaten/kota dan tahun yang dipilih, beserta arahnya.",
        cara_baca=(
            "Satu titik adalah satu kabupaten/kota pada satu tahun. Posisi horizontal adalah nilai SHAP: ke kanan "
            "(positif) menaikkan prediksi, ke kiri (negatif) menurunkannya, dan garis putus-putus di angka 0 berarti "
            "tidak berpengaruh. Warna titik adalah nilai indikator itu: biru rendah, merah tinggi "
            "(berdasarkan peringkat di antara seluruh data)."
        ),
        poin=(
            f"Pada indikator teratas ({NAMA_PENDEK[f1]}), nilai yang makin tinggi {arah_korelasi(rho1)} "
            f"(korelasi Spearman {rho1:+.2f}). Titik yang menyebar lebar berarti pengaruhnya berbeda-beda antarwilayah."
        ),
    )
    with st.expander("Hal yang perlu diperhatikan saat membaca SHAP"):
        st.markdown(
            "- PDRB pada data ini adalah PDRB total, bukan per kapita, sehingga mencerminkan ukuran dan tingkat "
            "urbanisasi wilayah.\n"
            "- Indikator yang saling berkorelasi kuat (misalnya HLS dan RLS) dapat membagi kontribusinya, sehingga "
            "peringkat tidak boleh dibaca terlalu kaku.\n"
            "- Model mempelajari pola antarwilayah. Wilayah dengan kondisi yang sangat berbeda (misalnya wilayah "
            "Papua) dapat memengaruhi arah pengaruh indikator tertentu."
        )


with tab_dep:
    st.caption(
        "Analisis menggunakan model XGBoost final "
        "pada data tahun 2022–2024."
    )
    st.write("Pilih satu indikator untuk melihat bagaimana kontribusinya berubah mengikuti nilainya.")
    d1, d2, d3 = st.columns([2, 2, 1.3])
    fitur_pilih = d1.selectbox("Indikator", FITUR, format_func=lambda f: INDIKATOR[f]["nama"], key="xai_dep_fitur")
    warna_opsi = ["Tahun"] + [f for f in FITUR if f != fitur_pilih]
    warna_pilih = d2.selectbox(
        "Warna titik menurut", warna_opsi,
        format_func=lambda f: "Tahun" if f == "Tahun" else INDIKATOR[f]["nama"],
        key="xai_dep_warna",
    )
    skala_log = d3.checkbox("Skala log (sumbu x)", value=(fitur_pilih in ("PDRB",)), key=f"xai_dep_log_{fitur_pilih}")

    sub_dep = sg[sg["Tahun"] <= 2024].copy()
    sub_dep["Label"] = sub_dep["Kabupaten_Kota"] + " (" + sub_dep["Tahun"].astype(int).astype(str) + ")"
    sub_dep["SHAP"] = sub_dep[f"SHAP_{fitur_pilih}"]
    label_x = f"{INDIKATOR[fitur_pilih]['nama']} ({INDIKATOR[fitur_pilih]['satuan']})"

    if warna_pilih == "Tahun":
        sub_dep["Warna"] = sub_dep["Tahun"].astype(int).astype(str)
        fig_dep = px.scatter(
            sub_dep, x=fitur_pilih, y="SHAP", color="Warna", hover_name="Label",
            color_discrete_sequence=[WARNA["abu"], HIJAU, MERAH],
            labels={"Warna": "Tahun", fitur_pilih: label_x, "SHAP": "Nilai SHAP (tahun)"},
        )
    else:
        sub_dep["Warna"] = sub_dep[warna_pilih].rank(pct=True)
        fig_dep = px.scatter(
            sub_dep, x=fitur_pilih, y="SHAP", color="Warna", hover_name="Label",
            color_continuous_scale=[[0, BIRU], [0.5, "#CBD5E1"], [1, MERAH]],
            labels={"Warna": INDIKATOR[warna_pilih]["nama"], fitur_pilih: label_x, "SHAP": "Nilai SHAP (tahun)"},
        )
        fig_dep.update_coloraxes(colorbar=dict(title=NAMA_PENDEK[warna_pilih], tickvals=[0, 1], ticktext=["Rendah", "Tinggi"]))

    fig_dep.add_hline(y=0, line_dash="dash", line_color=ABU)
    fig_dep.update_traces(marker=dict(size=6, opacity=0.75))
    rapikan(fig_dep, 520)
    if skala_log:
        fig_dep.update_xaxes(type="log")
    st.plotly_chart(fig_dep, width="stretch")

    rho = sub_dep[fitur_pilih].corr(sub_dep["SHAP"], method="spearman")
    penjelasan_grafik(
        apa=f"hubungan antara nilai {NAMA_PENDEK[fitur_pilih]} dan kontribusinya terhadap prediksi AHH (data 2022 sampai 2024).",
        cara_baca=(
            "Sumbu horizontal adalah nilai indikator dan sumbu vertikal adalah nilai SHAP-nya. Titik di atas garis nol "
            "menaikkan prediksi, titik di bawahnya menurunkan. Pola titik yang naik dari kiri ke kanan berarti nilai "
            "yang makin tinggi menaikkan prediksi. Warna titik membantu melihat apakah indikator lain ikut memengaruhi."
        ),
        poin=(
            f"Korelasi (Spearman) antara nilai {NAMA_PENDEK[fitur_pilih]} dan kontribusi SHAP-nya adalah {rho:+.2f}: "
            f"semakin tinggi nilainya, model {arah_korelasi(rho)}. Ini pola yang dipelajari model, bukan sebab-akibat."
        ),
    )



def gambar_waterfall(base, sv, nilai, pred, label_akhir):
    urut = np.argsort(-np.abs(sv))
    label = [f"{NAMA_PENDEK[FITUR[j]]} = {nilai[FITUR[j]]:,.2f}" for j in urut]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=["absolute"] + ["relative"] * len(urut) + ["total"],
            y=[NILAI_DASAR] + label + [f"{label_akhir.capitalize()} akhir"],
            x=[base] + [float(sv[j]) for j in urut] + [pred],
            text=[f"{base:.2f}"] + [f"{sv[j]:+.2f}" for j in urut] + [f"{pred:.2f}"],
            textposition="outside",
            increasing=dict(marker=dict(color=MERAH)),
            decreasing=dict(marker=dict(color=BIRU)),
            totals=dict(marker=dict(color=ABU)),
            connector=dict(line=dict(color="#CBD5E1")),
            hovertemplate="%{y}<br>%{text}<extra></extra>",
        )
    )
    batas = [base, pred] + [
        base + float(v)
        for v in np.cumsum(sv[urut])
    ]
    lo, hi = min(batas), max(batas)
    pad = max((hi - lo) * 0.25, 0.3)
    rapikan(fig, 460, legenda_bawah=False)
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(title="AHH (tahun), sumbu tidak dimulai dari nol", range=[lo - pad, hi + pad])
    return fig


def gambar_force(base, sv, nilai, pred, label_akhir):
    # Force plot: indikator yang menaikkan (merah) mendorong ke kanan, yang menurunkan (biru) ke kiri
    pos = sorted([(f, float(v)) for f, v in zip(FITUR, sv) if v > 0], key=lambda t: -t[1])
    neg = sorted([(f, float(v)) for f, v in zip(FITUR, sv) if v < 0], key=lambda t: t[1])
    total_neg = sum(abs(v) for _, v in neg)
    awal = base - total_neg
    rentang_total = sum(v for _, v in pos) + total_neg

    fig = go.Figure()
    x0 = awal
    for f, v in pos:
        teks = f"{NAMA_PENDEK[f]}<br>{nilai[f]:,.2f}" if v > 0.06 * rentang_total else ""
        fig.add_trace(go.Bar(
            y=[""], x=[v], base=x0, orientation="h", marker=dict(color=MERAH, line=dict(color="white", width=1)),
            text=teks, textposition="inside", insidetextanchor="middle", textfont=dict(color="white", size=11),
            hovertemplate=f"{NAMA_PENDEK[f]} = {nilai[f]:,.2f}<br>Kontribusi: {v:+.2f} tahun<extra></extra>",
            showlegend=False,
        ))
        x0 += v
    x1 = x0
    for f, v in neg:
        teks = f"{NAMA_PENDEK[f]}<br>{nilai[f]:,.2f}" if abs(v) > 0.06 * rentang_total else ""
        fig.add_trace(go.Bar(
            y=[""], x=[abs(v)], base=x1, orientation="h", marker=dict(color=BIRU, line=dict(color="white", width=1)),
            text=teks, textposition="inside", insidetextanchor="middle", textfont=dict(color="white", size=11),
            hovertemplate=f"{NAMA_PENDEK[f]} = {nilai[f]:,.2f}<br>Kontribusi: {v:+.2f} tahun<extra></extra>",
            showlegend=False,
        ))
        x1 += abs(v)

    fig.add_vline(x=base, line_dash="dot", line_color=ABU)
    fig.add_annotation(x=base, y=0, yref="paper", yshift=-48, text=f"{NILAI_DASAR}<br><b>{base:.2f}</b>",
                       showarrow=False, font=dict(color=ABU))
    fig.add_annotation(x=pred, y=1, yref="paper", yshift=26, text=f"{label_akhir.capitalize()}<br><b>{pred:.2f}</b>",
                       showarrow=False)
    lo = min(awal, base) - 0.2 * rentang_total - 0.2
    hi = max(x1, pred) + 0.2 * rentang_total + 0.2
    rapikan(fig, 280, legenda_bawah=False)
    fig.update_layout(barmode="overlay", showlegend=False, margin=dict(l=10, r=10, t=60, b=85))
    fig.update_xaxes(title="AHH (tahun)", range=[lo, hi])
    fig.update_yaxes(visible=False)
    return fig


def tampilkan_penjelasan(nilai, tahun, label, aktual=None):
    hasil = shap_satu(nilai, tahun)
    sv, base, pred = hasil["sv"], hasil["base"], hasil["pred"]
    if hasil["selisih_additivity"] > 1e-3:
        st.error("Jumlah kontribusi SHAP tidak sama dengan prediksi model. Periksa model dan data.")
        return

    kata = label_hasil(tahun)
    st.markdown(f"#### {label}")
    banner_status(tahun, aktual is not None)
    st.caption(
        f"Model: {'final (dilatih 2022 sampai 2024)' if hasil['model'] == 'final' else 'uji (dilatih 2022 sampai 2023)'}. "
        "Nilai dasar dapat berbeda antarmodel karena masing-masing model memiliki struktur dan distribusi data latih yang berbeda."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(
        NILAI_DASAR,
        f"{base:.2f} tahun",
        help="Nilai dasar TreeSHAP yang menjadi titik awal penjelasan prediksi model."
    )
    c2.metric("Jumlah kontribusi indikator", f"{float(sv.sum()):+.2f} tahun", help="Jumlah kontribusi SHAP ketujuh indikator.")
    c3.metric(f"AHH {kata}", f"{pred:.2f} tahun")
    st.caption(f"{kata.capitalize()} = nilai dasar + jumlah kontribusi tujuh indikator.")
    if aktual is not None:
        residual = aktual - pred
        galat_absolut = abs(residual)

        st.caption(
            f"AHH aktual: {aktual:.2f} tahun. "
            f"Residual (aktual - prediksi): {residual:+.2f} tahun. "
            f"Galat absolut: {galat_absolut:.2f} tahun."
        )

    st.info(narasi_shap(base, sv, pred, kata))

    terbesar = int(np.argmax(np.abs(sv)))
    poin_terbesar = (
        f"Indikator dengan pengaruh terbesar adalah {NAMA_PENDEK[FITUR[terbesar]]} "
        f"({sv[terbesar]:+.2f} tahun, nilai {nilai[FITUR[terbesar]]:,.2f})."
    )
    t_w, t_f, t_t = st.tabs(["Waterfall", "Force plot", "Tabel kontribusi"])

    with t_w:
        st.plotly_chart(gambar_waterfall(base, sv, nilai, pred, kata), width="stretch")
        penjelasan_grafik(
            apa=f"bagaimana tujuh indikator menggeser {kata} dari nilai dasar ke hasil akhir untuk wilayah ini.",
            cara_baca=(
                "Baca dari atas ke bawah. Batang abu-abu paling atas adalah nilai dasar. Batang merah menaikkan "
                f"{kata} dan batang biru menurunkannya; panjang batang adalah besar pengaruhnya dalam tahun, dan "
                f"angka di sampingnya adalah kontribusinya. Batang abu-abu paling bawah adalah {kata} akhir."
            ),
            poin=poin_terbesar,
        )
    with t_f:
        st.plotly_chart(gambar_force(base, sv, nilai, pred, kata), width="stretch")
        penjelasan_grafik(
            apa="ringkasan satu baris tentang indikator yang mendorong prediksi naik atau turun dari nilai dasar.",
            cara_baca=(
                "Garis putus-putus menandai nilai dasar. "
                "Blok merah menunjukkan kontribusi yang menaikkan prediksi "
                "dan blok biru menunjukkan kontribusi yang menurunkan prediksi. "
                "Lebar blok menunjukkan besarnya kontribusi masing-masing indikator. "
                "Hasil akhir ditunjukkan oleh label prediksi di atas grafik. "
                "Arahkan kursor pada blok untuk melihat nilai kontribusinya."
            ),
            poin=poin_terbesar,
        )
    with t_t:
        tabel = pd.DataFrame(
            {
                "Indikator": [INDIKATOR[f]["nama"] for f in FITUR],
                "Nilai": [nilai[f] for f in FITUR],
                "Satuan": [INDIKATOR[f]["satuan"] for f in FITUR],
                "Kontribusi SHAP (tahun)": [float(v) for v in sv],
                "Pengaruh": [
                    "Menaikkan prediksi" if v > 0
                    else "Menurunkan prediksi" if v < 0
                    else "Tidak menggeser prediksi"
                    for v in sv
                ],
            }
        )
        tabel["_u"] = np.abs(tabel["Kontribusi SHAP (tahun)"])
        tabel = tabel.sort_values("_u", ascending=False).drop(columns="_u")
        st.dataframe(
            tabel, hide_index=True, width="stretch",
            column_config={
                "Nilai": st.column_config.NumberColumn(format="%.2f"),
                "Kontribusi SHAP (tahun)": st.column_config.NumberColumn(format="%+.3f"),
            },
        )
        st.caption("Tabel diurutkan dari pengaruh terbesar. Isinya sama dengan grafik waterfall.")

    st.caption("Penjelasan ini menggambarkan perilaku model untuk kombinasi indikator tersebut, bukan hubungan sebab-akibat.")


def aktual_atau_none(nilai):
    return None if pd.isna(nilai) else float(nilai)


with tab_lokal:
    h_in = ambil_hasil_input()
    ada_input = not h_in.empty
    run = st.session_state.get("run_terakhir")
    sumber = st.radio(
        "Sumber data yang dijelaskan",
        ["Wilayah dan tahun (data tersedia)", "Hasil input saya"],
        horizontal=True,
        index=1 if (ada_input and run) else 0,
        key="xai_sumber",
    )

    if sumber == "Hasil input saya":
        if not ada_input:
            st.info("Belum ada hasil input. Isi nilai indikator pada halaman Input Data lalu tekan Hitung prediksi atau Jalankan prediksi.")
            st.page_link("halaman/pilih_wilayah.py", label="Ke halaman Input Data")
        else:
            h_in = h_in.copy()
            h_in["Label"] = (
                "#" + h_in["ID"].astype(str) + " | " + h_in["Kabupaten_Kota"] + " | "
                + h_in["Tahun"].astype(int).astype(str) + " | " + h_in["Sumber"]
            )
            opsi = h_in["Label"].tolist()
            awal = opsi.index(h_in[h_in["ID"] == run["ids"][0]]["Label"].iloc[0]) if run else len(opsi) - 1
            pilih = st.selectbox("Pilih hasil input", opsi, index=awal, key="xai_pilih_input")
            r = h_in[h_in["Label"] == pilih].iloc[0]
            tahun = int(r["Tahun"])
            tampilkan_penjelasan(
                {f: float(r[f]) for f in FITUR}, tahun,
                f"{r['Sumber']}: {r['Kabupaten_Kota']}, {r['Provinsi']}, {tahun}",
                aktual=aktual_atau_none(r["AHH_Aktual"]),
            )
    else:
        daftar_provinsi = sorted(df["Provinsi"].unique())
        daftar_tahun = sorted(int(t) for t in df["Tahun"].unique())
        l1, l2, l3 = st.columns(3)
        prov = l1.selectbox("Provinsi", daftar_provinsi, key="xai_prov")
        daftar_kab = sorted(df.loc[df["Provinsi"] == prov, "Kabupaten_Kota"].unique())
        kab = l2.selectbox("Kabupaten/Kota", daftar_kab, key="xai_kab")
        thn = l3.selectbox(
            "Tahun", daftar_tahun, index=daftar_tahun.index(2025), key="xai_tahun",
            format_func=lambda t: f"{t} ({STATUS_TAHUN.get(t, '')})",
        )
        baris = df[
            (df["Provinsi"] == prov)
            & (df["Kabupaten_Kota"] == kab)
            & (df["Tahun"] == thn)
        ].iloc[0]
        tampilkan_penjelasan(
            baris[FITUR].to_dict(), int(thn), f"{kab}, {prov}, {int(thn)} ({STATUS_TAHUN[int(thn)]})",
            aktual=aktual_atau_none(baris["AHH_Aktual"]),
        )
