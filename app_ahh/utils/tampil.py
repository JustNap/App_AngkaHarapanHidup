# Komponen tampilan yang dipakai di beberapa halaman: metrik dua model dan evaluasi wilayah pilihan.
import numpy as np
import pandas as pd
import streamlit as st

from utils.muat import hitung_metrik, rf_tersedia

NAMA_XGB = "XGBoost"
NAMA_RF = "Random Forest (baseline)"


def metrik_dua_model(df):
    # Metrik pada baris yang memiliki AHH aktual. Mengembalikan DataFrame (satu baris per model).
    ada = df.dropna(subset=["AHH_Aktual"])
    baris = []
    for nama, kol in ((NAMA_XGB, "AHH_Prediksi"), (NAMA_RF, "AHH_Prediksi_RF")):
        if kol not in ada.columns or ada.empty or ada[kol].isna().any():
            continue
        m = hitung_metrik(ada["AHH_Aktual"], ada[kol])
        baris.append(
            {
                "Model": nama,
                "Jumlah wilayah": len(ada),
                "MAE (tahun)": m["MAE"],
                "RMSE (tahun)": m["RMSE"],
                "R²": m["R2"] if len(ada) >= 2 else np.nan,
                "MAPE (%)": m["MAPE"],
            }
        )
    return pd.DataFrame(baris)


def tampilkan_metrik_dua_model(df, catatan=True):
    t = metrik_dua_model(df)
    if t.empty:
        return
    styler = (
        t.set_index("Model")
        .style.format({"Jumlah wilayah": "{:.0f}", "MAE (tahun)": "{:.3f}", "RMSE (tahun)": "{:.3f}", "R²": "{:.3f}", "MAPE (%)": "{:.2f}"}, na_rep="-")
        .highlight_min(subset=["MAE (tahun)", "RMSE (tahun)", "MAPE (%)"], color="#D1FAE5")
        .highlight_max(subset=["R²"], color="#D1FAE5")
    )
    st.dataframe(styler, width="stretch")
    if catatan:
        st.caption(
            "Sel hijau menandai nilai terbaik. MAE, RMSE, dan MAPE: makin kecil makin baik. R²: makin besar makin baik. "
            "R² tidak dapat dihitung untuk satu wilayah, dan pada kelompok kecil nilainya tidak stabil."
        )


def tabel_satu_wilayah(baris):
    # Rincian galat untuk satu wilayah (baris: Series dengan AHH_Aktual, AHH_Prediksi, AHH_Prediksi_RF)
    data = []
    for nama, kol in ((NAMA_XGB, "AHH_Prediksi"), (NAMA_RF, "AHH_Prediksi_RF")):
        if kol not in baris.index or pd.isna(baris[kol]):
            continue
        galat = float(baris[kol] - baris["AHH_Aktual"])
        data.append(
            {
                "Model": nama,
                "Prediksi (tahun)": float(baris[kol]),
                "Galat (prediksi - aktual)": galat,
                "Galat absolut (tahun)": abs(galat),
                "Galat persentase (%)": abs(galat) / float(baris["AHH_Aktual"]) * 100,
            }
        )
    return pd.DataFrame(data)


def tampilkan_satu_wilayah(baris):
    t = tabel_satu_wilayah(baris)
    if t.empty:
        return
    st.dataframe(
        t.set_index("Model").style.format(
            {"Prediksi (tahun)": "{:.2f}", "Galat (prediksi - aktual)": "{:+.2f}", "Galat absolut (tahun)": "{:.2f}", "Galat persentase (%)": "{:.2f}"}
        ),
        width="stretch",
    )
    st.caption(
        "Untuk satu wilayah, MAE dan RMSE sama dengan galat absolut, dan MAPE sama dengan galat persentase. "
        "R² tidak dapat dihitung karena membutuhkan beberapa wilayah."
    )
    if len(t) == 2:
        a, b = t.iloc[0]["Galat absolut (tahun)"], t.iloc[1]["Galat absolut (tahun)"]
        if abs(a - b) < 0.005:
            st.info("Kedua model memiliki galat yang hampir sama pada wilayah ini.")
        else:
            lebih_dekat = t.iloc[0]["Model"] if a < b else t.iloc[1]["Model"]
            st.info(f"Pada wilayah ini, {lebih_dekat} lebih dekat ke AHH aktual (selisih galat {abs(a - b):.2f} tahun).")


def evaluasi_pilihan(df, kolom_label, kunci):
    # Evaluasi untuk wilayah yang dipilih pengguna (satu atau beberapa). df harus memuat kolom_label.
    ada = df.dropna(subset=["AHH_Aktual"])
    if ada.empty:
        st.info("Tidak ada baris dengan AHH aktual, sehingga evaluasi belum dapat dihitung.")
        return
    pilihan = st.multiselect(
        "Pilih satu atau beberapa wilayah", sorted(ada[kolom_label].unique()), key=kunci,
        help="Pilih satu wilayah untuk melihat galatnya, atau beberapa wilayah untuk menghitung MAE, RMSE, dan R² kelompok tersebut.",
    )
    if not pilihan:
        st.caption("Belum ada wilayah dipilih.")
        return
    sub = ada[ada[kolom_label].isin(pilihan)]
    if len(sub) == 1:
        tampilkan_satu_wilayah(sub.iloc[0])
    else:
        tampilkan_metrik_dua_model(sub)
        if len(sub) < 10:
            st.caption("Kelompok kurang dari 10 wilayah: R² tidak stabil, gunakan MAE dan RMSE.")


def perbandingan_estimasi(df):
    # Ringkasan perbedaan antar model pada baris tanpa AHH aktual (misalnya 2025)
    if "AHH_Prediksi_RF" not in df.columns or df["AHH_Prediksi_RF"].isna().all():
        return None
    selisih = df["AHH_Prediksi"] - df["AHH_Prediksi_RF"]
    return {"rata2": float(selisih.mean()), "mae_antar_model": float(selisih.abs().mean()), "maks": float(selisih.abs().max())}


# ======================================================================= Komponen tampilan bersama
def banner_status(tahun, ada_aktual):
    """Satu pesan status yang sama di semua halaman: apakah hasil ini bisa diuji terhadap AHH aktual."""
    tahun = int(tahun)
    if not ada_aktual:
        if tahun >= 2025:
            st.warning(
                f"**Estimasi {tahun}.** AHH aktual belum terbit, sehingga kesesuaian hasil ini belum dapat diuji. "
                "Gunakan sebagai gambaran dari model, bukan angka resmi BPS."
            )
        else:
            st.info(
                f"**Tahun {tahun} tanpa AHH aktual pada data ini.** Hasil model ditampilkan, tetapi kesesuaiannya "
                "belum dapat dinilai karena tidak ada pembanding."
            )
    elif tahun >= 2025:
        st.info(
            f"**Tahun {tahun} dengan AHH aktual dari pengguna.** Perbandingan hanya adil bila AHH aktual satu seri "
            "dengan data pelatihan (AHH kabupaten/kota, rata-rata laki-laki dan perempuan)."
        )
    elif tahun == 2024:
        st.success(
            "**Hasil uji 2024.** Model dilatih tanpa data tahun ini, sehingga galat prediksi terhadap AHH aktual BPS "
            "menggambarkan kemampuan prediksi yang sebenarnya."
        )
    else:
        st.info(
            f"**Data latih {tahun}.** Model sudah melihat data ini saat dilatih, sehingga galat cenderung lebih kecil "
            "daripada kemampuan prediksi yang sebenarnya."
        )


def penjelasan_grafik(apa, cara_baca, poin=None, terbuka=True):
    """Penjelasan tiga bagian di bawah grafik: apa yang ditunjukkan, cara membaca, dan poin utamanya."""
    with st.expander("Cara membaca grafik ini", expanded=terbuka):
        st.markdown(f"**Grafik ini menunjukkan:** {apa}")
        st.markdown(f"**Cara membaca:** {cara_baca}")
        if poin:
            st.markdown(f"**Poin utama:** {poin}")


def rapikan(fig, tinggi=450, legenda_bawah=True):
    """Tata letak plotly yang seragam untuk semua grafik."""
    fig.update_layout(
        height=tinggi,
        font=dict(size=13),
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", y=-0.18 if legenda_bawah else 1.08, x=0),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.25)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.25)", zeroline=False)
    return fig
