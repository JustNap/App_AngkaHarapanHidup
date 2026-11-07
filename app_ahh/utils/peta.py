# Peta sebaran (choropleth). Membutuhkan data/kabupaten_kota_indonesia.geojson (lihat PETUNJUK_PETA.md).
import json

import plotly.express as px
import streamlit as st

from utils.muat import DATA

BERKAS = DATA / "kabupaten_kota_indonesia.geojson"

PESAN_TIDAK_ADA = (
    "Berkas peta `data/kabupaten_kota_indonesia.geojson` belum ada. Peta akan tampil setelah berkas itu disiapkan. "
    "Langkah lengkapnya ada pada berkas `PETUNJUK_PETA.md` di folder aplikasi."
)


def peta_tersedia():
    return BERKAS.exists()


@st.cache_data
def muat_geojson():
    with open(BERKAS, encoding="utf-8") as f:
        return json.load(f)


def nama_di_peta():
    return {f["properties"]["Kabupaten_Kota"] for f in muat_geojson()["features"]}


def buat_peta(df, kolom, judul_warna, divergen=False, rentang=None, hover=None, tinggi=620):
    # df: satu baris per kabupaten/kota (kolom Kabupaten_Kota dan kolom nilai)
    gj = muat_geojson()
    fig = px.choropleth(
        df,
        geojson=gj,
        locations="Kabupaten_Kota",
        featureidkey="properties.Kabupaten_Kota",
        color=kolom,
        color_continuous_scale="RdBu_r" if divergen else "Viridis",
        range_color=rentang,
        hover_name="Kabupaten_Kota",
        hover_data=hover or {},
        labels={kolom: judul_warna},
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_traces(marker_line_width=0.3, marker_line_color="white")
    fig.update_layout(height=tinggi, margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(title=judul_warna))
    return fig
