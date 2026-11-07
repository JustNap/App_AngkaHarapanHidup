# Menyiapkan GeoJSON batas kabupaten/kota untuk aplikasi dari shapefile.
#
# Sumber batas wilayah: https://github.com/Alf-Anas/batas-administrasi-indonesia (folder Kab_Kota).
# Langkah singkat:
#   1. Unduh tiga berkas "Kab_Kota SHP.7z.001", ".002", ".003" dari folder Kab_Kota (jangan unduh seluruh repositori).
#   2. Ekstrak dengan 7-Zip (buka berkas .001). Hasilnya Kab_Kota.shp dan berkas pendampingnya.
#   3. Pasang pustaka: pip install -r requirements.txt
#   4. Jalankan:
#        python skrip/siapkan_geojson.py --shp Kab_Kota.shp ^
#               --dataset data/dataset_indikator_2025.csv --keluar data/kabupaten_kota_indonesia.geojson
#
# Skrip ini: (a) mencocokkan nama wilayah pada peta dengan nama pada dataset BPS, (b) menyederhanakan geometri agar
# ringan, (c) membuang pulau yang sangat kecil (tidak terlihat pada skala nasional), dan (d) menulis GeoJSON.
import argparse
import os
import re

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon

# Nama pada dataset BPS -> nama pada peta (penulisan resmi yang berbeda)
PETA = {
    "Kepulauan Seribu": "Administrasi Kepulauan Seribu",
    "Kota Jakarta Barat": "Kota Administrasi Jakarta Barat",
    "Kota Jakarta Pusat": "Kota Administrasi Jakarta Pusat",
    "Kota Jakarta Selatan": "Kota Administrasi Jakarta Selatan",
    "Kota Jakarta Timur": "Kota Administrasi Jakarta Timur",
    "Kota Jakarta Utara": "Kota Administrasi Jakarta Utara",
    "Kota Padangsidimpuan": "Kota Padang Sidempuan",
    "Maluku Tenggara Barat": "Kepulauan Tanimbar",
    "Mamuju Utara": "Pasangkayu",
    "Pangkajene dan Kepulauan": "Pangkajene Kepulauan",
    "Siau Tagulandang Biaro": "Kepulauan Siau Tagulandang Biaro",
    "Toba Samosir": "Toba",
}


def kunci(teks):
    return re.sub(r"[^a-z0-9]", "", str(teks).lower())


def bersihkan(geom, min_luas):
    # Membuang bagian poligon yang sangat kecil, tetapi selalu mempertahankan bagian terbesar
    bagian = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    terbesar = max(bagian, key=lambda p: p.area)
    simpan = [p for p in bagian if p.area >= min_luas or p is terbesar]
    return simpan[0] if len(simpan) == 1 else MultiPolygon(simpan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", required=True, help="Jalur Kab_Kota.shp")
    ap.add_argument("--dataset", required=True, help="CSV dataset dengan kolom Kabupaten_Kota dan Provinsi")
    ap.add_argument("--keluar", required=True, help="Jalur GeoJSON keluaran")
    ap.add_argument("--toleransi", type=float, default=0.005, help="Toleransi penyederhanaan (derajat)")
    ap.add_argument("--min_luas", type=float, default=2e-5, help="Luas minimum bagian poligon yang dipertahankan")
    a = ap.parse_args()

    peta = gpd.read_file(a.shp)
    kolom_nama = next(c for c in ("KAB_KOTA", "WADMKK", "NAMOBJ") if c in peta.columns)
    peta = peta[[kolom_nama, "geometry"]].rename(columns={kolom_nama: "NAMA_PETA"})
    peta["geometry"] = peta.geometry.map(shapely.force_2d)      # buang dimensi Z bila ada (bawaan beberapa shapefile)
    print(f"Peta: {len(peta)} wilayah, CRS {peta.crs}")

    data = pd.read_csv(a.dataset)[["Kabupaten_Kota", "Provinsi"]].drop_duplicates("Kabupaten_Kota")
    data["NAMA_PETA"] = data["Kabupaten_Kota"].map(lambda n: PETA.get(n, n))
    data["k"] = data["NAMA_PETA"].map(kunci)
    peta["k"] = peta["NAMA_PETA"].map(kunci)

    gabung = data.merge(peta, on="k", how="outer", indicator=True)
    tanpa_peta = gabung[gabung["_merge"] == "left_only"]["Kabupaten_Kota"].tolist()
    tanpa_data = gabung[gabung["_merge"] == "right_only"]["NAMA_PETA_y"].tolist()
    print(f"Cocok: {(gabung['_merge'] == 'both').sum()} | hanya di dataset: {len(tanpa_peta)} | hanya di peta: {len(tanpa_data)}")
    if tanpa_peta or tanpa_data:
        print("Belum cocok (tambahkan ke kamus PETA):")
        print("  di dataset:", tanpa_peta)
        print("  di peta   :", tanpa_data)
        raise SystemExit(1)

    hasil = gabung[["Kabupaten_Kota", "Provinsi", "geometry"]]
    hasil = gpd.GeoDataFrame(hasil, geometry="geometry", crs=peta.crs).to_crs(4326)
    hasil["geometry"] = hasil.geometry.simplify(a.toleransi, preserve_topology=True).map(lambda g: bersihkan(g, a.min_luas))
    assert hasil.geometry.is_valid.all() and (~hasil.geometry.is_empty).all()
    hasil.to_file(a.keluar, driver="GeoJSON", COORDINATE_PRECISION=4)
    print(f"Tersimpan: {a.keluar} ({os.path.getsize(a.keluar) / 1e6:.2f} MB, {len(hasil)} wilayah)")


if __name__ == "__main__":
    main()
