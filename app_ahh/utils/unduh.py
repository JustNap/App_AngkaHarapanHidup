# Pembuatan berkas unduhan: gambar (PNG), Excel, dan laporan PDF.
# Gambar dibuat dengan matplotlib agar tidak membutuhkan browser tambahan.
import io
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.konstanta import FITUR, INDIKATOR, NAMA_PENDEK, CATATAN_SERI_AHH, DEF_NILAI_DASAR, NILAI_DASAR
from utils.muat import muat_config

TEAL = "#0F766E"
MERAH = "#E11D48"
BIRU = "#2563EB"
ABU = "#64748B"


# ======================================================================= Tabel
def siapkan_tabel(df):
    # Tabel hasil dengan judul kolom yang mudah dibaca
    kolom = ["Kabupaten_Kota", "Provinsi", "Tahun", "Jenis"] + FITUR + ["AHH_Aktual", "AHH_Prediksi", "Selisih"]
    if "AHH_Prediksi_RF" in df.columns and df["AHH_Prediksi_RF"].notna().any():
        kolom += ["AHH_Prediksi_RF", "Selisih_RF"]
    t = df[kolom].copy()
    nama = {
        "Kabupaten_Kota": "Kabupaten/Kota",
        "Jenis": "Jenis data",
        "AHH_Aktual": "AHH aktual (tahun)",
        "AHH_Prediksi": "AHH prediksi (tahun)",
        "Selisih": "Galat (prediksi - aktual)",
        "AHH_Prediksi_RF": "AHH prediksi Random Forest (tahun)",
        "Selisih_RF": "Galat Random Forest (prediksi - aktual)",
    }
    for f in FITUR:
        nama[f] = f"{INDIKATOR[f]['nama']} ({INDIKATOR[f]['satuan']})"
    return t.rename(columns=nama)


def ringkasan_df(df):
    baris = [
        ("Jumlah baris", len(df)),
        ("Jumlah kabupaten/kota", df["Kabupaten_Kota"].nunique()),
        ("Tahun", ", ".join(str(t) for t in sorted(df["Tahun"].astype(int).unique()))),
        ("Rata-rata AHH prediksi (tahun)", round(float(df["AHH_Prediksi"].mean()), 3)),
        ("AHH prediksi terendah (tahun)", round(float(df["AHH_Prediksi"].min()), 3)),
        ("AHH prediksi tertinggi (tahun)", round(float(df["AHH_Prediksi"].max()), 3)),
    ]
    ada = df.dropna(subset=["AHH_Aktual"])
    baris.append(("Baris dengan AHH aktual", len(ada)))
    if len(ada) >= 2:
        galat = ada["AHH_Prediksi"] - ada["AHH_Aktual"]
        ss_tot = float(((ada["AHH_Aktual"] - ada["AHH_Aktual"].mean()) ** 2).sum())
        r2 = 1 - float((galat ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
        baris += [
            ("MAE (tahun)", round(float(galat.abs().mean()), 3)),
            ("RMSE (tahun)", round(float(np.sqrt((galat ** 2).mean())), 3)),
            ("R2", round(r2, 3)),
        ]
        if "AHH_Prediksi_RF" in ada.columns and ada["AHH_Prediksi_RF"].notna().all():
            g2 = ada["AHH_Prediksi_RF"] - ada["AHH_Aktual"]
            r2_rf = 1 - float((g2 ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
            baris += [
                ("MAE Random Forest / baseline (tahun)", round(float(g2.abs().mean()), 3)),
                ("RMSE Random Forest / baseline (tahun)", round(float(np.sqrt((g2 ** 2).mean())), 3)),
                ("R2 Random Forest / baseline", round(r2_rf, 3)),
            ]
    if "AHH_Prediksi_RF" in df.columns and df["AHH_Prediksi_RF"].notna().any():
        baris.insert(6, ("Rata-rata AHH prediksi Random Forest (tahun)", round(float(df["AHH_Prediksi_RF"].mean()), 3)))
    return pd.DataFrame(baris, columns=["Keterangan", "Nilai"])


def per_provinsi_df(df):
    g = df.groupby(["Provinsi", "Tahun"]).agg(
        Jumlah_Wilayah=("Kabupaten_Kota", "count"),
        Rata2_AHH_Prediksi=("AHH_Prediksi", "mean"),
        Rata2_AHH_Aktual=("AHH_Aktual", "mean"),
        Rata2_AHH_Prediksi_RF=("AHH_Prediksi_RF", "mean"),
    ).reset_index()
    return g.round(3)


def catatan_standar(sumber, filter_teks):
    return [
        ("Dibuat pada", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Sumber data", sumber),
        ("Filter", filter_teks),
        ("Model", "XGBoost. Tahun 2022 sampai 2024 memakai model uji (dilatih 2022-2023), tahun 2025 ke atas memakai model final (dilatih 2022-2024)."),
        ("Baseline", "Random Forest (300 pohon) dipakai sebagai pembanding. Perbandingan galat kedua model pada data uji 2024 ada pada halaman Evaluasi Model."),
        ("Sifat hasil", "AHH tahun 2025 ke atas adalah estimasi model: AHH aktualnya belum terbit, sehingga kesesuaiannya belum dapat diuji dan bukan angka resmi BPS."),
        ("Istilah", "Prediksi adalah keluaran model. Galat adalah prediksi dikurangi AHH aktual dan hanya ada bila AHH aktual tersedia."),
        ("Seri AHH", CATATAN_SERI_AHH),
        ("SHAP", "Nilai SHAP menjelaskan perilaku model, bukan hubungan sebab-akibat. " + DEF_NILAI_DASAR + " Prediksi = nilai dasar + jumlah kontribusi indikator."),
        ("Galat model", f"Pada data uji 2024, rata-rata galat model sekitar {muat_config()['metrik_uji_2024']['MAE']:.2f} tahun per kabupaten/kota."),
    ]


# ======================================================================= PNG
def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def png_importance(imp):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    d = imp.sort_values("Mean_Abs_SHAP")
    ax.barh(d["Indikator"], d["Mean_Abs_SHAP"], color=TEAL)
    for y, (v, p) in enumerate(zip(d["Mean_Abs_SHAP"], d["Persentase"])):
        ax.text(v + 0.01, y, f"{v:.2f} ({p:.0f}%)", va="center", fontsize=9)
    ax.set_xlim(0, float(d["Mean_Abs_SHAP"].max()) * 1.25)
    ax.set_xlabel("Rata-rata |SHAP| (tahun)")
    ax.set_title("Pentingnya indikator (model final, data 2022 sampai 2024)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def png_scatter(df):
    d = df.dropna(subset=["AHH_Aktual"])
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(d["AHH_Aktual"], d["AHH_Prediksi"], s=14, alpha=0.7, color=TEAL)
    lo = float(min(d["AHH_Aktual"].min(), d["AHH_Prediksi"].min())) - 0.5
    hi = float(max(d["AHH_Aktual"].max(), d["AHH_Prediksi"].max())) + 0.5
    ax.plot([lo, hi], [lo, hi], "--", color="red", label="Prediksi sama dengan aktual")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("AHH aktual (tahun)")
    ax.set_ylabel("AHH prediksi (tahun)")
    ax.set_title(f"AHH aktual vs prediksi ({len(d)} kabupaten/kota)", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def png_provinsi(df):
    g = df.groupby("Provinsi").agg(Prediksi=("AHH_Prediksi", "mean"), Aktual=("AHH_Aktual", "mean")).sort_values("Prediksi")
    tinggi = max(3.5, 0.28 * len(g) + 1.5)
    fig, ax = plt.subplots(figsize=(8, tinggi))
    y = np.arange(len(g))
    ada_aktual = g["Aktual"].notna().any()
    h = 0.38 if ada_aktual else 0.6
    ax.barh(y + (h / 2 if ada_aktual else 0), g["Prediksi"], height=h, color=TEAL, label="Prediksi")
    if ada_aktual:
        ax.barh(y - h / 2, g["Aktual"], height=h, color="#94A3B8", label="Aktual")
    ax.set_yticks(y)
    ax.set_yticklabels(g.index, fontsize=8)
    awal = float(np.nanmin(g.values)) - 1.0
    ax.set_xlim(awal, float(np.nanmax(g.values)) + 0.5)
    ax.set_xlabel("Rata-rata AHH (tahun), sumbu tidak dimulai dari nol")
    ax.set_title("Rata-rata AHH per provinsi", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def png_histogram(df):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(df["AHH_Prediksi"], bins=30, color=TEAL, alpha=0.9)
    ax.axvline(float(df["AHH_Prediksi"].mean()), color="red", linestyle="--", label=f"Rata-rata {df['AHH_Prediksi'].mean():.2f}")
    ax.set_xlabel("AHH prediksi (tahun)")
    ax.set_ylabel("Jumlah kabupaten/kota")
    ax.set_title("Sebaran AHH prediksi", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def png_waterfall(base, sv, nilai, pred, judul, label_akhir="Prediksi"):
    urut = np.argsort(-np.abs(sv))
    label = [NILAI_DASAR] + [f"{NAMA_PENDEK[FITUR[j]]} = {nilai[FITUR[j]]:,.2f}" for j in urut] + [f"{label_akhir.capitalize()} akhir"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    posisi = 0
    kumulatif = base
    ax.barh(posisi, base, color=ABU)
    ax.text(base, posisi, f" {base:.2f}", va="center", fontsize=9)
    for j in urut:
        posisi += 1
        v = float(sv[j])
        ax.barh(posisi, v, left=kumulatif, color=MERAH if v > 0 else BIRU)
        ax.text(kumulatif + max(v, 0), posisi, f" {v:+.2f}", va="center", fontsize=9)
        kumulatif += v
    posisi += 1
    ax.barh(posisi, pred, color=ABU)
    ax.text(pred, posisi, f" {pred:.2f}", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(label)))
    ax.set_yticklabels(label, fontsize=9)
    ax.invert_yaxis()
    todos = [base, pred] + [base + float(np.sum(sv[: k + 1])) for k in range(len(sv))]
    lo, hi = min(todos), max(todos)
    pad = max((hi - lo) * 0.3, 0.4)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("AHH (tahun), sumbu tidak dimulai dari nol")
    ax.set_title(judul, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    return _png(fig)


def png_peta(df, kolom, judul, geojson, label_warna, divergen=False, rentang=None):
    # Peta choropleth dengan matplotlib (tanpa pustaka tambahan). geojson memuat properti Kabupaten_Kota.
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as PolyPatch

    nilai = df.drop_duplicates("Kabupaten_Kota").set_index("Kabupaten_Kota")[kolom].dropna()
    cmap = plt.get_cmap("RdBu_r" if divergen else "viridis")
    vmin, vmax = rentang if rentang else (float(nilai.min()), float(nilai.max()))
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    bagian = []
    for f in geojson["features"]:
        nama = f["properties"]["Kabupaten_Kota"]
        if nama not in nilai.index:
            continue
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0], dtype=float)[:, :2]           # hanya lon dan lat
            x, y = ring[:, 0], ring[:, 1]
            luas = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
            bagian.append((luas, ring, cmap(norm(float(nilai[nama])))))
    if not bagian:
        raise ValueError("Tidak ada wilayah yang cocok dengan peta.")
    bagian.sort(key=lambda t: -t[0])                      # poligon besar digambar lebih dulu
    koleksi = PatchCollection(
        [PolyPatch(r, closed=True) for _, r, _ in bagian],
        facecolors=[w for _, _, w in bagian], edgecolors="white", linewidths=0.15,
    )
    semua = np.vstack([r for _, r, _ in bagian])
    x0, y0 = semua.min(axis=0)
    x1, y1 = semua.max(axis=0)
    lebar = 10.0
    tinggi = min(max(lebar * (y1 - y0) / (x1 - x0) + 0.8, 3.0), 7.5)
    fig, ax = plt.subplots(figsize=(lebar, tinggi))
    ax.add_collection(koleksi)
    ax.set_xlim(x0 - 0.3, x1 + 0.3)
    ax.set_ylim(y0 - 0.3, y1 + 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(judul, fontsize=11)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(label_warna, fontsize=9)
    return _png(fig)


# ======================================================================= Excel
def excel_bytes(lembar):
    # lembar: dict nama_lembar -> DataFrame
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nama, d in lembar.items():
            d.to_excel(w, sheet_name=nama[:31], index=False)
        from openpyxl.styles import Alignment, Font, PatternFill

        for nama, d in lembar.items():
            ws = w.sheets[nama[:31]]
            for sel in ws[1]:
                sel.font = Font(bold=True, color="FFFFFF")
                sel.fill = PatternFill("solid", fgColor="0F766E")
                sel.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "A2"
            for i, kol in enumerate(d.columns, start=1):
                panjang = max([len(str(kol))] + [len(str(v)) for v in d[kol].head(200).tolist()])
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = min(max(12, panjang + 2), 60 if nama == "Catatan" else 34)
            if nama == "Catatan":
                for baris in ws.iter_rows(min_row=2):
                    for sel in baris:
                        sel.alignment = Alignment(wrap_text=True, vertical="top")
                ws.column_dimensions["B"].width = 100
    return buf.getvalue()


# ======================================================================= PDF
def _ukuran_gambar(png, lebar_cm):
    w, h = PILImage.open(io.BytesIO(png)).size
    return lebar_cm * cm, lebar_cm * cm * h / w


def pdf_bytes(judul, subjudul, ringkasan, tabel, gambar, shap_info, catatan, maks_baris=30):
    # ringkasan: DataFrame Keterangan/Nilai atau None
    # tabel: DataFrame ringkas atau None
    # gambar: list (keterangan, png_bytes)
    # shap_info: dict(label, base, pred, tabel_df, narasi, png) atau None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=1.8 * cm,
        title=judul, author="Aplikasi Prediksi AHH",
    )
    gaya = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=gaya["Title"], fontSize=17, textColor=colors.HexColor(TEAL), spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=gaya["Heading2"], fontSize=12.5, textColor=colors.HexColor("#0F172A"), spaceBefore=12, spaceAfter=5)
    isi = ParagraphStyle("isi", parent=gaya["BodyText"], fontSize=9.5, leading=13)
    kecil = ParagraphStyle("kecil", parent=isi, fontSize=8.5, leading=11.5, textColor=colors.HexColor("#475569"))
    sel = ParagraphStyle("sel", parent=isi, fontSize=8, leading=10)

    def p(teks, gaya_=isi):
        return Paragraph(escape(str(teks)), gaya_)

    cerita = [Paragraph(escape(judul), h1), p(subjudul, kecil), Spacer(1, 6)]

    if ringkasan is not None and len(ringkasan):
        cerita.append(Paragraph("Ringkasan", h2))
        data = [[p(k, sel), p(v, sel)] for k, v in ringkasan.itertuples(index=False)]
        t = Table(data, colWidths=[8 * cm, 9 * cm])
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        cerita.append(t)

    if tabel is not None and len(tabel):
        cerita.append(Paragraph("Tabel hasil prediksi", h2))
        potong = tabel.head(maks_baris)
        kepala = [p(c, ParagraphStyle("kh", parent=sel, textColor=colors.white, fontName="Helvetica-Bold")) for c in potong.columns]
        data = [kepala]
        for r in potong.itertuples(index=False):
            baris = []
            for v in r:
                if isinstance(v, (float, np.floating)):
                    baris.append(p("" if pd.isna(v) else f"{v:.2f}", sel))
                else:
                    baris.append(p(v, sel))
            data.append(baris)
        lebar = [3.9 * cm, 3.4 * cm, 1.4 * cm, 2.0 * cm, 2.0 * cm, 2.1 * cm, 2.2 * cm][: len(potong.columns)]
        t = Table(data, colWidths=lebar, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        cerita.append(t)
        if len(tabel) > maks_baris:
            cerita.append(Spacer(1, 3))
            cerita.append(p(f"Menampilkan {maks_baris} dari {len(tabel)} baris. Tabel lengkap tersedia pada berkas Excel.", kecil))

    for keterangan, png in gambar:
        cerita.append(Paragraph(escape(keterangan), h2))
        w, h = _ukuran_gambar(png, 15.5)
        batas_tinggi = 17 * cm
        if h > batas_tinggi:
            w, h = w * batas_tinggi / h, batas_tinggi
        cerita.append(Image(io.BytesIO(png), width=w, height=h))

    if shap_info:
        cerita.append(Paragraph("Penjelasan SHAP: " + escape(shap_info["label"]), h2))
        cerita.append(p(
            f"Nilai dasar (base value) {shap_info['base']:.2f} tahun. {shap_info.get('kata', 'prediksi').capitalize()} {shap_info['pred']:.2f} tahun = nilai dasar + jumlah kontribusi tujuh indikator.", isi))
        cerita.append(Spacer(1, 4))
        w, h = _ukuran_gambar(shap_info["png"], 15.5)
        cerita.append(Image(io.BytesIO(shap_info["png"]), width=w, height=h))
        cerita.append(Spacer(1, 4))
        td = shap_info["tabel"]
        data = [[p(c, ParagraphStyle("kh2", parent=sel, textColor=colors.white, fontName="Helvetica-Bold")) for c in td.columns]]
        for r in td.itertuples(index=False):
            data.append([p(f"{v:.3f}" if isinstance(v, (float, np.floating)) else v, sel) for v in r])
        t = Table(data, colWidths=[6.2 * cm, 3.0 * cm, 3.4 * cm, 4.4 * cm][: len(td.columns)], repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        cerita.append(t)
        cerita.append(Spacer(1, 4))
        cerita.append(p(shap_info["narasi"], isi))

    cerita.append(Paragraph("Catatan", h2))
    for k, v in catatan:
        cerita.append(Paragraph(f"<b>{escape(k)}:</b> {escape(str(v))}", kecil))
        cerita.append(Spacer(1, 2))

    def kaki(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(2 * cm, 1.1 * cm, "Prediksi Angka Harapan Hidup Kabupaten/Kota")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Halaman {doc_.page}")
        canvas.restoreState()

    doc.build(cerita, onFirstPage=kaki, onLaterPages=kaki)
    return buf.getvalue()

