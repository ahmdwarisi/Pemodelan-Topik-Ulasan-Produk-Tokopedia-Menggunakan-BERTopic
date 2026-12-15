import ast
import html
from pathlib import Path

import pandas as pd
import streamlit as st

EMOTION_COLORS = {
    "Happy": "#10B981",
    "Love": "#EC4899",
    "Sadness": "#3B82F6",
    "Fear": "#8B5CF6",
    "Anger": "#EF4444",
}

EMOTION_BADGE_STYLES = {
    "Happy": ("#ECFDF5", "#065F46", "#A7F3D0"),
    "Love": ("#FDF2F8", "#9D174D", "#FBCFE8"),
    "Sadness": ("#EFF6FF", "#1E40AF", "#BFDBFE"),
    "Fear": ("#F5F3FF", "#5B21B6", "#DDD6FE"),
    "Anger": ("#FEF2F2", "#991B1B", "#FECACA"),
}

TOPIC_THEME_RULES = [
    (["cepat packaging", "produk bagus", "rekomendasi seller"], "Kepuasan Pengiriman & Kualitas Produk"),
    (["pengiriman lambat", "penjual tidak", "pengiriman lama"], "Pengiriman Lambat & Respon Penjual"),
    (["bahannya tipis", "kurang rapi", "bahan tipis"], "Bahan Tipis & Jahitan Kurang Rapi"),
    (["fast charging", "usb", "baterai"], "Elektronik, Baterai & Aksesoris Gadget"),
    (["pakai rusak", "pakai patah", "barang pecah"], "Barang Rusak, Patah & Cacat Fisik"),
    (["pesan warna", "warna lain", "beda warna"], "Ketidaksesuaian Varian Warna"),
    (["bubble wrap", "bubblewrap", "dibungkus bubble"], "Keluhan Pelindung Bubble Wrap"),
    (["bukunya", "covernya", "buku"], "Pengemasan & Kondisi Fisik Buku"),
    (["aromanya", "wanginya", "parfum"], "Keluhan Aroma, Wangi & Kesegaran"),
    (["packingnya jelek", "packing jelek", "packing kurang"], "Kualitas Kemasan / Packing Buruk"),
    (["beli dikirim", "ngirim barang", "tapi dikirim"], "Salah Kirim Barang & Pesanan"),
    (["kecewa barangnya", "tapi nyampenya", "tidak nyala"], "Kekecewaan Produk Tidak Berfungsi"),
    (["headphone", "kualitas suara", "headset"], "Kualitas Audio, Headset & Mikrofon"),
    (["kecewa beli", "kecewa produk", "mahal"], "Ketidakpuasan Harga, Produk & Retur"),
]


def load_css(css_filename: str = "style.css") -> None:
    css_path = Path(__file__).with_name(css_filename)
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def parse_list_col(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if pd.isna(val):
        return []
    text = str(val).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    return [x.strip() for x in text.split(",") if x.strip()]


def infer_topic_theme(tid: int, keywords: list[str]) -> str:
    if tid == -1:
        return "Outlier (Ulasan Campuran / Tidak Terklaster)"
    joined = " | ".join(k.lower() for k in keywords)
    for triggers, label in TOPIC_THEME_RULES:
        if any(t in joined for t in triggers):
            return label
    if keywords:
        return " & ".join(k.title() for k in keywords[:2])
    return f"Klaster Topik {tid}"


def enrich_ringkasan_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    df_r = df_raw.copy()
    df_r["kw_list"] = df_r["Representation"].apply(parse_list_col)
    df_r["mmr_list"] = df_r["MMR"].apply(parse_list_col) if "MMR" in df_r.columns else [[] for _ in range(len(df_r))]
    df_r["docs_list"] = (
        df_r["Representative_Docs"].apply(parse_list_col)
        if "Representative_Docs" in df_r.columns
        else [[] for _ in range(len(df_r))]
    )
    df_r["Tema"] = [infer_topic_theme(int(r["Topic"]), r["kw_list"]) for _, r in df_r.iterrows()]
    df_r["Label Singkat"] = [
        f"T{int(r['Topic'])} · {r['Tema']}" if int(r["Topic"]) != -1 else "Outlier (-1)"
        for _, r in df_r.iterrows()
    ]
    df_r["Kata Kunci Utama"] = df_r["kw_list"].apply(lambda xs: ", ".join(xs[:6]))
    df_r["Kata Kunci MMR"] = df_r["mmr_list"].apply(lambda xs: ", ".join(xs[:6]))
    total_cnt = df_r["Count"].sum()
    df_r["Proporsi (%)"] = (df_r["Count"] / total_cnt * 100).round(2) if total_cnt > 0 else 0.0
    return df_r


def render_sidebar_brand() -> None:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Tokopedia Analytics</div>
            <div class="sidebar-brand-sub">Topic Modeling & Emotion Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_info(model_loaded: bool, total_train: int, n_valid: int) -> None:
    status = "Aktif" if model_loaded else "Tidak Ditemukan"
    st.markdown(
        f"""
        <div class="sidebar-info-box">
            <strong>Informasi Sistem</strong><br/>
            Model: <strong>{status}</strong><br/>
            Dataset: <strong>PRDECT-ID</strong><br/>
            Data Training: <strong>{total_train:,} ulasan</strong><br/>
            Klaster Valid: <strong>{n_valid} topik</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Text Mining · Projek UAS</div>
            <h1 class="hero-title">Analisis Topik & Emosi Ulasan Tokopedia</h1>
            <p class="hero-subtitle">
                Pemetaan topik keluhan, kepuasan, dan kecenderungan emosi pelanggan e-commerce
                menggunakan metode <strong>BERTopic</strong> pada dataset <strong>PRDECT-ID</strong>.
            </p>
            <div class="tech-chip-row">
                <span class="tech-chip">Paraphrase-Multilingual-MPNet</span>
                <span class="tech-chip">UMAP</span>
                <span class="tech-chip">HDBSCAN</span>
                <span class="tech-chip">KeyBERT + MMR</span>
                <span class="tech-chip">Emotion Lift Analysis</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, desc: str = "") -> None:
    desc_html = f'<div class="section-desc">{desc}</div>' if desc else ""
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>{desc_html}', unsafe_allow_html=True)


def render_kpi(label: str, value: str, sub: str, muted: bool = False) -> None:
    sub_cls = "kpi-sub-muted" if muted else "kpi-sub"
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="{sub_cls}">{html.escape(sub)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_emotion_badge(emotion: str, extra: str = "") -> str:
    bg, fg, border = EMOTION_BADGE_STYLES.get(emotion, ("#F1F5F9", "#334155", "#CBD5E1"))
    suffix = f" · {html.escape(extra)}" if extra else ""
    return (
        f'<span class="emo-badge" style="background:{bg};color:{fg};border:1px solid {border};">'
        f"{html.escape(str(emotion))}{suffix}</span>"
    )


def render_pills(items: list[str], alt: bool = False) -> None:
    cls = "kw-pill-alt" if alt else "kw-pill"
    pills = "".join(f'<span class="{cls}">{html.escape(x)}</span>' for x in items)
    st.markdown(f'<div class="pill-wrap">{pills}</div>', unsafe_allow_html=True)


def render_quote_card(index: int, text: str) -> None:
    st.markdown(
        f'<div class="quote-card"><strong>Contoh {index}:</strong> “{html.escape(text)}”</div>',
        unsafe_allow_html=True,
    )


def render_review_card(category: str, emotion: str, product: str, review: str, topic_label: str) -> None:
    st.markdown(
        f'<div class="review-card">'
        f'<div class="review-meta">'
        f'<span class="review-cat">{html.escape(category)}</span>'
        f"{render_emotion_badge(emotion)}"
        f"</div>"
        f'<div class="review-prod">{html.escape(product)}</div>'
        f'<div class="review-body">“{html.escape(review)}”</div>'
        f'<div class="review-topic-tag">{html.escape(topic_label)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def style_plotly(fig, height: int = 420):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color="#1E293B", size=12),
        margin=dict(l=16, r=20, t=42, b=16),
        title_font=dict(size=15, color="#0F172A"),
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_color="#FFFFFF"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig
