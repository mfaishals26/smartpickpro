import re
import math
import html
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# =========================================================
# 1. PAGE CONFIG & THEME
# =========================================================
st.set_page_config(
    page_title="SmartPick Pro",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 10% 15%, #17243a 0%, #080d18 58%, #05070c 100%);
        color: #f4f7fb;
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero-title {
        font-size: clamp(2.2rem, 5vw, 3.7rem);
        font-weight: 900;
        letter-spacing: -1.5px;
        text-align: center;
        background: linear-gradient(90deg, #63b3ff, #45e0d0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .hero-subtitle { text-align:center; color:#aebbd0; margin: .2rem 0 2rem 0; }
    .panel {
        background: rgba(255,255,255,.055);
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 18px;
        padding: 18px;
    }
    .phone-card {
        background: #ffffff;
        color: #182234;
        border-radius: 16px;
        padding: 18px;
        min-height: 205px;
        border: 1px solid #dce5f0;
        box-shadow: 0 8px 25px rgba(0,0,0,.15);
    }
    .phone-brand { color:#65758b; font-size:.75rem; font-weight:800; letter-spacing:1px; text-transform:uppercase; }
    .phone-name { color:#17243a; font-size:1.08rem; font-weight:800; margin:.3rem 0; }
    .phone-price { color:#087bdc; font-size:1.1rem; font-weight:900; }
    .muted { color:#aebbd0; }
    div.stButton > button {
        border-radius: 11px;
        min-height: 2.8rem;
        font-weight: 750;
        border: 0;
        background: linear-gradient(90deg,#1688ee,#16b9bd);
        color: white;
    }
    [data-testid="stMetric"] {
        background: rgba(255,255,255,.06);
        padding: 12px 15px;
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 14px;
    }
    h1,h2,h3 { color:#f4f7fb; }
    label, p, li { color:#dce5f0; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 2. CONSTANTS & DATA CLEANING
# =========================================================
DATA_PATH = "gsm_cleaned_final.csv"
PRICE_CATEGORY_ORDER = ["Budget", "Mid-Range", "High-End", "Flagship"]
MODEL_FEATURES = ["ram_gb", "storage_gb", "battery_mah"]


def parse_price_eur(row):
    """Use the cleaned numeric value when plausible; recover EUR from misc_price otherwise."""
    value = pd.to_numeric(row.get("price_eur"), errors="coerce")
    if pd.notna(value) and 50 <= float(value) <= 3000:
        return float(value)

    raw = str(row.get("misc_price", "") or "")

    # Some rows contain HTML-like byte fragments from a broken character encoding.
    eur_match = re.search(r"<e2><82><ac>.*?([0-9]{1,4}(?:[.,][0-9]{1,2})?)", raw, re.I)
    if eur_match:
        return float(eur_match.group(1).replace(",", "."))

    about_match = re.search(r"([0-9]{1,4}(?:[.,][0-9]{1,2})?)\s*EUR", raw, re.I)
    if about_match:
        return float(about_match.group(1).replace(",", "."))

    euro_match = re.search(r"€\s*([0-9]{1,4}(?:[.,][0-9]{1,2})?)", raw)
    if euro_match:
        return float(euro_match.group(1).replace(",", "."))

    return np.nan


def price_category(price):
    if price < 200:
        return "Budget"
    if price < 400:
        return "Mid-Range"
    if price < 700:
        return "High-End"
    return "Flagship"


@st.cache_data(show_spinner="Memuat dan membersihkan dataset smartphone...")
def load_data():
    data = pd.read_csv(DATA_PATH, low_memory=False)

    required = ["brand", "model", "ram_gb", "storage_gb", "battery_mah", "price_eur"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")

    data["price_eur_clean"] = data.apply(parse_price_eur, axis=1)

    for col in ["ram_gb", "storage_gb", "battery_mah"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["brand", "model", "price_eur_clean", *MODEL_FEATURES]).copy()
    data = data[
        data["price_eur_clean"].between(50, 3000)
        & data["ram_gb"].between(1, 32)
        & data["storage_gb"].between(8, 2048)
        & data["battery_mah"].between(1000, 10000)
    ].copy()

    # Recreate labels from the repaired EUR price so corrupted source labels
    # cannot silently leak into the training target.
    data["price_category"] = data["price_eur_clean"].apply(price_category)

    for col in [
        "platform_chipset", "platform_gpu", "display_type", "display",
        "display_size", "main_camera_single", "main_camera",
        "selfie_camera_single", "sound_loudspeaker",
    ]:
        if col not in data.columns:
            data[col] = ""

    data["brand"] = data["brand"].astype(str).str.strip()
    data["model"] = data["model"].astype(str).str.strip()
    return data.reset_index(drop=True)


@st.cache_resource
def train_and_evaluate(data):
    X = data[MODEL_FEATURES].astype(float)
    y = data["price_category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    evaluation_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(X_train, y_train)
    predictions = evaluation_model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(
            y_test, predictions, labels=PRICE_CATEGORY_ORDER,
            output_dict=True, zero_division=0
        ),
        "matrix": confusion_matrix(y_test, predictions, labels=PRICE_CATEGORY_ORDER),
        "y_test": y_test,
        "predictions": predictions,
        "feature_importance": pd.DataFrame({
            "Fitur": MODEL_FEATURES,
            "Importance": evaluation_model.feature_importances_,
        }).sort_values("Importance", ascending=False),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    # A separate final model is trained on all cleaned records for app inference.
    final_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y)
    return final_model, metrics


def number_from_text(value, default=0.0):
    match = re.search(r"(\d+(?:\.\d+)?)", str(value or ""))
    return float(match.group(1)) if match else default


def chipset_strength(row):
    text = f"{row.get('platform_chipset', '')} {row.get('platform_gpu', '')}".lower()
    score = 35
    if any(token in text for token in ["snapdragon 8", "dimensity 9", "exynos 2"]):
        score = 100
    elif any(token in text for token in ["snapdragon 7", "dimensity 8", "exynos 1"]):
        score = 82
    elif any(token in text for token in ["snapdragon 6", "dimensity 7", "helio g"]):
        score = 65
    elif text.strip():
        score = 48
    if "adreno" in text or "mali-g" in text:
        score = min(100, score + 5)
    return score


def camera_strength(row):
    camera_text = f"{row.get('main_camera_single', '')} {row.get('main_camera', '')}".lower()
    mp = number_from_text(camera_text, 8)
    score = min(mp / 108 * 65, 65)
    if "ois" in camera_text:
        score += 20
    if "4k" in camera_text:
        score += 10
    if "8k" in camera_text:
        score += 5
    return min(score, 100)


def display_strength(row):
    display_text = f"{row.get('display_type', '')} {row.get('display', '')}".lower()
    size = number_from_text(row.get("display_size", ""), 6.0)
    score = min(max((size - 5.0) * 12, 0), 25)
    if any(x in display_text for x in ["amoled", "oled", "p-oled"]):
        score += 35
    if "120hz" in display_text or "144hz" in display_text:
        score += 35
    elif "90hz" in display_text:
        score += 25
    else:
        score += 10
    return min(score, 100)


def suitability_score(row, need):
    ram = min(float(row["ram_gb"]) / 16 * 100, 100)
    battery = min(float(row["battery_mah"]) / 7000 * 100, 100)
    storage = min(float(row["storage_gb"]) / 512 * 100, 100)
    chipset = chipset_strength(row)
    camera = camera_strength(row)
    display = display_strength(row)

    if need == "Gaming":
        weights = [(ram, .25), (chipset, .45), (display, .20), (battery, .10)]
    elif need == "Fotografi":
        weights = [(camera, .60), (ram, .10), (display, .15), (storage, .15)]
    elif need == "Multimedia":
        weights = [(display, .40), (battery, .25), (storage, .20), (ram, .15)]
    elif need == "Produktivitas":
        weights = [(ram, .30), (chipset, .30), (battery, .25), (storage, .15)]
    else:
        weights = [(battery, .25), (ram, .20), (storage, .20), (display, .15), (chipset, .20)]

    return round(sum(value * weight for value, weight in weights), 2)


def rupiah(value):
    return "Rp " + f"{value:,.0f}".replace(",", ".")


def gsmarena_link(row):
    query = f"{row['brand']} {row['model']} GSMArena".replace(" ", "+")
    return f"https://www.google.com/search?q={query}"


# =========================================================
# 3. LOAD DATA AND MODEL
# =========================================================
try:
    df = load_data()
    rf_model, model_metrics = train_and_evaluate(df)
except Exception as exc:
    st.error(f"Aplikasi gagal memuat dataset/model: {exc}")
    st.stop()

# =========================================================
# 4. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## ✨ SmartPick Pro")
    st.caption("Smartphone recommendation assistant")
    st.divider()
    st.markdown("### Pengaturan harga")
    exchange_rate = st.number_input(
        "Kurs EUR ke Rupiah",
        min_value=1000,
        max_value=50000,
        value=17500,
        step=100,
        help="Kurs ini dapat diubah agar estimasi harga mengikuti asumsi yang kamu gunakan."
    )
    st.info(
        "Harga pada dataset merupakan harga referensi dalam EUR, bukan harga toko Indonesia terkini. "
        "Konversi Rupiah hanya estimasi."
    )
    st.divider()
    st.caption("Dikembangkan dari project awal SmartPick Pro.")

# =========================================================
# 5. HEADER & NAVIGATION
# =========================================================
st.markdown("<h1 class='hero-title'>SmartPick Pro</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='hero-subtitle'>Temukan smartphone yang sesuai kebutuhan, spesifikasi, dan budget kamu.</p>",
    unsafe_allow_html=True,
)

tab_home, tab_recommend, tab_compare, tab_analytics, tab_catalog = st.tabs([
    "🏠 Dashboard",
    "🔎 Rekomendasi",
    "⚖️ Perbandingan",
    "🧠 Machine Learning",
    "📱 Katalog",
])

# =========================================================
# 6. DASHBOARD
# =========================================================
with tab_home:
    st.subheader("Ringkasan dataset")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Smartphone", f"{len(df):,}".replace(",", "."))
    m2.metric("Merek", f"{df['brand'].nunique():,}".replace(",", "."))
    m3.metric("Harga rata-rata", rupiah(df["price_eur_clean"].mean() * exchange_rate))
    m4.metric("Akurasi holdout", f"{model_metrics['accuracy']:.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Distribusi kategori harga")
        category_counts = (
            df["price_category"].value_counts()
            .reindex(PRICE_CATEGORY_ORDER, fill_value=0)
        )
        st.bar_chart(category_counts)
    with right:
        st.markdown("#### Merek dengan data terbanyak")
        st.bar_chart(df["brand"].value_counts().head(10))

    st.markdown(
        "<div class='panel'><b>Alur SmartPick Pro</b><br>"
        "Preferensi pengguna → prediksi kategori harga dengan Random Forest → "
        "filter spesifikasi dan budget → ranking kecocokan kebutuhan → rekomendasi smartphone.</div>",
        unsafe_allow_html=True,
    )

# =========================================================
# 7. RECOMMENDATION
# =========================================================
with tab_recommend:
    st.subheader("Cari smartphone yang sesuai")
    st.write("Pilih kebutuhan utama dan spesifikasi minimum. Sistem akan mengurutkan perangkat berdasarkan kecocokan.")

    with st.form("recommendation_form"):
        a, b, c = st.columns(3)
        with a:
            need = st.selectbox(
                "Kebutuhan utama",
                ["Gaming", "Fotografi", "Multimedia", "Produktivitas", "Harian"],
            )
            budget_idr = st.slider(
                "Budget maksimal",
                min_value=1_000_000,
                max_value=30_000_000,
                value=5_000_000,
                step=500_000,
                format="Rp %d",
            )
        with b:
            min_ram = st.selectbox("RAM minimum", [3, 4, 6, 8, 12, 16, 24], index=3)
            min_storage = st.selectbox("Storage minimum (GB)", [32, 64, 128, 256, 512, 1024], index=2)
        with c:
            min_battery = st.slider("Baterai minimum (mAh)", 2500, 7000, 4500, 100)
            preferred_brand = st.selectbox(
                "Merek (opsional)",
                ["Semua merek"] + sorted(df["brand"].dropna().unique().tolist()),
            )
        submitted = st.form_submit_button("✨ ANALISIS DAN CARI REKOMENDASI", use_container_width=True)

    if submitted:
        budget_eur = budget_idr / exchange_rate
        model_input = pd.DataFrame(
            [[min_ram, min_storage, min_battery]],
            columns=MODEL_FEATURES,
        )
        predicted_price_class = rf_model.predict(model_input)[0]

        candidates = df[df["price_eur_clean"] <= budget_eur].copy()
        if preferred_brand != "Semua merek":
            candidates = candidates[candidates["brand"] == preferred_brand].copy()

        if candidates.empty:
            st.warning(
                "Belum ada perangkat dalam dataset yang memenuhi budget dan filter merek ini. "
                "Coba naikkan budget atau pilih Semua merek."
            )
        else:
            candidates["intent_score"] = candidates.apply(
                lambda row: suitability_score(row, need), axis=1
            )
            candidates["ram_match"] = (candidates["ram_gb"] >= min_ram).astype(int)
            candidates["storage_match"] = (candidates["storage_gb"] >= min_storage).astype(int)
            candidates["battery_match"] = (candidates["battery_mah"] >= min_battery).astype(int)
            candidates["constraint_match"] = (
                candidates["ram_match"]
                + candidates["storage_match"]
                + candidates["battery_match"]
            )
            candidates["budget_efficiency"] = (
                1 - candidates["price_eur_clean"] / max(budget_eur, 1)
            ).clip(0, 1) * 100

            # Hard budget filter; soft spec matching allows useful near-matches.
            candidates["final_score"] = (
                candidates["intent_score"] * .70
                + candidates["constraint_match"] / 3 * 20
                + candidates["budget_efficiency"] * .10
            ).round(2)
            candidates = candidates.sort_values(
                ["final_score", "price_eur_clean"],
                ascending=[False, True],
            )

            k1, k2, k3 = st.columns(3)
            k1.metric("Kategori harga dari ML", predicted_price_class)
            k2.metric("Perangkat ditemukan", len(candidates))
            k3.metric("Kecocokan tertinggi", f"{candidates.iloc[0]['final_score']:.1f}/100")

            perfect = candidates[candidates["constraint_match"] == 3]
            if perfect.empty:
                st.info(
                    "Tidak semua hasil memenuhi seluruh spesifikasi minimum. "
                    "Hasil diurutkan berdasarkan tingkat kecocokan dan tetap berada dalam budget."
                )
            else:
                st.success(f"{len(perfect)} perangkat memenuhi seluruh spesifikasi minimum.")

            st.markdown("#### Rekomendasi teratas")
            for start in range(0, min(len(candidates), 10), 2):
                cols = st.columns(2)
                for col, (_, phone) in zip(cols, candidates.iloc[start:start + 2].iterrows()):
                    with col:
                        price_idr = phone["price_eur_clean"] * exchange_rate
                        link = gsmarena_link(phone)
                        chipset = str(phone.get("platform_chipset", "") or "Tidak tersedia")
                        display = str(phone.get("display_type", "") or "Tidak tersedia")
                        with st.container(border=True):
                            st.markdown(f"**{html.escape(str(phone['brand']))}**")
                            st.markdown(f"### {html.escape(str(phone['model']))}")
                            st.markdown(f"**{rupiah(price_idr)}**")
                            st.progress(float(phone["final_score"]) / 100)
                            st.caption(f"Skor kecocokan: {phone['final_score']:.1f}/100")
                            st.write(
                                f"RAM {phone['ram_gb']:.0f} GB · "
                                f"Storage {phone['storage_gb']:.0f} GB · "
                                f"Baterai {phone['battery_mah']:.0f} mAh"
                            )
                            st.caption(f"Chipset: {chipset}")
                            st.caption(f"Layar: {display}")
                            st.caption(f"Kategori harga dataset: {phone['price_category']}")
                            st.link_button("Cari detail smartphone", link, use_container_width=True)

            with st.expander("Lihat tabel seluruh hasil"):
                view = candidates.head(50).copy()
                view["Estimasi harga (IDR)"] = view["price_eur_clean"] * exchange_rate
                st.dataframe(
                    view[[
                        "brand", "model", "ram_gb", "storage_gb", "battery_mah",
                        "price_category", "Estimasi harga (IDR)", "intent_score", "final_score"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

# =========================================================
# 8. COMPARISON
# =========================================================
with tab_compare:
    st.subheader("Bandingkan smartphone")
    brands = sorted(df["brand"].dropna().unique().tolist())
    selected_brand = st.selectbox("Pilih merek", brands, key="compare_brand")
    models = sorted(df.loc[df["brand"] == selected_brand, "model"].dropna().unique().tolist())
    selected_models = st.multiselect(
        "Pilih 2–3 model untuk dibandingkan",
        models,
        max_selections=3,
        key="compare_models",
    )

    if len(selected_models) >= 2:
        compare_df = df[
            (df["brand"] == selected_brand) & df["model"].isin(selected_models)
        ].copy()
        compare_df["Estimasi harga (IDR)"] = compare_df["price_eur_clean"] * exchange_rate
        compare_df["Perangkat"] = compare_df["brand"] + " " + compare_df["model"]
        st.dataframe(
            compare_df[[
                "Perangkat", "ram_gb", "storage_gb", "battery_mah",
                "platform_chipset", "display_type", "display_size",
                "main_camera_single", "Estimasi harga (IDR)"
            ]].set_index("Perangkat").T,
            use_container_width=True,
        )
    else:
        st.info("Pilih minimal dua model dari merek yang sama untuk melihat perbandingan.")

# =========================================================
# 9. MACHINE LEARNING ANALYTICS
# =========================================================
with tab_analytics:
    st.subheader("Evaluasi Random Forest")
    st.caption(
        "Evaluasi dihitung pada holdout test set 20%. Model rekomendasi akhir kemudian dilatih ulang "
        "menggunakan seluruh data bersih."
    )
    e1, e2, e3 = st.columns(3)
    e1.metric("Accuracy", f"{model_metrics['accuracy']:.2%}")
    e2.metric("Data training", f"{model_metrics['train_size']:,}")
    e3.metric("Data testing", f"{model_metrics['test_size']:,}")

    st.markdown("#### Classification report")
    report = pd.DataFrame(model_metrics["report"]).T
    st.dataframe(report.round(3), use_container_width=True)

    st.markdown("#### Confusion matrix")
    matrix_df = pd.DataFrame(
        model_metrics["matrix"],
        index=PRICE_CATEGORY_ORDER,
        columns=PRICE_CATEGORY_ORDER,
    )
    st.dataframe(matrix_df, use_container_width=True)

    st.markdown("#### Feature importance")
    st.bar_chart(model_metrics["feature_importance"].set_index("Fitur"))

    st.warning(
        "Catatan metodologi: target model ini adalah kategori harga yang dibentuk dari price_eur_clean. "
        "Fitur input model adalah RAM, storage, dan baterai. Model ini tidak memprediksi kebutuhan Gaming/Fotografi; "
        "kebutuhan tersebut digunakan oleh lapisan scoring rekomendasi berbasis aturan."
    )

# =========================================================
# 10. CATALOG
# =========================================================
with tab_catalog:
    st.subheader("Katalog smartphone")
    q1, q2, q3 = st.columns(3)
    with q1:
        search_text = st.text_input("Cari merek atau model")
    with q2:
        category_filter = st.multiselect(
            "Kategori harga",
            PRICE_CATEGORY_ORDER,
            default=PRICE_CATEGORY_ORDER,
        )
    with q3:
        max_price_catalog = st.slider(
            "Harga maksimal katalog (IDR)",
            1_000_000,
            30_000_000,
            10_000_000,
            500_000,
            format="Rp %d",
        )

    catalog = df[
        df["price_category"].isin(category_filter)
        & (df["price_eur_clean"] * exchange_rate <= max_price_catalog)
    ].copy()
    if search_text:
        mask = (
            catalog["brand"].str.contains(search_text, case=False, na=False)
            | catalog["model"].str.contains(search_text, case=False, na=False)
        )
        catalog = catalog[mask]

    catalog["Estimasi harga (IDR)"] = catalog["price_eur_clean"] * exchange_rate
    st.caption(f"{len(catalog)} perangkat ditemukan.")
    st.dataframe(
        catalog[[
            "brand", "model", "ram_gb", "storage_gb", "battery_mah",
            "price_category", "Estimasi harga (IDR)"
        ]].sort_values("Estimasi harga (IDR)"),
        use_container_width=True,
        hide_index=True,
    )

# =========================================================
# 11. FOOTER
# =========================================================
st.divider()
st.caption(
    "SmartPick Pro · Streamlit + Random Forest · Harga merupakan estimasi dari dataset, "
    "bukan penawaran toko real-time."
)
