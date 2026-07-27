import json
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

METRICS_FILE = BASE_DIR / "data_processed" / "site_region_metrics.csv.gz"
NAVER_RAW_FILE = BASE_DIR / "data_processed" / "naver_standardized.csv.gz"
ZIGBANG_RAW_FILE = BASE_DIR / "data_processed" / "zigbang_combined_standardized.csv.gz"
MAP_FILE = BASE_DIR / "boundary_emd" / "emd_boundary_join_ready.geojson.gz"

st.set_page_config(
    page_title="議곌굔蹂??좉퇋 留ㅻЪ ?깆옣 媛?μ꽦 吏??,
    page_icon="?룧",
    layout="wide"
)

# ============================================================
# ?됱긽 湲곗?
# ============================================================
COLOR_MAP = {
    "湲고쉶 留롮?留?鍮좊Ⅸ 寃곗젙 ?꾩슂": "#E74C3C",
    "?좏깮 媛?μ꽦???믪? 吏??: "#2F80ED",
    "留ㅻЪ ?쒕Ъ怨?寃쎌웳 鍮좊Ⅸ 吏??: "#8E44AD",
    "留ㅻЪ ?쒕Ъ吏留?寃???쒓컙 ?덈뒗 吏??: "#D9D9D9",
    "?쒕낯 遺議?吏??: "#555555",
}

LABEL_ORDER = [
    "湲고쉶 留롮?留?鍮좊Ⅸ 寃곗젙 ?꾩슂",
    "?좏깮 媛?μ꽦???믪? 吏??,
    "留ㅻЪ ?쒕Ъ怨?寃쎌웳 鍮좊Ⅸ 吏??,
    "留ㅻЪ ?쒕Ъ吏留?寃???쒓컙 ?덈뒗 吏??,
    "?쒕낯 遺議?吏??,
]

PYEONG_TO_M2 = 3.3058


# ============================================================
# 臾몄옄???뺣━
# ============================================================
def clean_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def normalize_name(x):
    s = clean_text(x)
    s = s.replace(" ", "")
    s = s.replace("?", "")
    s = s.replace("쨌", "")
    s = s.replace(".", "")
    return s


def clean_sigungu_name(x):
    s = clean_text(x)

    prefixes = [
        "?쒖슱 ", "遺??", "?援?", "?몄쿇 ", "愿묒＜ ", "???", "?몄궛 ", "?몄쥌 ",
        "寃쎄린 ", "媛뺤썝 ", "異⑸턿 ", "異⑸궓 ", "?꾨턿 ", "?꾨궓 ", "寃쎈턿 ", "寃쎈궓 ", "?쒖＜ "
    ]

    for p in prefixes:
        if s.startswith(p):
            s = s.replace(p, "", 1)

    return s.strip()


def add_region_key(df):
    df = df.copy()

    if all(c in df.columns for c in ["sido", "sigungu", "eupmyeondong"]):
        df["region_key_raw"] = (
            df["sido"].map(clean_text)
            + df["sigungu"].map(clean_text)
            + df["eupmyeondong"].map(clean_text)
        ).map(normalize_name)

        df["region_key_clean_sgg"] = (
            df["sido"].map(clean_text)
            + df["sigungu"].map(clean_sigungu_name)
            + df["eupmyeondong"].map(clean_text)
        ).map(normalize_name)

        df["region_key"] = df["region_key_clean_sgg"]
    else:
        df["region_key"] = df["region_dong"].map(normalize_name)

    return df


def hex_to_rgba(hex_color, alpha=180):
    hex_color = str(hex_color).replace("#", "")

    if len(hex_color) != 6:
        return [120, 120, 120, alpha]

    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)

    return [r, g, b, alpha]


def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


# ============================================================
# ?곗씠?곕퀎 ?쒕낯 湲곗?
# ============================================================
def get_sample_thresholds(data_role):
    if "吏곷갑" in str(data_role):
        return {
            "label": "吏곷갑 鍮꾩븘?뚰듃 ?꾪솕 湲곗?",
            "min_condition_listings": 10,
            "min_avg_online_inventory": 5,
            "min_observable_7d": 10,
        }

    return {
        "label": "?ㅼ씠踰??꾪뙆??湲곕낯 湲곗?",
        "min_condition_listings": 30,
        "min_avg_online_inventory": 30,
        "min_observable_7d": 30,
    }


# ============================================================
# ?곗씠??遺덈윭?ㅺ린
# ============================================================
@st.cache_data
def load_metrics(file_mtime):
    df = pd.read_csv(METRICS_FILE, encoding="utf-8-sig", low_memory=False)

    num_cols = [
        "condition_listing_count",
        "avg_online_inventory",
        "weekly_new_count",
        "new_per_100_existing_weekly",
        "observable_3d_count",
        "disappeared_within_3d_count",
        "disappeared_within_3d_pct",
        "observable_7d_count",
        "disappeared_within_7d_count",
        "disappeared_within_7d_pct",
    ]

    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = add_region_key(df)
    return df


@st.cache_data
def load_raw_data(data_role, file_mtime):
    if "吏곷갑" in str(data_role):
        path = ZIGBANG_RAW_FILE
    else:
        path = NAVER_RAW_FILE

    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    num_cols = [
        "sale_price_manwon",
        "deposit_manwon",
        "rent_manwon",
        "analysis_price_manwon",
        "exclusive_area_m2",
        "observed_days",
        "calendar_span_days",
        "maintenance_fee_manwon",
    ]

    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    date_cols = ["appeared_date", "last_seen", "disappeared_date"]

    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    df = add_region_key(df)

    if "吏곷갑" in str(data_role) and "鍮꾩븘?뚰듃" in str(data_role):
        if "listing_type" in df.columns:
            df = df[df["listing_type"] != "?꾪뙆??].copy()

    return df


@st.cache_data
def load_map(file_mtime):
    if str(MAP_FILE).endswith(".gz"):
        with gzip.open(MAP_FILE, "rt", encoding="utf-8") as f:
            geojson = json.load(f)
    else:
        with open(MAP_FILE, "r", encoding="utf-8") as f:
            geojson = json.load(f)

    return geojson


# ============================================================
# 異붿쿇 湲곗? ?꾪꽣
# ============================================================
def filter_precomputed_metrics(
    df,
    data_role,
    listing_type,
    trade_type,
    area_group,
    price_group,
):
    f = df.copy()

    f = f[f["data_role"] == data_role]
    f = f[f["listing_type_filter"] == listing_type]
    f = f[f["trade_type_filter"] == trade_type]
    f = f[f["area_group_filter"] == area_group]
    f = f[f["price_group_filter"] == price_group]

    return f


# ============================================================
# 吏곸젒 ?낅젰 ?꾪꽣 + 利됱꽍 吏??怨꾩궛
# ============================================================
def calculate_custom_metrics(
    raw_df,
    data_role,
    listing_type,
    trade_type,
    min_pyeong,
    max_pyeong,
    min_price_manwon,
    max_price_manwon,
):
    df = raw_df.copy()

    if listing_type != "?꾩껜":
        df = df[df["listing_type"] == listing_type].copy()

    if trade_type != "?꾩껜":
        df = df[df["trade_type"] == trade_type].copy()

    min_area_m2 = min_pyeong * PYEONG_TO_M2
    max_area_m2 = max_pyeong * PYEONG_TO_M2

    df = df[
        (df["exclusive_area_m2"].notna())
        & (df["exclusive_area_m2"] >= min_area_m2)
        & (df["exclusive_area_m2"] <= max_area_m2)
    ].copy()

    df = df[
        (df["analysis_price_manwon"].notna())
        & (df["analysis_price_manwon"] >= min_price_manwon)
        & (df["analysis_price_manwon"] <= max_price_manwon)
    ].copy()

    if df.empty:
        return pd.DataFrame()

    df = df[
        df["appeared_date"].notna()
        & df["last_seen"].notna()
    ].copy()

    if df.empty:
        return pd.DataFrame()

    start_date = df["appeared_date"].min()
    end_date = df["last_seen"].max()

    observed_total_days = (end_date - start_date).days + 1

    if observed_total_days <= 0:
        return pd.DataFrame()

    df["active_start"] = df["appeared_date"].clip(lower=start_date)
    df["active_end"] = df["last_seen"].clip(upper=end_date)

    df["active_days"] = (
        (df["active_end"] - df["active_start"]).dt.days + 1
    ).clip(lower=0)

    if "is_active_period_end" in df.columns:
        active_flag = (
            df["is_active_period_end"]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes", "y"])
        )
    else:
        active_flag = pd.Series(False, index=df.index)

    df["is_disappeared"] = df["disappeared_date"].notna() & (~active_flag)

    df["days_to_disappear"] = (
        df["disappeared_date"] - df["appeared_date"]
    ).dt.days

    df["observable_3d"] = df["appeared_date"] <= (end_date - pd.Timedelta(days=3))
    df["observable_7d"] = df["appeared_date"] <= (end_date - pd.Timedelta(days=7))

    df["disappeared_within_3d"] = (
        df["observable_3d"]
        & df["is_disappeared"]
        & df["days_to_disappear"].notna()
        & (df["days_to_disappear"] <= 3)
        & (df["days_to_disappear"] >= 0)
    )

    df["disappeared_within_7d"] = (
        df["observable_7d"]
        & df["is_disappeared"]
        & df["days_to_disappear"].notna()
        & (df["days_to_disappear"] <= 7)
        & (df["days_to_disappear"] >= 0)
    )

    group_cols = ["sido", "sigungu", "eupmyeondong", "region_dong", "region_key"]

    grouped = (
        df.groupby(group_cols, dropna=False)
        .agg(
            condition_listing_count=("listing_id", "nunique"),
            active_days_sum=("active_days", "sum"),
            observable_3d_count=("observable_3d", "sum"),
            disappeared_within_3d_count=("disappeared_within_3d", "sum"),
            observable_7d_count=("observable_7d", "sum"),
            disappeared_within_7d_count=("disappeared_within_7d", "sum"),
        )
        .reset_index()
    )

    grouped["observed_total_days"] = observed_total_days
    grouped["avg_online_inventory"] = grouped["active_days_sum"] / observed_total_days
    grouped["weekly_new_count"] = grouped["condition_listing_count"] / (observed_total_days / 7)

    grouped["new_per_100_existing_weekly"] = np.where(
        grouped["avg_online_inventory"] > 0,
        grouped["weekly_new_count"] / grouped["avg_online_inventory"] * 100,
        np.nan
    )

    grouped["disappeared_within_3d_pct"] = np.where(
        grouped["observable_3d_count"] > 0,
        grouped["disappeared_within_3d_count"] / grouped["observable_3d_count"] * 100,
        np.nan
    )

    grouped["disappeared_within_7d_pct"] = np.where(
        grouped["observable_7d_count"] > 0,
        grouped["disappeared_within_7d_count"] / grouped["observable_7d_count"] * 100,
        np.nan
    )

    grouped["data_role"] = data_role
    grouped["listing_type_filter"] = listing_type
    grouped["trade_type_filter"] = trade_type
    grouped["area_group_filter"] = f"吏곸젒?낅젰 {min_pyeong:g}~{max_pyeong:g}??
    grouped["price_group_filter"] = f"吏곸젒?낅젰 {min_price_manwon:,}~{max_price_manwon:,}留뚯썝"

    grouped = grouped.drop(columns=["active_days_sum"])

    return grouped


# ============================================================
# ?쒕낯 遺議??됱긽 ?щ텇瑜?
# ============================================================
def reclassify_filtered_data(df, thresholds):
    df = df.copy()

    min_condition_listings = thresholds["min_condition_listings"]
    min_avg_online_inventory = thresholds["min_avg_online_inventory"]
    min_observable_7d = thresholds["min_observable_7d"]

    df["sample_reason"] = "遺꾩꽍 媛??

    df.loc[
        df["condition_listing_count"] < min_condition_listings,
        "sample_reason"
    ] = f"議곌굔 異⑹” 留ㅻЪ ??{min_condition_listings}媛?誘몃쭔"

    df.loc[
        df["avg_online_inventory"] < min_avg_online_inventory,
        "sample_reason"
    ] = f"?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??{min_avg_online_inventory}媛?誘몃쭔"

    df.loc[
        df["observable_7d_count"] < min_observable_7d,
        "sample_reason"
    ] = f"7??愿痢?媛??留ㅻЪ ??{min_observable_7d}媛?誘몃쭔"

    df["sample_status"] = np.where(
        df["sample_reason"] == "遺꾩꽍 媛??,
        "遺꾩꽍 媛??,
        "?쒕낯 遺議?
    )

    df["opportunity_level"] = "?댁꽍 二쇱쓽"
    df["competition_level"] = "?댁꽍 二쇱쓽"
    df["map_label"] = "?쒕낯 遺議?吏??
    df["map_color_type"] = "sample_low"
    df["map_color_hex"] = "#555555"

    valid = (
        (df["sample_status"] == "遺꾩꽍 媛??)
        & df["new_per_100_existing_weekly"].notna()
        & df["disappeared_within_7d_pct"].notna()
        & np.isfinite(df["new_per_100_existing_weekly"])
        & np.isfinite(df["disappeared_within_7d_pct"])
    )

    if valid.sum() == 0:
        return df

    opportunity_median = df.loc[valid, "new_per_100_existing_weekly"].median()
    competition_median = df.loc[valid, "disappeared_within_7d_pct"].median()

    df.loc[valid, "opportunity_level"] = np.where(
        df.loc[valid, "new_per_100_existing_weekly"] >= opportunity_median,
        "?믪쓬",
        "??쓬"
    )

    df.loc[valid, "competition_level"] = np.where(
        df.loc[valid, "disappeared_within_7d_pct"] >= competition_median,
        "?믪쓬",
        "??쓬"
    )

    red = (
        valid
        & (df["opportunity_level"] == "?믪쓬")
        & (df["competition_level"] == "?믪쓬")
    )

    blue = (
        valid
        & (df["opportunity_level"] == "?믪쓬")
        & (df["competition_level"] == "??쓬")
    )

    purple = (
        valid
        & (df["opportunity_level"] == "??쓬")
        & (df["competition_level"] == "?믪쓬")
    )

    light_gray = (
        valid
        & (df["opportunity_level"] == "??쓬")
        & (df["competition_level"] == "??쓬")
    )

    df.loc[red, "map_label"] = "湲고쉶 留롮?留?鍮좊Ⅸ 寃곗젙 ?꾩슂"
    df.loc[red, "map_color_type"] = "red"
    df.loc[red, "map_color_hex"] = "#E74C3C"

    df.loc[blue, "map_label"] = "?좏깮 媛?μ꽦???믪? 吏??
    df.loc[blue, "map_color_type"] = "blue"
    df.loc[blue, "map_color_hex"] = "#2F80ED"

    df.loc[purple, "map_label"] = "留ㅻЪ ?쒕Ъ怨?寃쎌웳 鍮좊Ⅸ 吏??
    df.loc[purple, "map_color_type"] = "purple"
    df.loc[purple, "map_color_hex"] = "#8E44AD"

    df.loc[light_gray, "map_label"] = "留ㅻЪ ?쒕Ъ吏留?寃???쒓컙 ?덈뒗 吏??
    df.loc[light_gray, "map_color_type"] = "light_gray"
    df.loc[light_gray, "map_color_hex"] = "#D9D9D9"

    return df


# ============================================================
# 吏??留뚮뱾湲?
# ============================================================
def make_color_badge(label):
    color = COLOR_MAP.get(label, "#999999")
    text_color = "black" if label == "留ㅻЪ ?쒕Ъ吏留?寃???쒓컙 ?덈뒗 吏?? else "white"

    return (
        f"<span style='background-color:{color}; color:{text_color}; "
        f"padding:5px 12px; border-radius:999px; font-size:14px; font-weight:600;'>"
        f"{label}</span>"
    )


def make_map_geojson(boundary_geojson, filtered_df, show_sample_low=True):
    metric_df = filtered_df.copy()

    if not show_sample_low:
        metric_df = metric_df[metric_df["sample_status"] == "遺꾩꽍 媛??].copy()

    metric_df = metric_df.drop_duplicates("region_key")

    metric_lookup = {}

    for _, row in metric_df.iterrows():
        metric_lookup[row["region_key"]] = row.to_dict()

    new_features = []

    for feature in boundary_geojson.get("features", []):
        props = feature.get("properties", {})
        boundary_key = props.get("region_key", "")

        if boundary_key not in metric_lookup:
            continue

        row = metric_lookup[boundary_key]

        rgba = hex_to_rgba(row.get("map_color_hex", "#999999"), alpha=185)

        new_feature = {
            "type": "Feature",
            "geometry": feature.get("geometry"),
            "properties": {
                "region_dong": row.get("region_dong", ""),
                "map_label": row.get("map_label", ""),
                "sample_status": row.get("sample_status", ""),
                "sample_reason": row.get("sample_reason", ""),
                "condition_listing_count": int(safe_float(row.get("condition_listing_count", 0), 0)),
                "avg_online_inventory": round(safe_float(row.get("avg_online_inventory", 0), 0), 2),
                "weekly_new_count": round(safe_float(row.get("weekly_new_count", 0), 0), 2),
                "new_per_100_existing_weekly": round(
                    safe_float(row.get("new_per_100_existing_weekly", 0), 0), 2
                ),
                "disappeared_within_7d_pct": round(
                    safe_float(row.get("disappeared_within_7d_pct", 0), 0), 2
                ),
                "fill_r": rgba[0],
                "fill_g": rgba[1],
                "fill_b": rgba[2],
                "fill_a": rgba[3],
            }
        }

        new_features.append(new_feature)

    return {
        "type": "FeatureCollection",
        "features": new_features
    }


def show_pydeck_map(map_geojson):
    layer = pdk.Layer(
        "GeoJsonLayer",
        data=map_geojson,
        pickable=True,
        stroked=True,
        filled=True,
        extruded=False,
        get_fill_color="[properties.fill_r, properties.fill_g, properties.fill_b, properties.fill_a]",
        get_line_color="[80, 80, 80, 160]",
        get_line_width=35,
        line_width_min_pixels=1,
    )

    view_state = pdk.ViewState(
        latitude=37.55,
        longitude=127.05,
        zoom=8.2,
        pitch=0,
    )

    tooltip = {
        "html": """
        <b>{region_dong}</b><br/>
        ?좏삎: {map_label}<br/>
        ?쒕낯 ?곹깭: {sample_status}<br/>
        ?쒕낯 ?ъ쑀: {sample_reason}<br/>
        議곌굔 異⑹” 留ㅻЪ ?? {condition_listing_count}<br/>
        ?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ?? {avg_online_inventory}<br/>
        二쇰떦 ?좉퇋 留ㅻЪ ?? {weekly_new_count}<br/>
        100嫄대떦 二쇰떦 ?좉퇋 ?깆옣: {new_per_100_existing_weekly}<br/>
        7???대궡 ?뚮㈇ 鍮꾩쑉: {disappeared_within_7d_pct}%
        """,
        "style": {
            "backgroundColor": "white",
            "color": "black",
            "fontSize": "12px",
        },
    }

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style="light",
    )

    st.pydeck_chart(deck, use_container_width=True)


# ============================================================
# ???쒖옉
# ============================================================
if not METRICS_FILE.exists():
    st.error(f"吏???뚯씪???놁뒿?덈떎: {METRICS_FILE}")
    st.stop()

if not MAP_FILE.exists():
    st.error(f"吏???뚯씪???놁뒿?덈떎: {MAP_FILE}")
    st.info("癒쇱? 04_make_emd_join_ready.py瑜??ㅽ뻾?댁꽌 emd_boundary_join_ready.geojson??留뚮뱾?댁빞 ?⑸땲??")
    st.stop()

metrics_df = load_metrics(METRICS_FILE.stat().st_mtime)
boundary_geojson = load_map(MAP_FILE.stat().st_mtime)

st.title("?룧 議곌굔蹂??좉퇋 留ㅻЪ ?깆옣 媛?μ꽦 吏??)
st.caption(
    "珥덈낫?먮뒗 異붿쿇 硫댁쟻?쨌媛寃⑸?瑜??좏깮?섍퀬, 援ъ껜?곸씤 議곌굔???덈뒗 ?ъ슜?먮뒗 ?됱닔? 媛寃⑹쓣 吏곸젒 ?낅젰?????덉뒿?덈떎."
)

# ============================================================
# ?ъ씠?쒕컮
# ============================================================
st.sidebar.header("議곌굔 ?좏깮")

data_role = st.sidebar.selectbox(
    "遺꾩꽍 ?곗씠??,
    sorted(metrics_df["data_role"].dropna().unique())
)

thresholds = get_sample_thresholds(data_role)

condition_mode = st.sidebar.radio(
    "議곌굔 ?낅젰 諛⑹떇",
    ["異붿쿇 湲곗? ?ъ슜", "?됱닔쨌媛寃?吏곸젒 ?낅젰"],
    index=0
)

st.sidebar.caption(
    "異붿쿇 湲곗?? 泥섏쓬 吏묒쓣 援ы븯???ъ슜?먮? ?꾪븳 媛꾨떒 ?좏깮 諛⑹떇?닿퀬, "
    "吏곸젒 ?낅젰? ?먰븯???됱닔? ?덉궛???뚭퀬 ?덈뒗 ?ъ슜?먮? ?꾪븳 諛⑹떇?낅땲??"
)

# ============================================================
# 異붿쿇 湲곗? 紐⑤뱶
# ============================================================
if condition_mode == "異붿쿇 湲곗? ?ъ슜":
    role_df = metrics_df[metrics_df["data_role"] == data_role].copy()

    listing_type = st.sidebar.selectbox(
        "留ㅻЪ?좏삎",
        sorted(role_df["listing_type_filter"].dropna().unique())
    )

    type_df = role_df[role_df["listing_type_filter"] == listing_type].copy()

    trade_type = st.sidebar.selectbox(
        "嫄곕옒?좏삎",
        sorted(type_df["trade_type_filter"].dropna().unique())
    )

    trade_df = type_df[type_df["trade_type_filter"] == trade_type].copy()

    area_group = st.sidebar.selectbox(
        "異붿쿇 硫댁쟻?",
        sorted(trade_df["area_group_filter"].dropna().unique())
    )

    area_df = trade_df[trade_df["area_group_filter"] == area_group].copy()

    price_group = st.sidebar.selectbox(
        "異붿쿇 媛寃⑸?",
        sorted(area_df["price_group_filter"].dropna().unique())
    )

    filtered = filter_precomputed_metrics(
        metrics_df,
        data_role,
        listing_type,
        trade_type,
        area_group,
        price_group
    )

    condition_summary = (
        f"{data_role} / {listing_type} / {trade_type} / "
        f"{area_group} / {price_group}"
    )

# ============================================================
# 吏곸젒 ?낅젰 紐⑤뱶
# ============================================================
else:
    raw_file = ZIGBANG_RAW_FILE if "吏곷갑" in data_role else NAVER_RAW_FILE

    if not raw_file.exists():
        st.error(f"?먮낯 ?쒖????뚯씪???놁뒿?덈떎: {raw_file}")
        st.stop()

    raw_df = load_raw_data(data_role, raw_file.stat().st_mtime)

    listing_choices = ["?꾩껜"] + sorted(raw_df["listing_type"].dropna().unique())

    listing_type = st.sidebar.selectbox(
        "留ㅻЪ?좏삎",
        listing_choices
    )

    raw_for_trade = raw_df.copy()

    if listing_type != "?꾩껜":
        raw_for_trade = raw_for_trade[raw_for_trade["listing_type"] == listing_type].copy()

    trade_choices = ["?꾩껜"] + sorted(raw_for_trade["trade_type"].dropna().unique())

    trade_type = st.sidebar.selectbox(
        "嫄곕옒?좏삎",
        trade_choices
    )

    st.sidebar.divider()
    st.sidebar.write("### ?됱닔 吏곸젒 ?낅젰")

    col_a, col_b = st.sidebar.columns(2)

    with col_a:
        min_pyeong = st.number_input(
            "理쒖냼 ?됱닔",
            min_value=0.0,
            value=0.0,
            step=1.0,
        )

    with col_b:
        max_pyeong = st.number_input(
            "理쒕? ?됱닔",
            min_value=0.0,
            value=999.0,
            step=1.0,
        )

    st.sidebar.caption("??1??= 3.3058?〓줈 蹂?섑븯???꾩슜硫댁쟻 湲곗??쇰줈 怨꾩궛?⑸땲??")

    st.sidebar.write("### 媛寃?吏곸젒 ?낅젰")

    col_c, col_d = st.sidebar.columns(2)

    with col_c:
        min_price_manwon = st.number_input(
            "理쒖냼 媛寃?留뚯썝)",
            min_value=0,
            value=0,
            step=1000,
        )

    with col_d:
        max_price_manwon = st.number_input(
            "理쒕? 媛寃?留뚯썝)",
            min_value=0,
            value=9999999,
            step=1000,
        )

    st.sidebar.caption("?? 3??= 30000, 5??= 50000, 10??= 100000")

    if min_pyeong > max_pyeong:
        st.error("理쒖냼 ?됱닔媛 理쒕? ?됱닔蹂대떎 ?쎈땲??")
        st.stop()

    if min_price_manwon > max_price_manwon:
        st.error("理쒖냼 媛寃⑹씠 理쒕? 媛寃⑸낫???쎈땲??")
        st.stop()

    filtered = calculate_custom_metrics(
        raw_df=raw_df,
        data_role=data_role,
        listing_type=listing_type,
        trade_type=trade_type,
        min_pyeong=min_pyeong,
        max_pyeong=max_pyeong,
        min_price_manwon=min_price_manwon,
        max_price_manwon=max_price_manwon,
    )

    area_group = f"吏곸젒?낅젰 {min_pyeong:g}~{max_pyeong:g}??
    price_group = f"吏곸젒?낅젰 {min_price_manwon:,}~{max_price_manwon:,}留뚯썝"

    condition_summary = (
        f"{data_role} / {listing_type} / {trade_type} / "
        f"{min_pyeong:g}~{max_pyeong:g}??/ "
        f"{min_price_manwon:,}~{max_price_manwon:,}留뚯썝"
    )

if filtered.empty:
    st.warning("?좏깮??議곌굔???대떦?섎뒗 寃곌낵媛 ?놁뒿?덈떎.")
    st.stop()

filtered = reclassify_filtered_data(filtered, thresholds)

# ============================================================
# ?ъ씠?쒕컮 ?쒕낯 湲곗?
# ============================================================
st.sidebar.divider()

st.sidebar.write("### ?꾩옱 ?곸슜 ?쒕낯 湲곗?")
st.sidebar.info(thresholds["label"])
st.sidebar.markdown(f"- 議곌굔 異⑹” 留ㅻЪ ??**{thresholds['min_condition_listings']}媛??댁긽**")
st.sidebar.markdown(f"- ?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??**{thresholds['min_avg_online_inventory']}媛??댁긽**")
st.sidebar.markdown(f"- 7??愿痢?媛??留ㅻЪ ??**{thresholds['min_observable_7d']}媛??댁긽**")

st.sidebar.divider()

st.sidebar.write("### ?됱긽 ?섎?")
st.sidebar.markdown("?뵶 **湲고쉶 留롮?留?鍮좊Ⅸ 寃곗젙 ?꾩슂**")
st.sidebar.markdown("?뵷 **?좏깮 媛?μ꽦???믪? 吏??*")
st.sidebar.markdown("?윢 **留ㅻЪ ?쒕Ъ怨?寃쎌웳 鍮좊Ⅸ 吏??*")
st.sidebar.markdown("??**留ㅻЪ ?쒕Ъ吏留?寃???쒓컙 ?덈뒗 吏??*")
st.sidebar.markdown("??**?쒕낯 遺議?吏??*")

# ============================================================
# ?좏깮 議곌굔 ?쒖떆
# ============================================================
st.subheader("?좏깮 議곌굔")
st.write(f"**{condition_summary}**")

st.caption(
    f"議곌굔 ?낅젰 諛⑹떇: {condition_mode} / "
    f"?꾩옱 ?쒕낯 湲곗?: {thresholds['label']} "
    f"({thresholds['min_condition_listings']} / "
    f"{thresholds['min_avg_online_inventory']} / "
    f"{thresholds['min_observable_7d']})"
)

total_regions = len(filtered)
available_regions = (filtered["sample_status"] == "遺꾩꽍 媛??).sum()
low_sample_regions = (filtered["sample_status"] == "?쒕낯 遺議?).sum()
avg_disappear_7d = filtered.loc[
    filtered["sample_status"] == "遺꾩꽍 媛??,
    "disappeared_within_7d_pct"
].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("?띾㈃????, f"{total_regions:,}媛?)
col2.metric("遺꾩꽍 媛??吏??, f"{available_regions:,}媛?)
col3.metric("?쒕낯 遺議?吏??, f"{low_sample_regions:,}媛?)
col4.metric(
    "?됯퇏 7???대궡 ?뚮㈇ 鍮꾩쑉",
    "-" if pd.isna(avg_disappear_7d) else f"{avg_disappear_7d:.1f}%"
)

st.divider()

# ============================================================
# ?ㅼ젣 ?띾㈃??吏??
# ============================================================
st.subheader("?띾㈃??吏??)

show_sample_low_on_map = st.checkbox(
    "吏?꾩뿉 ?쒕낯 遺議?吏??룄 ?쒖떆",
    value=True
)

map_geojson = make_map_geojson(
    boundary_geojson,
    filtered,
    show_sample_low=show_sample_low_on_map
)

map_region_count = len(map_geojson.get("features", []))

if map_region_count == 0:
    st.warning("?꾩옱 議곌굔?먯꽌 吏?꾩뿉 ?쒖떆?????덈뒗 ?띾㈃?숈씠 ?놁뒿?덈떎.")
else:
    st.caption(f"吏???쒖떆 ?띾㈃???? {map_region_count:,}媛?)
    show_pydeck_map(map_geojson)

st.caption(
    "???됱긽???녿뒗 吏??? ?꾩옱 議곌굔?먯꽌 遺꾩꽍 ?곗씠?곌? ?녾굅??寃쎄퀎? ?곗씠?곌? 留ㅼ묶?섏? ?딆? 吏??엯?덈떎. "
    "寃???吏??? ?곗씠?곕뒗 ?덉쑝???쒕낯 湲곗???異⑹”?섏? 紐삵븳 吏??엯?덈떎."
)

st.divider()

# ============================================================
# 吏???됱긽 遺꾨쪟 寃곌낵
# ============================================================
st.subheader("吏???됱긽 遺꾨쪟 寃곌낵")

label_counts = (
    filtered["map_label"]
    .value_counts()
    .reindex(LABEL_ORDER)
    .fillna(0)
    .astype(int)
    .reset_index()
)

label_counts.columns = ["吏???좏삎", "?띾㈃????]

cols = st.columns(5)

for i, row in label_counts.iterrows():
    label = row["吏???좏삎"]
    count = int(row["?띾㈃????])

    with cols[i]:
        st.markdown(make_color_badge(label), unsafe_allow_html=True)
        st.metric("?띾㈃????, f"{count:,}")

st.divider()

# ============================================================
# 湲고쉶???믪? ?띾㈃??Top 10
# ============================================================
st.subheader("湲고쉶???믪? ?띾㈃??Top 10")
st.caption("湲곗?: 湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??)

available_df = filtered[filtered["sample_status"] == "遺꾩꽍 媛??].copy()

top_opportunity = (
    available_df
    .sort_values("new_per_100_existing_weekly", ascending=False)
    .head(10)
    .copy()
)

if top_opportunity.empty:
    st.info("遺꾩꽍 媛?ν븳 ?띾㈃?숈씠 ?놁뒿?덈떎.")
else:
    chart_top = top_opportunity[
        ["region_dong", "new_per_100_existing_weekly"]
    ].set_index("region_dong")

    st.bar_chart(chart_top)

    show_top = top_opportunity[
        [
            "region_dong",
            "condition_listing_count",
            "avg_online_inventory",
            "weekly_new_count",
            "new_per_100_existing_weekly",
            "disappeared_within_7d_pct",
            "map_label",
        ]
    ].copy()

    show_top.columns = [
        "?띾㈃??,
        "議곌굔 異⑹” 留ㅻЪ ??,
        "?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??,
        "二쇰떦 ?좉퇋 留ㅻЪ ??,
        "湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??,
        "7???대궡 ?뚮㈇ 鍮꾩쑉(%)",
        "吏???좏삎",
    ]

    show_top["?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??] = show_top["?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??].round(2)
    show_top["二쇰떦 ?좉퇋 留ㅻЪ ??] = show_top["二쇰떦 ?좉퇋 留ㅻЪ ??].round(2)
    show_top["湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??] = show_top[
        "湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??
    ].round(2)
    show_top["7???대궡 ?뚮㈇ 鍮꾩쑉(%)"] = show_top["7???대궡 ?뚮㈇ 鍮꾩쑉(%)"].round(2)

    st.dataframe(show_top, use_container_width=True, hide_index=True)

st.divider()

# ============================================================
# ?띾㈃?숇퀎 ?꾩껜 寃곌낵
# ============================================================
st.subheader("?띾㈃?숇퀎 ?꾩껜 寃곌낵")

show_only_available = st.checkbox(
    "遺꾩꽍 媛??吏??쭔 蹂닿린",
    value=True
)

sort_option = st.selectbox(
    "?뺣젹 湲곗?",
    [
        "湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??,
        "7???대궡 ?뚮㈇ 鍮꾩쑉",
        "議곌굔 異⑹” 留ㅻЪ ??,
        "吏??챸",
    ]
)

result_table = filtered.copy()

if show_only_available:
    result_table = result_table[result_table["sample_status"] == "遺꾩꽍 媛??]

if sort_option == "湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??:
    result_table = result_table.sort_values("new_per_100_existing_weekly", ascending=False)
elif sort_option == "7???대궡 ?뚮㈇ 鍮꾩쑉":
    result_table = result_table.sort_values("disappeared_within_7d_pct", ascending=False)
elif sort_option == "議곌굔 異⑹” 留ㅻЪ ??:
    result_table = result_table.sort_values("condition_listing_count", ascending=False)
else:
    result_table = result_table.sort_values("region_dong")

result_table_show = result_table[
    [
        "region_dong",
        "condition_listing_count",
        "avg_online_inventory",
        "weekly_new_count",
        "new_per_100_existing_weekly",
        "observable_7d_count",
        "disappeared_within_7d_count",
        "disappeared_within_7d_pct",
        "sample_status",
        "sample_reason",
        "map_label",
    ]
].copy()

result_table_show.columns = [
    "?띾㈃??,
    "議곌굔 異⑹” 留ㅻЪ ??,
    "?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??,
    "二쇰떦 ?좉퇋 留ㅻЪ ??,
    "湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??,
    "7??愿痢?媛??留ㅻЪ ??,
    "7???대궡 ?뚮㈇ 留ㅻЪ ??,
    "7???대궡 ?뚮㈇ 鍮꾩쑉(%)",
    "?쒕낯 ?곹깭",
    "?쒕낯 遺議??ъ쑀",
    "吏???좏삎",
]

round_cols = [
    "?됯퇏 湲곗〈 ?⑤씪??留ㅻЪ ??,
    "二쇰떦 ?좉퇋 留ㅻЪ ??,
    "湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??,
    "7???대궡 ?뚮㈇ 鍮꾩쑉(%)",
]

for c in round_cols:
    result_table_show[c] = pd.to_numeric(result_table_show[c], errors="coerce").round(2)

st.dataframe(
    result_table_show,
    use_container_width=True,
    height=500,
    hide_index=True
)

csv = result_table_show.to_csv(index=False, encoding="utf-8-sig")

st.download_button(
    label="?꾩옱 議곌굔 寃곌낵 CSV ?ㅼ슫濡쒕뱶",
    data=csv,
    file_name="filtered_region_metrics.csv",
    mime="text/csv"
)

st.divider()

# ============================================================
# 吏???댁꽍
# ============================================================
st.subheader("吏???댁꽍")

st.markdown(
    """
- **異붿쿇 湲곗? ?ъ슜**? 泥섏쓬 吏묒쓣 援ы븯???ъ슜?먮? ?꾪빐 硫댁쟻?? 媛寃⑸?瑜?媛꾨떒???좏깮?섎뒗 諛⑹떇?낅땲??
- **?됱닔쨌媛寃?吏곸젒 ?낅젰**? ?먰븯???됱닔? ?덉궛 踰붿쐞瑜??뚭퀬 ?덈뒗 ?ъ슜?먮? ?꾪븳 諛⑹떇?낅땲??
- 吏곸젒 ?낅젰 紐⑤뱶?먯꽌???ъ슜?먭? ?낅젰???됱닔? 媛寃?踰붿쐞瑜?湲곗??쇰줈 ?먮낯 ?쒖????곗씠?곕? ?ㅼ떆 ?꾪꽣留곹븳 ???띾㈃?숇퀎 吏?쒕? 利됱꽍 怨꾩궛?⑸땲??
- **湲곗〈 ?⑤씪??留ㅻЪ 100嫄대떦 二쇰떦 ?좉퇋 ?깆옣 留ㅻЪ ??*??吏??퀎 留ㅻЪ 洹쒕え 李⑥씠瑜?蹂댁젙?섍린 ?꾪븳 ?듭떖 吏?쒖엯?덈떎.
- 媛믪씠 ?믪쓣?섎줉 湲곗〈 留ㅻЪ 洹쒕え ?鍮???留ㅻЪ???먯＜ ?깆옣?섎뒗 吏??엯?덈떎.
- **7???대궡 ?뚮㈇ 鍮꾩쑉**? 留ㅻЪ???깆옣????吏㏃? 湲곌컙 ?덉뿉 ?щ씪吏???뺣룄瑜??섑??낅땲??
- **?ㅼ씠踰??꾪뙆??*??留ㅻЪ?됱씠 留롪린 ?뚮Ц??30 / 30 / 30 湲곗????곸슜?덉뒿?덈떎.
- **吏곷갑 鍮꾩븘?뚰듃**???띾㈃???⑥쐞 ?쒕낯???묎린 ?뚮Ц??10 / 5 / 10 ?꾪솕 湲곗????곸슜?덉뒿?덈떎.
- 寃???吏??? ?곗씠?곕뒗 ?덉쑝???쒕낯 湲곗???異⑹”?섏? 紐삵븳 吏??엯?덈떎.
- ?됱긽???녿뒗 吏??? ?꾩옱 議곌굔?먯꽌 遺꾩꽍 ?곗씠?곌? ?녾굅??寃쎄퀎? ?곗씠?곌? 留ㅼ묶?섏? ?딆? 吏??엯?덈떎.
"""
)
