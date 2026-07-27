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
    page_title="조건별 신규 매물 등장 가능성 지도",
    page_icon="🏠",
    layout="wide"
)

# ============================================================
# 색상 기준
# ============================================================
COLOR_MAP = {
    "기회 많지만 빠른 결정 필요": "#E74C3C",
    "선택 가능성이 높은 지역": "#2F80ED",
    "매물 드물고 경쟁 빠른 지역": "#8E44AD",
    "매물 드물지만 검토 시간 있는 지역": "#D9D9D9",
    "표본 부족 지역": "#555555",
}

LABEL_ORDER = [
    "기회 많지만 빠른 결정 필요",
    "선택 가능성이 높은 지역",
    "매물 드물고 경쟁 빠른 지역",
    "매물 드물지만 검토 시간 있는 지역",
    "표본 부족 지역",
]

PYEONG_TO_M2 = 3.3058


# ============================================================
# 문자열 정리
# ============================================================
def clean_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def normalize_name(x):
    s = clean_text(x)
    s = s.replace(" ", "")
    s = s.replace("　", "")
    s = s.replace("·", "")
    s = s.replace(".", "")
    return s


def clean_sigungu_name(x):
    s = clean_text(x)

    prefixes = [
        "서울 ", "부산 ", "대구 ", "인천 ", "광주 ", "대전 ", "울산 ", "세종 ",
        "경기 ", "강원 ", "충북 ", "충남 ", "전북 ", "전남 ", "경북 ", "경남 ", "제주 "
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
# 데이터별 표본 기준
# ============================================================
def get_sample_thresholds(data_role):
    if "직방" in str(data_role):
        return {
            "label": "직방 비아파트 완화 기준",
            "min_condition_listings": 10,
            "min_avg_online_inventory": 5,
            "min_observable_7d": 10,
        }

    return {
        "label": "네이버 아파트 기본 기준",
        "min_condition_listings": 30,
        "min_avg_online_inventory": 30,
        "min_observable_7d": 30,
    }


# ============================================================
# 데이터 불러오기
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
    if "직방" in str(data_role):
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

    if "직방" in str(data_role) and "비아파트" in str(data_role):
        if "listing_type" in df.columns:
            df = df[df["listing_type"] != "아파트"].copy()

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
# 추천 기준 필터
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
# 직접 입력 필터 + 즉석 지표 계산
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

    if listing_type != "전체":
        df = df[df["listing_type"] == listing_type].copy()

    if trade_type != "전체":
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
    grouped["area_group_filter"] = f"직접입력 {min_pyeong:g}~{max_pyeong:g}평"
    grouped["price_group_filter"] = f"직접입력 {min_price_manwon:,}~{max_price_manwon:,}만원"

    grouped = grouped.drop(columns=["active_days_sum"])

    return grouped


# ============================================================
# 표본 부족/색상 재분류
# ============================================================
def reclassify_filtered_data(df, thresholds):
    df = df.copy()

    min_condition_listings = thresholds["min_condition_listings"]
    min_avg_online_inventory = thresholds["min_avg_online_inventory"]
    min_observable_7d = thresholds["min_observable_7d"]

    df["sample_reason"] = "분석 가능"

    df.loc[
        df["condition_listing_count"] < min_condition_listings,
        "sample_reason"
    ] = f"조건 충족 매물 수 {min_condition_listings}개 미만"

    df.loc[
        df["avg_online_inventory"] < min_avg_online_inventory,
        "sample_reason"
    ] = f"평균 기존 온라인 매물 수 {min_avg_online_inventory}개 미만"

    df.loc[
        df["observable_7d_count"] < min_observable_7d,
        "sample_reason"
    ] = f"7일 관측 가능 매물 수 {min_observable_7d}개 미만"

    df["sample_status"] = np.where(
        df["sample_reason"] == "분석 가능",
        "분석 가능",
        "표본 부족"
    )

    df["opportunity_level"] = "해석 주의"
    df["competition_level"] = "해석 주의"
    df["map_label"] = "표본 부족 지역"
    df["map_color_type"] = "sample_low"
    df["map_color_hex"] = "#555555"

    valid = (
        (df["sample_status"] == "분석 가능")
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
        "높음",
        "낮음"
    )

    df.loc[valid, "competition_level"] = np.where(
        df.loc[valid, "disappeared_within_7d_pct"] >= competition_median,
        "높음",
        "낮음"
    )

    red = (
        valid
        & (df["opportunity_level"] == "높음")
        & (df["competition_level"] == "높음")
    )

    blue = (
        valid
        & (df["opportunity_level"] == "높음")
        & (df["competition_level"] == "낮음")
    )

    purple = (
        valid
        & (df["opportunity_level"] == "낮음")
        & (df["competition_level"] == "높음")
    )

    light_gray = (
        valid
        & (df["opportunity_level"] == "낮음")
        & (df["competition_level"] == "낮음")
    )

    df.loc[red, "map_label"] = "기회 많지만 빠른 결정 필요"
    df.loc[red, "map_color_type"] = "red"
    df.loc[red, "map_color_hex"] = "#E74C3C"

    df.loc[blue, "map_label"] = "선택 가능성이 높은 지역"
    df.loc[blue, "map_color_type"] = "blue"
    df.loc[blue, "map_color_hex"] = "#2F80ED"

    df.loc[purple, "map_label"] = "매물 드물고 경쟁 빠른 지역"
    df.loc[purple, "map_color_type"] = "purple"
    df.loc[purple, "map_color_hex"] = "#8E44AD"

    df.loc[light_gray, "map_label"] = "매물 드물지만 검토 시간 있는 지역"
    df.loc[light_gray, "map_color_type"] = "light_gray"
    df.loc[light_gray, "map_color_hex"] = "#D9D9D9"

    return df


# ============================================================
# 지도 만들기
# ============================================================
def make_color_badge(label):
    color = COLOR_MAP.get(label, "#999999")
    text_color = "black" if label == "매물 드물지만 검토 시간 있는 지역" else "white"

    return (
        f"<span style='background-color:{color}; color:{text_color}; "
        f"padding:5px 12px; border-radius:999px; font-size:14px; font-weight:600;'>"
        f"{label}</span>"
    )


def make_map_geojson(boundary_geojson, filtered_df, show_sample_low=True):
    metric_df = filtered_df.copy()

    if not show_sample_low:
        metric_df = metric_df[metric_df["sample_status"] == "분석 가능"].copy()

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
        유형: {map_label}<br/>
        표본 상태: {sample_status}<br/>
        표본 사유: {sample_reason}<br/>
        조건 충족 매물 수: {condition_listing_count}<br/>
        평균 기존 온라인 매물 수: {avg_online_inventory}<br/>
        주당 신규 매물 수: {weekly_new_count}<br/>
        100건당 주당 신규 등장: {new_per_100_existing_weekly}<br/>
        7일 이내 소멸 비율: {disappeared_within_7d_pct}%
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
# 앱 시작
# ============================================================
if not METRICS_FILE.exists():
    st.error(f"지표 파일이 없습니다: {METRICS_FILE}")
    st.stop()

if not MAP_FILE.exists():
    st.error(f"지도 파일이 없습니다: {MAP_FILE}")
    st.info("먼저 04_make_emd_join_ready.py를 실행해서 emd_boundary_join_ready.geojson을 만들어야 합니다.")
    st.stop()

metrics_df = load_metrics(METRICS_FILE.stat().st_mtime)
boundary_geojson = load_map(MAP_FILE.stat().st_mtime)

st.title("🏠 조건별 신규 매물 등장 가능성 지도")
st.caption(
    "초보자는 추천 면적대·가격대를 선택하고, 구체적인 조건이 있는 사용자는 평수와 가격을 직접 입력할 수 있습니다."
)

# ============================================================
# 사이드바
# ============================================================
st.sidebar.header("조건 선택")

data_role = st.sidebar.selectbox(
    "분석 데이터",
    sorted(metrics_df["data_role"].dropna().unique())
)

thresholds = get_sample_thresholds(data_role)

condition_mode = st.sidebar.radio(
    "조건 입력 방식",
    ["추천 기준 사용", "평수·가격 직접 입력"],
    index=0
)

st.sidebar.caption(
    "추천 기준은 처음 집을 구하는 사용자를 위한 간단 선택 방식이고, "
    "직접 입력은 원하는 평수와 예산을 알고 있는 사용자를 위한 방식입니다."
)

# ============================================================
# 추천 기준 모드
# ============================================================
if condition_mode == "추천 기준 사용":
    role_df = metrics_df[metrics_df["data_role"] == data_role].copy()

    listing_type = st.sidebar.selectbox(
        "매물유형",
        sorted(role_df["listing_type_filter"].dropna().unique())
    )

    type_df = role_df[role_df["listing_type_filter"] == listing_type].copy()

    trade_type = st.sidebar.selectbox(
        "거래유형",
        sorted(type_df["trade_type_filter"].dropna().unique())
    )

    trade_df = type_df[type_df["trade_type_filter"] == trade_type].copy()

    area_group = st.sidebar.selectbox(
        "추천 면적대",
        sorted(trade_df["area_group_filter"].dropna().unique())
    )

    area_df = trade_df[trade_df["area_group_filter"] == area_group].copy()

    price_group = st.sidebar.selectbox(
        "추천 가격대",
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
# 직접 입력 모드
# ============================================================
else:
    raw_file = ZIGBANG_RAW_FILE if "직방" in data_role else NAVER_RAW_FILE

    if not raw_file.exists():
        st.error(f"원본 표준화 파일이 없습니다: {raw_file}")
        st.stop()

    raw_df = load_raw_data(data_role, raw_file.stat().st_mtime)

    listing_choices = ["전체"] + sorted(raw_df["listing_type"].dropna().unique())

    listing_type = st.sidebar.selectbox(
        "매물유형",
        listing_choices
    )

    raw_for_trade = raw_df.copy()

    if listing_type != "전체":
        raw_for_trade = raw_for_trade[raw_for_trade["listing_type"] == listing_type].copy()

    trade_choices = ["전체"] + sorted(raw_for_trade["trade_type"].dropna().unique())

    trade_type = st.sidebar.selectbox(
        "거래유형",
        trade_choices
    )

    st.sidebar.divider()
    st.sidebar.write("### 평수 직접 입력")

    col_a, col_b = st.sidebar.columns(2)

    with col_a:
        min_pyeong = st.number_input(
            "최소 평수",
            min_value=0.0,
            value=0.0,
            step=1.0,
        )

    with col_b:
        max_pyeong = st.number_input(
            "최대 평수",
            min_value=0.0,
            value=999.0,
            step=1.0,
        )

    st.sidebar.caption("※ 1평 = 3.3058㎡로 변환하여 전용면적 기준으로 계산합니다.")

    st.sidebar.write("### 가격 직접 입력")

    col_c, col_d = st.sidebar.columns(2)

    with col_c:
        min_price_manwon = st.number_input(
            "최소 가격(만원)",
            min_value=0,
            value=0,
            step=1000,
        )

    with col_d:
        max_price_manwon = st.number_input(
            "최대 가격(만원)",
            min_value=0,
            value=9999999,
            step=1000,
        )

    st.sidebar.caption("예: 3억 = 30000, 5억 = 50000, 10억 = 100000")

    if min_pyeong > max_pyeong:
        st.error("최소 평수가 최대 평수보다 큽니다.")
        st.stop()

    if min_price_manwon > max_price_manwon:
        st.error("최소 가격이 최대 가격보다 큽니다.")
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

    area_group = f"직접입력 {min_pyeong:g}~{max_pyeong:g}평"
    price_group = f"직접입력 {min_price_manwon:,}~{max_price_manwon:,}만원"

    condition_summary = (
        f"{data_role} / {listing_type} / {trade_type} / "
        f"{min_pyeong:g}~{max_pyeong:g}평 / "
        f"{min_price_manwon:,}~{max_price_manwon:,}만원"
    )

if filtered.empty:
    st.warning("선택한 조건에 해당하는 결과가 없습니다.")
    st.stop()

filtered = reclassify_filtered_data(filtered, thresholds)

# ============================================================
# 사이드바 표본 기준
# ============================================================
st.sidebar.divider()

st.sidebar.write("### 현재 적용 표본 기준")
st.sidebar.info(thresholds["label"])
st.sidebar.markdown(f"- 조건 충족 매물 수 **{thresholds['min_condition_listings']}개 이상**")
st.sidebar.markdown(f"- 평균 기존 온라인 매물 수 **{thresholds['min_avg_online_inventory']}개 이상**")
st.sidebar.markdown(f"- 7일 관측 가능 매물 수 **{thresholds['min_observable_7d']}개 이상**")

st.sidebar.divider()

st.sidebar.write("### 색상 의미")
st.sidebar.markdown("🔴 **기회 많지만 빠른 결정 필요**")
st.sidebar.markdown("🔵 **선택 가능성이 높은 지역**")
st.sidebar.markdown("🟣 **매물 드물고 경쟁 빠른 지역**")
st.sidebar.markdown("⚪ **매물 드물지만 검토 시간 있는 지역**")
st.sidebar.markdown("⚫ **표본 부족 지역**")

# ============================================================
# 선택 조건 표시
# ============================================================
st.subheader("선택 조건")
st.write(f"**{condition_summary}**")

st.caption(
    f"조건 입력 방식: {condition_mode} / "
    f"현재 표본 기준: {thresholds['label']} "
    f"({thresholds['min_condition_listings']} / "
    f"{thresholds['min_avg_online_inventory']} / "
    f"{thresholds['min_observable_7d']})"
)

total_regions = len(filtered)
available_regions = (filtered["sample_status"] == "분석 가능").sum()
low_sample_regions = (filtered["sample_status"] == "표본 부족").sum()
avg_disappear_7d = filtered.loc[
    filtered["sample_status"] == "분석 가능",
    "disappeared_within_7d_pct"
].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("읍면동 수", f"{total_regions:,}개")
col2.metric("분석 가능 지역", f"{available_regions:,}개")
col3.metric("표본 부족 지역", f"{low_sample_regions:,}개")
col4.metric(
    "평균 7일 이내 소멸 비율",
    "-" if pd.isna(avg_disappear_7d) else f"{avg_disappear_7d:.1f}%"
)

st.divider()

# ============================================================
# 실제 읍면동 지도
# ============================================================
st.subheader("읍면동 지도")

show_sample_low_on_map = st.checkbox(
    "지도에 표본 부족 지역도 표시",
    value=True
)

map_geojson = make_map_geojson(
    boundary_geojson,
    filtered,
    show_sample_low=show_sample_low_on_map
)

map_region_count = len(map_geojson.get("features", []))

if map_region_count == 0:
    st.warning("현재 조건에서 지도에 표시할 수 있는 읍면동이 없습니다.")
else:
    st.caption(f"지도 표시 읍면동 수: {map_region_count:,}개")
    show_pydeck_map(map_geojson)

st.caption(
    "※ 색상이 없는 지역은 현재 조건에서 분석 데이터가 없거나 경계와 데이터가 매칭되지 않은 지역입니다. "
    "검은색 지역은 데이터는 있으나 표본 기준을 충족하지 못한 지역입니다."
)

st.divider()

# ============================================================
# 지도 색상 분류 결과
# ============================================================
st.subheader("지도 색상 분류 결과")

label_counts = (
    filtered["map_label"]
    .value_counts()
    .reindex(LABEL_ORDER)
    .fillna(0)
    .astype(int)
    .reset_index()
)

label_counts.columns = ["지역 유형", "읍면동 수"]

cols = st.columns(5)

for i, row in label_counts.iterrows():
    label = row["지역 유형"]
    count = int(row["읍면동 수"])

    with cols[i]:
        st.markdown(make_color_badge(label), unsafe_allow_html=True)
        st.metric("읍면동 수", f"{count:,}")

st.divider()

# ============================================================
# 기회성 높은 읍면동 Top 10
# ============================================================
st.subheader("기회성 높은 읍면동 Top 10")
st.caption("기준: 기존 온라인 매물 100건당 주당 신규 등장 매물 수")

available_df = filtered[filtered["sample_status"] == "분석 가능"].copy()

top_opportunity = (
    available_df
    .sort_values("new_per_100_existing_weekly", ascending=False)
    .head(10)
    .copy()
)

if top_opportunity.empty:
    st.info("분석 가능한 읍면동이 없습니다.")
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
        "읍면동",
        "조건 충족 매물 수",
        "평균 기존 온라인 매물 수",
        "주당 신규 매물 수",
        "기존 온라인 매물 100건당 주당 신규 등장 매물 수",
        "7일 이내 소멸 비율(%)",
        "지역 유형",
    ]

    show_top["평균 기존 온라인 매물 수"] = show_top["평균 기존 온라인 매물 수"].round(2)
    show_top["주당 신규 매물 수"] = show_top["주당 신규 매물 수"].round(2)
    show_top["기존 온라인 매물 100건당 주당 신규 등장 매물 수"] = show_top[
        "기존 온라인 매물 100건당 주당 신규 등장 매물 수"
    ].round(2)
    show_top["7일 이내 소멸 비율(%)"] = show_top["7일 이내 소멸 비율(%)"].round(2)

    st.dataframe(show_top, use_container_width=True, hide_index=True)

st.divider()

# ============================================================
# 읍면동별 전체 결과
# ============================================================
st.subheader("읍면동별 전체 결과")

show_only_available = st.checkbox(
    "분석 가능 지역만 보기",
    value=True
)

sort_option = st.selectbox(
    "정렬 기준",
    [
        "기존 온라인 매물 100건당 주당 신규 등장 매물 수",
        "7일 이내 소멸 비율",
        "조건 충족 매물 수",
        "지역명",
    ]
)

result_table = filtered.copy()

if show_only_available:
    result_table = result_table[result_table["sample_status"] == "분석 가능"]

if sort_option == "기존 온라인 매물 100건당 주당 신규 등장 매물 수":
    result_table = result_table.sort_values("new_per_100_existing_weekly", ascending=False)
elif sort_option == "7일 이내 소멸 비율":
    result_table = result_table.sort_values("disappeared_within_7d_pct", ascending=False)
elif sort_option == "조건 충족 매물 수":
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
    "읍면동",
    "조건 충족 매물 수",
    "평균 기존 온라인 매물 수",
    "주당 신규 매물 수",
    "기존 온라인 매물 100건당 주당 신규 등장 매물 수",
    "7일 관측 가능 매물 수",
    "7일 이내 소멸 매물 수",
    "7일 이내 소멸 비율(%)",
    "표본 상태",
    "표본 부족 사유",
    "지역 유형",
]

round_cols = [
    "평균 기존 온라인 매물 수",
    "주당 신규 매물 수",
    "기존 온라인 매물 100건당 주당 신규 등장 매물 수",
    "7일 이내 소멸 비율(%)",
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
    label="현재 조건 결과 CSV 다운로드",
    data=csv,
    file_name="filtered_region_metrics.csv",
    mime="text/csv"
)

st.divider()

# ============================================================
# 지표 해석
# ============================================================
st.subheader("지표 해석")

st.markdown(
    """
- **추천 기준 사용**은 처음 집을 구하는 사용자를 위해 면적대와 가격대를 간단히 선택하는 방식입니다.
- **평수·가격 직접 입력**은 원하는 평수와 예산 범위를 알고 있는 사용자를 위한 방식입니다.
- 직접 입력 모드에서는 사용자가 입력한 평수와 가격 범위를 기준으로 원본 표준화 데이터를 다시 필터링한 뒤 읍면동별 지표를 즉석 계산합니다.
- **기존 온라인 매물 100건당 주당 신규 등장 매물 수**는 지역별 매물 규모 차이를 보정하기 위한 핵심 지표입니다.
- 값이 높을수록 기존 매물 규모 대비 새 매물이 자주 등장하는 지역입니다.
- **7일 이내 소멸 비율**은 매물이 등장한 뒤 짧은 기간 안에 사라지는 정도를 나타냅니다.
- **네이버 아파트**는 매물량이 많기 때문에 30 / 30 / 30 기준을 적용했습니다.
- **직방 비아파트**는 읍면동 단위 표본이 작기 때문에 10 / 5 / 10 완화 기준을 적용했습니다.
- 검은색 지역은 데이터는 있으나 표본 기준을 충족하지 못한 지역입니다.
- 색상이 없는 지역은 현재 조건에서 분석 데이터가 없거나 경계와 데이터가 매칭되지 않은 지역입니다.
"""
)