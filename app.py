import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 기본 설정
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
METRICS_FILE = BASE_DIR / "data_processed" / "site_region_metrics.csv.gz"

st.set_page_config(
    page_title="조건별 신규 매물 등장 가능성 지도",
    page_icon="🏠",
    layout="wide",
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


# ============================================================
# 표시용 지역명 정리
# ============================================================
def clean_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def clean_display_region_name(name):
    name = clean_text(name)
    name = " ".join(name.split())

    name = name.replace("서울특별시 서울 ", "서울특별시 ")
    name = name.replace("경기도 경기 ", "경기도 ")
    name = name.replace("인천광역시 인천 ", "인천광역시 ")

    return name


def short_display_region_name(name):
    name = clean_display_region_name(name)
    parts = name.split()

    if len(parts) == 0:
        return ""

    return parts[-1]


def make_region_display(row):
    sido = clean_text(row.get("sido", ""))
    sigungu = clean_text(row.get("sigungu", ""))
    eupmyeondong = clean_text(row.get("eupmyeondong", ""))

    raw = f"{sido} {sigungu} {eupmyeondong}".strip()
    return clean_display_region_name(raw)


def get_sample_threshold_text(data_role):
    if "직방" in str(data_role):
        return "직방 비아파트 완화 기준: 조건 충족 매물 수 10개 미만 또는 평균 기존 온라인 매물 수 5개 미만 또는 7일 관측 가능 매물 수 10개 미만"
    return "네이버 아파트 기본 기준: 조건 충족 매물 수 30개 미만 또는 평균 기존 온라인 매물 수 30개 미만 또는 7일 관측 가능 매물 수 30개 미만"


def get_sample_threshold_short(data_role):
    if "직방" in str(data_role):
        return "직방 비아파트: 10 / 5 / 10"
    return "네이버 아파트: 30 / 30 / 30"


# ============================================================
# 데이터 로드
# ============================================================
@st.cache_data
def load_metrics(file_mtime):
    if not METRICS_FILE.exists():
        st.error(f"파일을 찾을 수 없습니다: {METRICS_FILE}")
        st.stop()

    if str(METRICS_FILE).endswith(".gz"):
        df = pd.read_csv(METRICS_FILE, compression="gzip", low_memory=False)
    else:
        df = pd.read_csv(METRICS_FILE, low_memory=False)

    needed_cols = [
        "data_role",
        "listing_type_filter",
        "trade_type_filter",
        "area_group_filter",
        "price_group_filter",
        "sido",
        "sigungu",
        "eupmyeondong",
        "condition_listing_count",
        "avg_online_inventory",
        "weekly_new_count",
        "new_per_100_existing_weekly",
        "observable_7d_count",
        "disappeared_within_7d_count",
        "disappeared_within_7d_pct",
        "sample_status",
        "map_label",
        "sample_reason",
    ]

    for col in needed_cols:
        if col not in df.columns:
            df[col] = np.nan

    num_cols = [
        "condition_listing_count",
        "avg_online_inventory",
        "weekly_new_count",
        "new_per_100_existing_weekly",
        "observable_7d_count",
        "disappeared_within_7d_count",
        "disappeared_within_7d_pct",
    ]

    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["표시 지역명"] = df.apply(make_region_display, axis=1)
    df["그래프 지역명"] = df["표시 지역명"].apply(short_display_region_name)

    return df


def sorted_unique(series):
    values = series.dropna().astype(str).unique().tolist()
    values = [v for v in values if v.strip() != ""]
    return sorted(values)


def filter_options(df, col):
    values = sorted_unique(df[col])
    if "전체" in values:
        values.remove("전체")
        values = ["전체"] + values
    return values


def format_number(x, digits=2):
    if pd.isna(x):
        return "-"
    try:
        x = float(x)
    except Exception:
        return "-"
    if abs(x - round(x)) < 0.005:
        return f"{x:,.0f}"
    return f"{x:,.{digits}f}"


def get_region_type(label):
    label = clean_text(label)

    if label in COLOR_MAP:
        return label

    return label if label else "분류 없음"


# ============================================================
# 데이터 읽기
# ============================================================
file_mtime = METRICS_FILE.stat().st_mtime if METRICS_FILE.exists() else 0
metrics_df = load_metrics(file_mtime)


# ============================================================
# 사이드바
# ============================================================
st.sidebar.title("조건 선택")

data_roles = sorted_unique(metrics_df["data_role"])
selected_data_role = st.sidebar.selectbox("분석 데이터", data_roles)

df1 = metrics_df[metrics_df["data_role"].astype(str) == selected_data_role].copy()

listing_types = filter_options(df1, "listing_type_filter")
selected_listing_type = st.sidebar.selectbox("매물유형", listing_types)

df2 = df1[df1["listing_type_filter"].astype(str) == selected_listing_type].copy()

trade_types = filter_options(df2, "trade_type_filter")
selected_trade_type = st.sidebar.selectbox("거래유형", trade_types)

df3 = df2[df2["trade_type_filter"].astype(str) == selected_trade_type].copy()

area_groups = filter_options(df3, "area_group_filter")
selected_area_group = st.sidebar.selectbox("면적대", area_groups)

df4 = df3[df3["area_group_filter"].astype(str) == selected_area_group].copy()

price_groups = filter_options(df4, "price_group_filter")
selected_price_group = st.sidebar.selectbox("가격대", price_groups)

filtered_df = df4[df4["price_group_filter"].astype(str) == selected_price_group].copy()

show_only_available = st.sidebar.checkbox("분석 가능 지역만 보기", value=True)

sort_options = {
    "기존 온라인 매물 100건당 주당 신규 등장 매물 수": "new_per_100_existing_weekly",
    "주당 신규 매물 수": "weekly_new_count",
    "7일 이내 소멸 비율(%)": "disappeared_within_7d_pct",
    "조건 충족 매물 수": "condition_listing_count",
}

selected_sort_label = st.sidebar.selectbox(
    "정렬 기준",
    list(sort_options.keys()),
)

sort_col = sort_options[selected_sort_label]

st.sidebar.markdown("---")
st.sidebar.subheader("표본 부족 기준")
st.sidebar.caption(get_sample_threshold_short(selected_data_role))
st.sidebar.caption(get_sample_threshold_text(selected_data_role))

st.sidebar.markdown("---")
st.sidebar.subheader("색상 해석")
for label in LABEL_ORDER:
    color = COLOR_MAP[label]
    st.sidebar.markdown(
        f"""
        <div style="display:flex; align-items:center; margin-bottom:6px;">
            <div style="width:14px; height:14px; background:{color}; margin-right:8px; border-radius:3px;"></div>
            <span style="font-size:13px;">{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 본문
# ============================================================
st.title("조건별 신규 매물 등장 가능성 지도")
st.caption(
    "내가 원하는 조건의 매물이 어느 지역에서 얼마나 자주 등장하고, 얼마나 빠르게 사라지는지 확인하기 위한 피드백용 프로토타입입니다."
)

st.markdown("---")

st.subheader("현재 선택 조건")

condition_text = f"""
- 분석 데이터: **{selected_data_role}**
- 매물유형: **{selected_listing_type}**
- 거래유형: **{selected_trade_type}**
- 면적대: **{selected_area_group}**
- 가격대: **{selected_price_group}**
"""

st.markdown(condition_text)

st.info(get_sample_threshold_text(selected_data_role))


# ============================================================
# 연구 설명
# ============================================================
with st.expander("연구 지표 설명 보기", expanded=False):
    st.markdown(
        """
        ### 연구질문
        
        **수도권에서 내가 원하는 매물은 얼마나 자주 등장하는가?**
        
        기존 부동산 앱은 현재 등록된 매물은 보여주지만,  
        원하는 조건의 신규 매물이 얼마나 자주 등장하는지,  
        그리고 그 매물이 얼마나 빠르게 사라지는지는 보여주지 않습니다.
        
        그래서 본 프로토타입은 조건별 신규 매물 등장 가능성과 경쟁 강도를 지도화하는 것을 목표로 합니다.
        
        ---
        
        ### 기회 지표
        
        **기존 온라인 매물 100건당 주당 신규 등장 매물 수**
        
        단순 신규 매물 수만 보면 원래 매물이 많은 지역이 항상 높게 나옵니다.  
        따라서 지역별 기존 매물 규모 차이를 보정하기 위해  
        기존 온라인 매물 100건당 주당 신규 등장 매물 수로 표준화했습니다.
        
        ---
        
        ### 경쟁 강도 지표
        
        **7일 이내 소멸 비율**
        
        매물이 등장한 뒤 7일 이내 사라지는 비율은  
        해당 조건의 매물이 시장에서 얼마나 빠르게 선택되는지를 보여주는 지표로 봤습니다.
        
        3일은 너무 짧아 데이터 수집 주기나 우연에 민감할 수 있고,  
        14일이나 30일은 경쟁 강도를 보기에는 다소 느슨하다고 판단했습니다.  
        그래서 사용자가 실제로 매물을 확인하고 의사결정하는 최소 단위에 가까운  
        1주일, 즉 7일을 기준으로 설정했습니다.
        """
    )


# ============================================================
# 표본 필터
# ============================================================
if show_only_available:
    display_base_df = filtered_df[filtered_df["sample_status"].astype(str) == "분석 가능"].copy()
else:
    display_base_df = filtered_df.copy()

display_base_df["지역 유형"] = display_base_df["map_label"].apply(get_region_type)

available_count = int((filtered_df["sample_status"].astype(str) == "분석 가능").sum())
sample_low_count = int((filtered_df["sample_status"].astype(str) != "분석 가능").sum())
avg_disappear = filtered_df.loc[
    filtered_df["sample_status"].astype(str) == "분석 가능",
    "disappeared_within_7d_pct",
].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("전체 읍면동 수", f"{len(filtered_df):,}개")
col2.metric("분석 가능 지역", f"{available_count:,}개")
col3.metric("표본 부족 지역", f"{sample_low_count:,}개")
col4.metric("평균 7일 이내 소멸 비율", f"{avg_disappear:.1f}%" if pd.notna(avg_disappear) else "-")


# ============================================================
# 색상 분류 요약
# ============================================================
st.markdown("---")
st.subheader("지역 유형별 요약")

type_counts = (
    display_base_df["지역 유형"]
    .value_counts()
    .reindex(LABEL_ORDER)
    .dropna()
    .reset_index()
)

type_counts.columns = ["지역 유형", "읍면동 수"]

if len(type_counts) > 0:
    type_cols = st.columns(len(type_counts))

    for idx, row in type_counts.iterrows():
        label = row["지역 유형"]
        count = int(row["읍면동 수"])
        color = COLOR_MAP.get(label, "#999999")

        with type_cols[idx]:
            st.markdown(
                f"""
                <div style="border:1px solid #e5e7eb; border-radius:12px; padding:14px;">
                    <div style="width:18px; height:18px; background:{color}; border-radius:4px; margin-bottom:8px;"></div>
                    <div style="font-size:13px; color:#555;">{label}</div>
                    <div style="font-size:26px; font-weight:700;">{count:,}개</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.warning("현재 조건에서 표시할 지역 유형이 없습니다.")


# ============================================================
# Top 10
# ============================================================
st.markdown("---")
st.subheader("Top 10 결과")

if len(display_base_df) == 0:
    st.warning("현재 조건에서 표시할 지역이 없습니다.")
else:
    top10_df = display_base_df.sort_values(sort_col, ascending=False).head(10).copy()

    chart_df = top10_df[["그래프 지역명", sort_col]].copy()
    chart_df = chart_df.rename(columns={sort_col: selected_sort_label})
    chart_df = chart_df.set_index("그래프 지역명")

    st.bar_chart(chart_df, width="stretch")

    top10_table = top10_df[
        [
            "표시 지역명",
            "condition_listing_count",
            "avg_online_inventory",
            "weekly_new_count",
            "new_per_100_existing_weekly",
            "disappeared_within_7d_pct",
            "지역 유형",
        ]
    ].copy()

    top10_table = top10_table.rename(
        columns={
            "표시 지역명": "읍면동",
            "condition_listing_count": "조건 충족 매물 수",
            "avg_online_inventory": "평균 기존 온라인 매물 수",
            "weekly_new_count": "주당 신규 매물 수",
            "new_per_100_existing_weekly": "기존 온라인 매물 100건당 주당 신규 등장 매물 수",
            "disappeared_within_7d_pct": "7일 이내 소멸 비율(%)",
        }
    )

    st.dataframe(top10_table, width="stretch")


# ============================================================
# 읍면동별 결과
# ============================================================
st.markdown("---")
st.subheader("읍면동별 전체 결과")

if len(display_base_df) == 0:
    st.warning("현재 조건에서 표시할 데이터가 없습니다.")
else:
    table_df = display_base_df.sort_values(sort_col, ascending=False).copy()

    result_table = table_df[
        [
            "표시 지역명",
            "condition_listing_count",
            "avg_online_inventory",
            "weekly_new_count",
            "new_per_100_existing_weekly",
            "observable_7d_count",
            "disappeared_within_7d_count",
            "disappeared_within_7d_pct",
            "sample_status",
            "sample_reason",
            "지역 유형",
        ]
    ].copy()

    result_table = result_table.rename(
        columns={
            "표시 지역명": "읍면동",
            "condition_listing_count": "조건 충족 매물 수",
            "avg_online_inventory": "평균 기존 온라인 매물 수",
            "weekly_new_count": "주당 신규 매물 수",
            "new_per_100_existing_weekly": "기존 온라인 매물 100건당 주당 신규 등장 매물 수",
            "observable_7d_count": "7일 관측 가능 매물 수",
            "disappeared_within_7d_count": "7일 이내 소멸 매물 수",
            "disappeared_within_7d_pct": "7일 이내 소멸 비율(%)",
            "sample_status": "표본 상태",
            "sample_reason": "표본 부족 사유",
        }
    )

    st.caption("웹 안정성을 위해 화면에는 상위 100개 지역만 표시합니다. 전체 결과는 CSV로 다운로드할 수 있습니다.")
    st.dataframe(result_table.head(100), width="stretch")

    csv = result_table.to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        label="현재 조건 전체 결과 CSV 다운로드",
        data=csv,
        file_name="filtered_region_result.csv",
        mime="text/csv",
    )


# ============================================================
# 가격대 기준
# ============================================================
st.markdown("---")
st.subheader("현재 데이터의 가격대 선택지")

price_option_table = (
    metrics_df[
        [
            "data_role",
            "trade_type_filter",
            "area_group_filter",
            "price_group_filter",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "data_role",
            "trade_type_filter",
            "area_group_filter",
            "price_group_filter",
        ]
    )
)

price_option_table = price_option_table.rename(
    columns={
        "data_role": "분석 데이터",
        "trade_type_filter": "거래유형",
        "area_group_filter": "면적대",
        "price_group_filter": "가격대",
    }
)

with st.expander("가격대 선택지 보기", expanded=False):
    st.dataframe(price_option_table, width="stretch")


# ============================================================
# 피드백 질문
# ============================================================
st.markdown("---")
st.subheader("교수님께 받고 싶은 피드백")

st.markdown(
    """
    1. 기존 온라인 매물 100건당 주당 신규 등장 매물 수를 기회 지표로 보는 것이 적절한가?
    2. 7일 이내 소멸 비율을 경쟁 강도 지표로 보는 것이 타당한가?
    3. 지도 색상 분류와 지역 유형 해석이 직관적인가?
    4. 네이버 아파트 30/30/30 기준과 직방 비아파트 10/5/10 완화 기준이 적절한가?
    5. 저가·중가·고가 가격대 구분이 사용자 관점에서 이해하기 쉬운가?
    6. 향후 직접 입력형 조건 검색 기능을 추가하는 방향이 적절한가?
    """
)

st.markdown("---")
st.caption(
    "본 페이지는 카카오톡 공유 및 교수님 피드백을 위한 안정화 버전입니다. "
    "평수·가격 직접 입력 후 실시간 재계산하는 기능은 내부 분석용 풀버전 기능으로 분리했습니다."
)