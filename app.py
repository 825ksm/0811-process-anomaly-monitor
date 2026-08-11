from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from anomaly_detector import detect_anomalies, suggest_limits, summarize_results


APP_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = APP_DIR / "data" / "sample_process_data.csv"

st.set_page_config(page_title="범용 공정 이상 감지", page_icon="🏭", layout="wide")


@st.cache_data
def read_csv(file_bytes: bytes | None = None) -> pd.DataFrame:
    if file_bytes is None:
        return pd.read_csv(SAMPLE_PATH)
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(BytesIO(file_bytes), encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 인코딩을 읽을 수 없습니다. UTF-8 또는 CP949로 저장해 주세요.")


def plot_variable(
    result: pd.DataFrame,
    x_values: pd.Series,
    column: str,
    config: dict[str, float],
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=x_values, y=result[column], mode="lines+markers", name=column)
    )

    colors = {"주의": "#F59E0B", "이상": "#DC2626"}
    for status, color in colors.items():
        mask = result["판정"] == status
        fig.add_trace(
            go.Scatter(
                x=x_values[mask],
                y=result.loc[mask, column],
                mode="markers",
                marker={"color": color, "size": 10, "symbol": "diamond"},
                name=status,
                text=result.loc[mask, "판정_원인"],
                hovertemplate="%{x}<br>%{y}<br>%{text}<extra></extra>",
            )
        )

    fig.add_hrect(
        y0=config["warning_low"],
        y1=config["warning_high"],
        fillcolor="#10B981",
        opacity=0.08,
        line_width=0,
        annotation_text="정상 설정 범위",
    )
    fig.add_hline(y=config["critical_low"], line_dash="dot", line_color="#DC2626")
    fig.add_hline(y=config["critical_high"], line_dash="dot", line_color="#DC2626")
    fig.update_layout(height=390, margin={"l": 20, "r": 20, "t": 35, "b": 20})
    return fig


st.title("범용 공정 이상 감지 프로그램")
st.caption("CSV 공정 데이터를 기준 범위·급변·최근 추세로 분석합니다.")

with st.expander("필요한 CSV 형식", expanded=False):
    st.markdown(
        """
        - 첫 행에는 열 이름이 있어야 합니다.
        - 시간 열은 선택 사항입니다.
        - 온도, 압력, 유량 등 분석 대상은 숫자형이어야 합니다.
        - 아래 예제 데이터를 내려받아 형식을 확인할 수 있습니다.
        """
    )
    st.download_button(
        "예제 CSV 다운로드",
        SAMPLE_PATH.read_bytes(),
        file_name="sample_process_data.csv",
        mime="text/csv",
    )

uploaded = st.file_uploader("공정 데이터 CSV 업로드", type=["csv"])
try:
    df = read_csv(uploaded.getvalue() if uploaded else None)
except Exception as exc:
    st.error(f"파일을 읽지 못했습니다: {exc}")
    st.stop()

if uploaded is None:
    st.info("현재 예제 공정 데이터로 실행 중입니다. CSV를 올리면 데이터가 교체됩니다.")

st.subheader("1. 데이터 확인")
left, middle, right = st.columns(3)
left.metric("데이터 행", f"{len(df):,}")
middle.metric("전체 열", len(df.columns))
right.metric("결측값", int(df.isna().sum().sum()))
st.dataframe(df.head(20), use_container_width=True)

numeric_columns = list(df.select_dtypes(include="number").columns)
if not numeric_columns:
    st.error("분석 가능한 숫자형 열이 없습니다.")
    st.stop()

st.subheader("2. 분석 설정")
time_choice = st.selectbox("시간 또는 순서 열", ["행 번호"] + list(df.columns))
default_variables = numeric_columns[: min(4, len(numeric_columns))]
selected_columns = st.multiselect(
    "분석할 공정 변수", numeric_columns, default=default_variables
)

rolling_col, z_col = st.columns(2)
rolling_window = rolling_col.number_input("이동 창 크기", 3, 100, 5)
z_threshold = z_col.number_input("최근 추세 이탈 Z 기준", 1.0, 10.0, 3.0, 0.1)

configs: dict[str, dict[str, float]] = {}
for column in selected_columns:
    suggested = suggest_limits(df[column])
    with st.expander(f"{column} 기준 설정", expanded=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        critical_low = c1.number_input(
            "이상 하한", value=suggested["critical_low"], key=f"cl_{column}"
        )
        warning_low = c2.number_input(
            "주의 하한", value=suggested["warning_low"], key=f"wl_{column}"
        )
        warning_high = c3.number_input(
            "주의 상한", value=suggested["warning_high"], key=f"wh_{column}"
        )
        critical_high = c4.number_input(
            "이상 상한", value=suggested["critical_high"], key=f"ch_{column}"
        )
        rate_limit = c5.number_input(
            "1회 급변 기준 (0=끔)", min_value=0.0, value=0.0, key=f"rate_{column}"
        )
        configs[column] = {
            "critical_low": float(critical_low),
            "warning_low": float(warning_low),
            "warning_high": float(warning_high),
            "critical_high": float(critical_high),
            "rate_limit": float(rate_limit),
        }

if st.button("공정 데이터 분석", type="primary", use_container_width=True):
    try:
        result = detect_anomalies(
            df,
            configs,
            rolling_window=int(rolling_window),
            z_threshold=float(z_threshold),
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.session_state["analysis_result"] = result
    st.session_state["analysis_configs"] = configs
    st.session_state["analysis_time_choice"] = time_choice

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    used_configs = st.session_state["analysis_configs"]
    used_time_choice = st.session_state["analysis_time_choice"]
    summary = summarize_results(result)

    st.subheader("3. 분석 결과")
    normal_count = int((result["판정"] == "정상").sum())
    warning_count = int((result["판정"] == "주의").sum())
    anomaly_count = int((result["판정"] == "이상").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("전체", len(result))
    c2.metric("정상", normal_count)
    c3.metric("주의", warning_count)
    c4.metric("이상", anomaly_count)

    if anomaly_count:
        st.error("이상 구간이 발견되었습니다. 아래 판정 원인과 원 데이터를 확인하세요.")
    elif warning_count:
        st.warning("주의 구간이 있습니다. 추세를 확인하세요.")
    else:
        st.success("설정한 기준에서 모든 구간이 정상입니다.")

    st.dataframe(summary, use_container_width=True, hide_index=True)
    x_values = (
        pd.Series(result.index, index=result.index, name="행 번호")
        if used_time_choice == "행 번호"
        else result[used_time_choice]
    )

    for column, config in used_configs.items():
        st.plotly_chart(
            plot_variable(result, x_values, column, config),
            use_container_width=True,
        )

    abnormal = result[result["판정"] != "정상"]
    st.markdown("#### 주의·이상 구간")
    if abnormal.empty:
        st.write("주의 또는 이상으로 판정된 구간이 없습니다.")
    else:
        st.dataframe(abnormal, use_container_width=True)

    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "판정 결과 CSV 다운로드",
        csv_bytes,
        file_name="process_anomaly_result.csv",
        mime="text/csv",
        use_container_width=True,
    )
