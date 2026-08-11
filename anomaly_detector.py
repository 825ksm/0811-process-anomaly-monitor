from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


STATUS_LABELS = {0: "정상", 1: "주의", 2: "이상"}


def suggest_limits(series: pd.Series) -> dict[str, float]:
    """Suggest robust initial limits from a numeric series using the IQR."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError("기준을 계산할 숫자 데이터가 없습니다.")

    q1, q3 = values.quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    if iqr == 0:
        spread = float(values.std(ddof=0))
        if spread == 0 or np.isnan(spread):
            spread = max(abs(float(values.iloc[0])) * 0.05, 1.0)
        iqr = spread

    return {
        "critical_low": float(q1 - 3.0 * iqr),
        "warning_low": float(q1 - 1.5 * iqr),
        "warning_high": float(q3 + 1.5 * iqr),
        "critical_high": float(q3 + 3.0 * iqr),
    }


def validate_config(config: dict[str, Any]) -> None:
    limits = [
        config["critical_low"],
        config["warning_low"],
        config["warning_high"],
        config["critical_high"],
    ]
    if limits != sorted(limits):
        raise ValueError(
            "기준값은 이상 하한 ≤ 주의 하한 ≤ 주의 상한 ≤ 이상 상한 순서여야 합니다."
        )


def detect_anomalies(
    data: pd.DataFrame,
    configs: dict[str, dict[str, Any]],
    rolling_window: int = 5,
    z_threshold: float = 3.0,
) -> pd.DataFrame:
    """Classify each row as normal, warning, or anomaly.

    Detection combines user-defined limits, optional rate-of-change limits,
    and a rolling z-score calculated only from earlier observations.
    """
    if not configs:
        raise ValueError("분석할 공정 변수를 한 개 이상 선택해야 합니다.")
    if rolling_window < 3:
        raise ValueError("이동 창 크기는 3 이상이어야 합니다.")

    result = data.copy()
    severity = pd.Series(0, index=result.index, dtype="int64")
    reasons: list[list[str]] = [[] for _ in range(len(result))]

    for column, config in configs.items():
        if column not in result.columns:
            raise ValueError(f"CSV에 '{column}' 열이 없습니다.")
        validate_config(config)

        values = pd.to_numeric(result[column], errors="coerce")
        missing = values.isna()
        critical = (values < config["critical_low"]) | (
            values > config["critical_high"]
        )
        warning = (
            ((values < config["warning_low"]) | (values > config["warning_high"]))
            & ~critical
        )

        previous_mean = values.shift(1).rolling(
            rolling_window, min_periods=max(3, rolling_window // 2)
        ).mean()
        previous_std = values.shift(1).rolling(
            rolling_window, min_periods=max(3, rolling_window // 2)
        ).std(ddof=0)
        rolling_z = ((values - previous_mean) / previous_std.replace(0, np.nan)).abs()
        pattern_warning = (rolling_z >= z_threshold) & ~critical

        rate_limit = float(config.get("rate_limit", 0) or 0)
        rate_warning = pd.Series(False, index=result.index)
        if rate_limit > 0:
            rate_warning = values.diff().abs() > rate_limit
            rate_warning &= ~critical

        for position, idx in enumerate(result.index):
            if missing.loc[idx]:
                severity.loc[idx] = max(severity.loc[idx], 1)
                reasons[position].append(f"{column}: 결측값")
            if critical.loc[idx]:
                severity.loc[idx] = 2
                reasons[position].append(f"{column}: 이상 기준 초과")
            elif warning.loc[idx]:
                severity.loc[idx] = max(severity.loc[idx], 1)
                reasons[position].append(f"{column}: 주의 기준 초과")
            if pattern_warning.loc[idx]:
                severity.loc[idx] = max(severity.loc[idx], 1)
                reasons[position].append(f"{column}: 최근 추세 이탈")
            if rate_warning.loc[idx]:
                severity.loc[idx] = max(severity.loc[idx], 1)
                reasons[position].append(f"{column}: 급격한 변화")

        result[f"{column}_이동Z점수"] = rolling_z.round(3)

    result["판정"] = severity.map(STATUS_LABELS)
    result["판정_원인"] = ["; ".join(items) if items else "-" for items in reasons]
    return result


def summarize_results(result: pd.DataFrame) -> pd.DataFrame:
    counts = result["판정"].value_counts()
    total = len(result)
    return pd.DataFrame(
        {
            "판정": ["정상", "주의", "이상"],
            "건수": [int(counts.get(label, 0)) for label in ["정상", "주의", "이상"]],
            "비율(%)": [
                round(counts.get(label, 0) / total * 100, 1) if total else 0
                for label in ["정상", "주의", "이상"]
            ],
        }
    )
