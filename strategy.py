# -*- coding: utf-8 -*-
"""전략 정의 — Donchian 5/20 이동평균 교차, 추세추종.

규칙: SMA(5) > SMA(20) → 롱 1계약, SMA(5) < SMA(20) → 숏 1계약 (항상 ±1).

근거 (자세한 설명은 README.md / PRESENTATION.md):
  - 방향: 추세추종. Moskowitz-Ooi-Pedersen(2012)의 시계열 모멘텀이 선물
    전 자산군에서 1~12개월 룩백으로 재현된 것이 선택 근거.
  - 길이: 20일(≈1개월)은 그 룩백 구간의 최단 지점이자 Donchian 5-20 시스템,
    터틀 System 1(20일)과 같은 지평. 표본이 자산당 ~165일뿐이라 장기 MA는
    번인(burn-in) 후 표본이 남지 않는 데이터 제약도 있다.
  - 빠른 선을 종가 대신 SMA(5)로 두면 잦은 교차(채터링)가 줄어 거래 횟수와
    슬리피지가 감소한다.

이 모듈은 '신호'만 정의한다. 집행 시점·비용 반영은 backtest.py 소관.
"""
import numpy as np
import pandas as pd

FAST, SLOW = 5, 20  # 사전 고정 파라미터. 다른 조합은 민감도 분석으로만 보고.


def position(cont_close: pd.Series, fast: int = FAST, slow: int = SLOW) -> pd.Series:
    """일별 목표 포지션(+1 롱 / -1 숏). t일 값은 t일 종가까지의 정보만 사용."""
    return np.sign(cont_close.rolling(fast).mean() - cont_close.rolling(slow).mean())
