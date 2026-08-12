# -*- coding: utf-8 -*-
"""백테스트 엔진 — 연속 시계열 구성, 슬리피지 추정, 집행/비용 모델, 통계 검정.

전략(신호)은 strategy.py 에 분리되어 있다. 이 파일이 하는 일:
  1) continuous()   : 분기 월물을 최근월물 구간만 이어붙여 연속 시계열 구성
  2) half_spreads() : 체결 1회당 슬리피지(하프스프레드)를 호가 틱데이터로 실측
  3) run()          : t일 종가 신호 → t+1일 시가 집행으로 손익 계산 (look-ahead 배제)
  4) 통계           : Newey-West t-검정, Sharpe, 최대낙폭 / 자산별·풀링·민감도 보고

usage: python backtest.py   (사전에 python fetch_daily.py 로 일봉 수집)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_daily import CONTRACTS, OUT, PRODUCTS, ROOT
from strategy import FAST, SLOW, position

NW_LAG = 5                  # Newey-West 시차
TICKS = ROOT / "data" / "proc"
BOOK_CODES = {"A01609": "K200", "A06609": "KQ150"}  # 틱 호가 보유 종목
KOR = {"K200": "코스피200", "KQ150": "코스닥150", "KTB3": "3년국채",
       "KTB10": "10년국채", "USD": "달러"}


# ---------------------------------------------------------------- 데이터
def load(code: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{code}.csv", index_col="date", parse_dates=["date"])


def continuous(name: str) -> pd.DataFrame:
    """최근월물만 이어붙인 연속 시계열.

    거래량이 최근월물에 집중되므로(직전 분기 대비 약 100배) 각 월물은
    '직전 월물 만기 다음 날 ~ 자기 만기'인 최근월물 구간만 사용한다.
    수익률은 항상 동일 월물의 전일 가격 대비로 계산해 롤 갭(월물 간
    가격 차이)이 수익률에 섞이지 않게 하고, MA 계산용 연속 가격은
    이 수익률을 누적해 만든다.
    """
    prefix = PRODUCTS[name][1]
    dfs = [load(prefix + c) for c in CONTRACTS]
    ends = [d.index[-1] for d in dfs]                     # 각 월물의 만기(=시세 마지막 날)
    starts = [ends[0] - (ends[1] - ends[0])] + ends[:-1]  # 첫 월물은 한 분기 전부터

    segs = []
    for i, (d, s, e) in enumerate(zip(dfs, starts, ends)):
        w = d.loc[(d.index > s) & (d.index <= e), ["close", "open", "volume"]].copy()
        w["ret"] = d["close"].pct_change().loc[w.index]   # 동일 월물 종가 수익률
        w["o2o"] = d["open"].pct_change().loc[w.index]    # 동일 월물 시가 수익률
        w["roll"] = False
        if i > 0:
            w.iloc[0, w.columns.get_loc("roll")] = True   # 이 날 아침 월물 교체
        segs.append(w)

    px = pd.concat(segs).sort_index()
    cum = (1 + px["ret"]).cumprod()
    px["cont"] = cum / cum.iloc[-1] * px["close"].iloc[-1]  # 배수 조정 연속 종가
    return px


# ---------------------------------------------------------------- 슬리피지
def half_spreads() -> pd.Series:
    """체결 1회당 슬리피지(하프스프레드, 가격 대비 비율)를 상품별로 추정."""
    # 1) 지수선물: 자체 수집한 호가 틱데이터에서 정규장 스프레드 실측
    frames = [pd.read_parquet(p) for p in TICKS.glob("*/kis_fut_book.parquet")]
    book = pd.concat(frames)
    book = book[(book.hms >= "090000") & (book.hms <= "152000")
                & (book.bid1 > 0) & (book.ask1 > book.bid1)]
    rel = ((book.ask1 - book.bid1) / (book.ask1 + book.bid1)).groupby(
        book.code.map(BOOK_CODES)).median()

    # 2) 호가 데이터가 없는 상품: 1틱 스프레드 가정 → 하프스프레드 = tick/2/가격
    out = {}
    for name, (_, prefix, tick) in PRODUCTS.items():
        if name in rel.index:
            out[name] = rel[name]
        else:
            out[name] = tick / 2 / load(prefix + CONTRACTS[-1])["close"].median()
    return pd.Series(out, name="half_spread")


# ---------------------------------------------------------------- 집행·손익
def run(px: pd.DataFrame, hs: float, fast: int = FAST, slow: int = SLOW) -> pd.DataFrame:
    """일별 gross/net 수익률. 수익 귀속은 시가-시가(o2o) 구간 기준.

    o2o_t 는 't-1일 시가 → t일 시가' 구간의 수익률이므로, 그 구간을 보유한
    포지션은 t-2일 종가 신호(t-1일 시가에 집행된 것)다 → sig.shift(2).
    비용 = 포지션 변경분 × 하프스프레드 + 롤오버 시 왕복 스프레드.
    """
    sig = position(px["cont"], fast, slow)
    pos = sig.shift(2)
    gross = pos * px["o2o"]
    cost = pos.diff().abs() * hs + px["roll"] * pos.abs() * 2 * hs
    r = pd.DataFrame({"gross": gross, "net": gross - cost, "pos": pos,
                      "trades": pos.diff().abs() / 2})
    return r.dropna(subset=["net"])


# ---------------------------------------------------------------- 통계
def nw_tstat(x: pd.Series, lag: int = NW_LAG) -> float:
    """'평균 수익률 = 0' 귀무가설에 대한 Newey-West t-통계량 (자기상관 보정)."""
    e = x.values - x.mean()
    n = len(e)
    s = e @ e / n                                   # 분산 (시차 0)
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n  # 시차 l 자기공분산
    return x.mean() / np.sqrt(s / n)


def summarize(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    return {"일수": len(r),
            "연수익률(%)": r.mean() * 252 * 100,
            "연변동성(%)": r.std() * np.sqrt(252) * 100,
            "Sharpe": r.mean() / r.std() * np.sqrt(252),
            "최대낙폭(%)": (eq / eq.cummax() - 1).min() * 100,
            "NW_t": nw_tstat(r)}


# ---------------------------------------------------------------- 보고
def plot(results: dict, ew: pd.Series, gross_ew: pd.Series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"   # 한글 폰트 (Windows)
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 5))
    for n, r in results.items():
        ax.plot(((1 + r["net"]).cumprod() - 1) * 100, lw=1, alpha=0.6, label=KOR[n])
    ax.plot(((1 + ew).cumprod() - 1) * 100, "k", lw=2, label="동일가중 (비용 차감 후)")
    ax.plot(((1 + gross_ew).cumprod() - 1) * 100, "k--", lw=1.2, label="동일가중 (비용 차감 전)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title(f"SMA({FAST}/{SLOW}) 추세추종 — KRX 선물 5종, 슬리피지 반영")
    ax.set_ylabel("누적 수익률 (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "result.png", dpi=120)
    print("\nsaved: result.png")


def main():
    hs = half_spreads()
    data = {name: continuous(name) for name in PRODUCTS}
    results = {n: run(px, hs[n]) for n, px in data.items()}

    print("=== 슬리피지 (체결 1회, bp) ===")
    print((hs * 1e4).round(2).rename(index=KOR).to_string(), "\n")

    # 자산별 성과
    rows = {}
    for n, r in results.items():
        s = summarize(r["net"])
        s["Sharpe(비용전)"] = summarize(r["gross"])["Sharpe"]
        s["왕복거래"] = r["trades"].sum()
        rows[KOR[n]] = s
    print(f"=== 자산별 성과, SMA({FAST}/{SLOW}) 추세추종, 슬리피지 반영 ===")
    print(pd.DataFrame(rows).T.round(2).to_string(), "\n")

    # 통합 검정 1: 동일가중 포트폴리오 / 2: 변동성 표준화 스택(자산 간 변동성 격차 보정)
    net = pd.DataFrame({n: r["net"] for n, r in results.items()})
    ew = net.mean(axis=1).dropna()
    z = pd.DataFrame({n: results[n]["net"] / data[n]["ret"].rolling(20).std().shift(1)
                      for n in results}).mean(axis=1).dropna()
    pooled = pd.DataFrame({"동일가중 포트폴리오": summarize(ew),
                           "변동성 표준화": summarize(z)}).T
    pooled.loc["변동성 표준화", ["연수익률(%)", "연변동성(%)", "최대낙폭(%)"]] = np.nan  # 무차원
    print("=== 통합 검정 (5개 자산 풀링) ===")
    print(pooled.round(2).to_string(), "\n")

    # 민감도: MA 조합, 슬리피지 2배 스트레스
    print("=== 민감도 (풀링 Sharpe / NW t) ===")
    for fast, slow, mult in [(1, 20, 1), (5, 20, 1), (1, 60, 1), (5, 60, 1),
                             (10, 40, 1), (FAST, SLOW, 2)]:
        rs = pd.DataFrame({n: run(px, hs[n] * mult, fast, slow)["net"]
                           for n, px in data.items()}).mean(axis=1).dropna()
        s = summarize(rs)
        tag = "  <- 기본" if (fast, slow, mult) == (FAST, SLOW, 1) else \
              "  <- 슬리피지 2배" if mult == 2 else ""
        print(f"SMA({fast:>2}/{slow}) x{mult}: Sharpe {s['Sharpe']:+.2f}  "
              f"t {s['NW_t']:+.2f}{tag}")

    gross_ew = pd.DataFrame({n: r["gross"] for n, r in results.items()}).mean(axis=1).dropna()
    plot(results, ew, gross_ew)


if __name__ == "__main__":
    main()
