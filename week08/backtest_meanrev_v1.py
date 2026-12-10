"""backtest_meanrev_v1.py  (2026-12-07)
박스권 시장용 평균회귀 전략 + 200일선(추세) 전략과의 결합 검증.

비교 전략 (파라미터는 교과서 기본값 고정, 튜닝 안 함)
  추세200  : v6 규칙 (200일선 ±1%, 복귀 5일 확인, 60% 보유)
  MR볼린저 : 종가 < 20일선 - 2σ 이면 매수(100%), 종가 > 20일선 이면 청산, 최대 10일 보유
  MR_RSI2  : RSI(2) < 10 이면 매수(100%), RSI(2) > 70 이면 청산, 최대 10일 보유
  반반     : 추세200 50% + MR볼린저 50% (국면 판단 없이 나눠 담기)
  국면스위치: 효율비율(120일) > 과거 중앙값 → 추세200, 아니면 MR볼린저
  60%고정  : 늘 60% 보유 (비교 기준)
모든 전략: 신호는 전일 종가, 수익은 당일 종가→종가, 현금 이자 rf 항상, 거래비용 2bp.

실행 (PC):  python backtest_meanrev_v1.py
  - 처음 실행 시 yfinance로 받아 markets_px.csv 저장, 이후엔 그 파일 재사용
결과: meanrev_result.csv (전체/전반 2005-15/후반 2016-26)
"""
from math import sqrt
import os

import numpy as np
import pandas as pd

MARKETS = {
    "S&P500": "^GSPC", "나스닥100": "^NDX", "러셀2000": "^RUT", "코스피": "^KS11",
    "닛케이225": "^N225", "독일 DAX": "^GDAXI", "유로스톡스50": "^STOXX50E",
    "영국 FTSE100": "^FTSE", "홍콩 항셍": "^HSI",
}
RF, COST = 0.03, 0.0002


def load(path="data/markets_px.csv"):
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    raw = yf.download(list(MARKETS.values()), start="2004-01-01", auto_adjust=False, progress=False)["Close"]
    px = pd.DataFrame({n: raw[t] for n, t in MARKETS.items() if t in raw})
    px.to_csv(path, encoding="utf-8-sig")
    return px


def pos_trend(px, band=0.01, confirm=5, w=0.6):
    sma = px.rolling(200).mean()
    on, cnt, out = True, 0, []
    for p, s in zip(px.values, sma.values):
        if not np.isnan(s):
            if on and p < s * (1 - band):
                on, cnt = False, 0
            elif not on:
                cnt = cnt + 1 if p > s * (1 + band) else 0
                on = cnt >= confirm
        out.append(w if on else 0.0)
    return pd.Series(out, px.index)  # 오늘 종가로 정한 포지션 → 내일 적용


def pos_mr(entry, exit_, maxhold=10, w=1.0):
    held, n, out = False, 0, []
    for e, x in zip(entry.values, exit_.values):
        if held:
            n += 1
            if x or n >= maxhold:
                held, n = False, 0
        elif e:
            held, n = True, 0
        out.append(w if held else 0.0)
    return pd.Series(out, entry.index)


def rsi(px, n=2):
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def efficiency(px, n=120):
    return px.diff(n).abs() / px.diff().abs().rolling(n).sum()


def daily(pos, ret):
    p = pos.shift(1).fillna(0)
    return p * ret + RF / 252 - p.diff().abs().fillna(0) * COST


def stats(r):
    r = r.dropna()
    nav = (1 + r).cumprod()
    vol = r.std() * sqrt(252)
    return dict(연수익=nav.iloc[-1] ** (252 / len(r)) - 1, 샤프=(r.mean() * 252 - RF) / vol,
                MDD=(nav / nav.cummax() - 1).min())


def run_market(px):
    px = px.dropna()
    ret = px.pct_change()
    m20, s20 = px.rolling(20).mean(), px.rolling(20).std()
    P = {
        "추세200": pos_trend(px),
        "MR볼린저": pos_mr(px < m20 - 2 * s20, px > m20),
        "MR_RSI2": pos_mr(rsi(px) < 10, rsi(px) > 70),
        "60%고정": pd.Series(0.6, px.index),
    }
    er = efficiency(px)
    thr = er.expanding(250).median()
    trend_mode = (er > thr).fillna(True)
    P["국면스위치"] = P["추세200"].where(trend_mode, P["MR볼린저"])
    R = {k: daily(v, ret) for k, v in P.items()}
    R["반반"] = 0.5 * R["추세200"] + 0.5 * R["MR볼린저"]
    start = px.index[220]
    R = {k: v[start:] for k, v in R.items()}
    expo = {k: (P[k].shift(1)[start:] > 0).mean() for k in P}
    expo["반반"] = np.nan
    return R, expo


def main():
    px = load()
    rows = []
    for name in px.columns:
        R, expo = run_market(px[name])
        for strat, r in R.items():
            row = {"시장": name, "전략": strat, "보유비율": expo[strat]}
            for tag, a, b in (("전체", None, None), ("전반", "2005", "2015"), ("후반", "2016", "2026")):
                s = stats(r[a:b] if a else r)
                row.update({f"{tag}_{k}": v for k, v in s.items()})
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv("results/meanrev_result.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    piv = res.pivot(index="시장", columns="전략", values="전체_샤프").round(2)
    print("== 전체 샤프 ==\n", piv.to_string())
    print("\n== 전체 최대낙폭 ==\n", res.pivot(index="시장", columns="전략", values="전체_MDD").round(2).to_string())
    print("\n결과 저장: meanrev_result.csv, 가격 저장: markets_px.csv")


if __name__ == "__main__":
    main()
