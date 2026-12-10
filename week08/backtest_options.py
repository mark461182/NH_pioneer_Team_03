"""backtest_options.py (2026-12-10) — 스위치가 꺼진 동안 현금 대신 옵션을 쓰면 어떤지 비교
backtest_collar_vs_switch_v1.py(2026-12-07)의 엔진을 그대로 쓰고, 만기(1·3·6개월)와 '풋만 매수'를 더했다.
가정(실측 아님): 옵션 값은 블랙-숄즈, 변동성은 풋 = VIX×1.05, 콜 = VIX×0.75 (만기와 무관하게 같은 배수),
  거래비용 = 프리미엄의 2%, 현금 금리 = 연 3% 고정, 기초자산 = S&P500 지수(배당 제외), 비중 60%.
  → 이 파일의 '현금 대기' 수익(연 7.5%)은 배당·실제 금리를 쓴 backtest_v7.py의 v6(연 6.0%)와 계산 틀이 다르다.
방식: 스위치 켜짐 = 선물 60%. 꺼짐 = (a) 현금, (b) 칼라: 선물 60% + 풋 매수(95%) + 콜 매도(110%),
      (c) 보호풋: 선물 60% + 풋 매수(95%), (d) 풋만: 선물 없이 풋(95% 또는 100%)만 60% 명목으로 매수.
출력: results/options_summary.csv, results/options_episodes.csv
실행: python backtest_options.py
"""
import numpy as np, pandas as pd
from math import sqrt
from scipy.stats import norm

m = pd.read_csv("data/mkt.csv", index_col=0, parse_dates=True)
S = m["^GSPC"].dropna(); V = m["^VIX"].reindex(S.index).ffill() / 100
RF = 0.03


def bs(S_, K, T, v, cp):
    T = max(T, 1e-6); d1 = (np.log(S_ / K) + (RF + v * v / 2) * T) / (v * sqrt(T)); d2 = d1 - v * sqrt(T)
    return S_ * norm.cdf(d1) - K * np.exp(-RF * T) * norm.cdf(d2) if cp == "c" else K * np.exp(-RF * T) * norm.cdf(-d2) - S_ * norm.cdf(-d1)


def overlay(legs, active, T0, cost=0.02, kp=1.05, kc=0.75):
    """legs = [(종류, 행사가/현재가, 부호)]. 만기 T0마다 새로 사고, 스위치가 켜지면 청산. 기초자산 1단위당 일별 옵션 손익."""
    idx = S.index; pnl = np.zeros(len(idx)); pos = []; mult = {"p": kp, "c": kc}
    for i in range(1, len(idx)):
        s, v = S.iloc[i], V.iloc[i]; tot = 0
        for p in pos:
            p["T"] -= 1 / 252; val = bs(s, p["K"], p["T"], v * mult[p["cp"]], p["cp"])
            tot += p["sg"] * (val - p["val"]) / p["S0"]; p["val"] = val
        pnl[i] = tot
        want = bool(active.iloc[i - 1])
        if pos and (pos[0]["T"] <= 1e-6 or not want):
            pnl[i] -= sum(cost * p["val"] / p["S0"] for p in pos if p["val"] > 0) * 0.5; pos = []
        if want and not pos:
            for cp, mny, sg in legs:
                K = s * mny; val = bs(s, K, T0, v * mult[cp], cp)
                pos.append(dict(cp=cp, K=K, T=T0, val=val, S0=s, sg=sg)); pnl[i] -= cost * val / s * 0.5
    return pd.Series(pnl, idx)


def switch(band=0.01, confirm=5):
    sma = S.rolling(200).mean(); on, cnt, out = True, 0, []
    for p, s_ in zip(S, sma):
        if not np.isnan(s_):
            if on and p < s_ * (1 - band): on, cnt = False, 0
            elif not on:
                cnt = cnt + 1 if p > s_ * (1 + band) else 0; on = cnt >= confirm
        out.append(on)
    return pd.Series(out, S.index)


def st(r):
    r = r.loc["2005-10":]; nav = (1 + r).cumprod(); vol = r.std() * sqrt(252)
    return {"연수익%": round((nav.iloc[-1] ** (252 / len(r)) - 1) * 100, 1), "변동성%": round(vol * 100, 1),
            "샤프": round((r.mean() * 252 - RF) / vol, 2), "최대낙폭%": round((nav / nav.cummax() - 1).min() * 100, 0)}


R = S.pct_change().fillna(0); rf = RF / 252
pos = switch().shift(1).fillna(True).astype(bool); off = ~pos
EPS = [("2008 금융위기", "2007-11-01", "2009-07-01"), ("2011 유럽위기", "2011-08-01", "2012-02-01"),
       ("2022 금리인상", "2022-04-01", "2023-02-01"), ("2020 코로나", "2020-02-20", "2020-06-30")]
runs = {"현금 대기": (0.6 * R * pos + rf, None)}
for name, days in (("1개월", 21), ("3개월", 63), ("6개월", 126)):
    T = days / 252
    c = overlay([("p", 0.95, 1), ("c", 1.10, -1)], off, T); p = overlay([("p", 0.95, 1)], off, T)
    runs[f"칼라 {name}"] = (0.6 * R * pos + off * 0.6 * (R + c) + rf, 0.6 * (R + c) + rf)
    runs[f"보호풋 {name}"] = (0.6 * R * pos + off * 0.6 * (R + p) + rf, 0.6 * (R + p) + rf)
    runs[f"풋만(5% 아래) {name}"] = (0.6 * R * pos + off * 0.6 * p + rf, 0.6 * p + rf)
    if days <= 63:
        a = overlay([("p", 1.0, 1)], off, T)
        runs[f"풋만(등가격) {name}"] = (0.6 * R * pos + off * 0.6 * a + rf, 0.6 * a + rf)
summ = pd.DataFrame({k: st(v[0]) for k, v in runs.items()}).T; summ.index.name = "꺼진 동안"
rows = []
for n, a, b in EPS:
    msk = off & (R.index >= a) & (R.index <= b)
    row = {"구간": n, "시작": str(R.index[msk][0].date()), "끝": str(R.index[msk][-1].date()),
           "S&P500%": round(((1 + R[msk]).prod() - 1) * 100, 1), "현금 대기%": round(((1 + rf) ** msk.sum() - 1) * 100, 1)}
    for k, (_, offret) in runs.items():
        if offret is not None: row[k + "%"] = round(((1 + offret[msk]).prod() - 1) * 100, 1)
    rows.append(row)
ep = pd.DataFrame(rows)
summ.to_csv("results/options_summary.csv", encoding="utf-8-sig"); ep.to_csv("results/options_episodes.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); print(summ.to_string()); print(ep.T.to_string())
