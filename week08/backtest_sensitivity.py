"""backtest_sensitivity.py (2026-12-10) — v7 규칙의 근거 숫자를 한 번에 다시 계산
같은 데이터(data/etf_px.csv)와 같은 스위치 함수(backtest_v7.switch)로 아래 표를 만든다.
  results/sens_regime.csv     200일선 위/아래 구간 통계 (날짜 비율, 변동성, 수익, 최악의 하루)
  results/sens_confirm.csv    켜기 확인 일수별 (S&P 스위치 단독, 밴드 ±1%)
  results/sens_band.csv       밴드 폭별 (S&P 스위치 단독, 확인 5일)
  results/sens_weight.csv     v7 비중별 (40~120%)
  results/sens_short.csv      꺼진 동안 현금 대기 vs 60% 숏 (전체 + 구간별)
  results/sens_bond_episodes.csv  주식 스위치가 꺼진 구간별 현금 / 국채 무조건 / v7, 국채 스위치 켜진 날 비율
  results/sens_v7_facts.csv   v7 최대낙폭 시점, 상태 전환 횟수, 상태 비율, 가장 긴 현금 구간
실행: python backtest_sensitivity.py
"""
from math import sqrt
import numpy as np, pandas as pd
import backtest_v7 as B

e = pd.read_csv("data/etf_px.csv", index_col=0, parse_dates=True)
R = e.pct_change(); cash = R["BIL"].fillna(R["SHY"]).fillna(0)
S = B.START


def sw(col, fill):
    return B.switch(e[col].dropna()).shift(1).reindex(R.index).ffill().fillna(fill).astype(bool)


def st(r):
    r = r.loc[S:].dropna(); c = cash.loc[r.index]; nav = (1 + r).cumprod(); vol = r.std() * sqrt(252)
    return {"연수익%": round((nav.iloc[-1] ** (252 / len(r)) - 1) * 100, 1), "변동성%": round(vol * 100, 1),
            "샤프": round((r - c).mean() * 252 / vol, 2), "최대낙폭%": round((nav / nav.cummax() - 1).min() * 100, 1)}


def sp_only(w=0.6):
    on = sw("^GSPC", True); x = w * on
    return x * R.SPY + (1 - x) * cash - x.diff().abs().fillna(0) * B.COST, on


def v7(w=0.6):
    eq, bd = sw("^GSPC", True), sw("IEF", False)
    a, b = w * eq, w * (~eq & bd)
    return a * R.SPY + b * R.IEF + (1 - a - b) * cash - (a.diff().abs() + b.diff().abs()).fillna(0) * B.COST, eq, bd


# 1) 200일선 위/아래 구간 (밴드·확인 없이 종가와 200일선만 비교, 전날 기준)
px = e["^GSPC"].dropna(); r = px.pct_change(); below = (px < px.rolling(200).mean()).shift(1)
d = pd.DataFrame({"r": r, "below": below}).loc[S:].dropna(); d["below"] = d["below"].astype(bool)
worst = d.r.nsmallest(max(1, int(len(d) * 0.01)))
rows = []
for name, m in (("200일선 위", ~d.below), ("200일선 아래", d.below)):
    x = d.r[m]
    rows.append({"구간": name, "날짜비율%": round(m.mean() * 100, 1), "연변동성%": round(x.std() * sqrt(252) * 100, 1),
                 "연평균수익%": round(x.mean() * 252 * 100, 1),
                 "최악의하루_상위1%_비율%": round(m.loc[worst.index].mean() * 100, 0)})
pd.DataFrame(rows).to_csv("results/sens_regime.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string(index=False))

# 2) 확인 일수, 3) 밴드 폭
b0, c0 = B.BAND, B.CONFIRM
rows = []
for c in (0, 1, 3, 5, 10, 20):
    B.CONFIRM = c; x, on = sp_only(); rows.append({"확인일수": c, **st(x)})
B.CONFIRM = c0
pd.DataFrame(rows).to_csv("results/sens_confirm.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string(index=False))
rows = []
for b in (0, 0.005, 0.01, 0.015, 0.02):
    B.BAND = b; x, on = sp_only(); o = on.loc[x.loc[S:].dropna().index]
    rows.append({"밴드%": b * 100, "연전환횟수": round(o.astype(int).diff().abs().sum() / (len(o) / 252), 1), **st(x)})
B.BAND = b0
pd.DataFrame(rows).to_csv("results/sens_band.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string(index=False))

# 4) 비중별 v7
rows = [{"비중%": int(w * 100), **st(v7(w)[0])} for w in (0.4, 0.6, 0.8, 1.0, 1.2)]
pd.DataFrame(rows).to_csv("results/sens_weight.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string(index=False))

# 5) 꺼진 동안 숏
x6, on = sp_only(); off = ~on
short = pd.Series(np.where(on, 0.6 * R.SPY + 0.4 * cash, -0.6 * R.SPY + cash), R.index)
rows = [{"구간": "전체", "방식": "현금 대기", **st(x6)}, {"구간": "전체", "방식": "60% 숏", **st(short)}]
o = off.loc[S:]
rows.append({"구간": "꺼진 날만", "방식": "S&P500 연환산 수익%", "연수익%": round(((1 + R.SPY.loc[S:][o]).prod() ** (252 / o.sum()) - 1) * 100, 1)})
for n, a, b in (("2008", "2007-11-12", "2009-06-10"), ("2011", "2011-08-03", "2012-01-09"), ("2018", "2018-10-12", "2019-02-22"),
                ("2020", "2020-02-28", "2020-06-04"), ("2022", "2022-04-12", "2023-01-27"), ("2025", "2025-03-11", "2025-05-16")):
    m = off & (R.index >= a) & (R.index <= b)
    rows.append({"구간": n, "방식": "구간 누적(현금 / 숏 / S&P500)", "현금%": round(((1 + cash[m]).prod() - 1) * 100, 1),
                 "숏%": round(((1 + short[m]).prod() - 1) * 100, 1), "S&P500%": round(((1 + R.SPY[m]).prod() - 1) * 100, 1)})
pd.DataFrame(rows).to_csv("results/sens_short.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string(index=False))

# 6) 꺼진 구간별 국채
x7, eq, bd = v7()
rows = []
for n, a, b in (("2008 금융위기", "2007-11-12", "2009-06-10"), ("2010 유럽 1차", "2010-05-21", "2010-09-30"), ("2011 유럽 2차", "2011-08-03", "2012-01-09"),
                ("2016 중국·유가", "2015-12-14", "2016-04-01"), ("2018 금리", "2018-10-12", "2019-02-22"), ("2020 코로나", "2020-02-28", "2020-06-04"),
                ("2022 금리인상", "2022-01-26", "2023-01-27")):
    m = (~eq) & (R.index >= a) & (R.index <= b); c, i, s = cash[m], R.IEF[m], bd[m]
    rows.append({"구간": n, "현금%": round(((1 + c).prod() - 1) * 100, 1), "국채무조건%": round(((1 + 0.6 * i + 0.4 * c).prod() - 1) * 100, 1),
                 "v7%": round(((1 + np.where(s, 0.6 * i + 0.4 * c, c)).prod() - 1) * 100, 1), "국채스위치_켜진날%": round(s.mean() * 100)})
pd.DataFrame(rows).to_csv("results/sens_bond_episodes.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).to_string(index=False))

# 7) v7 사실 확인
x = x7.loc[S:].dropna(); nav = (1 + x).cumprod(); dd = nav / nav.cummax() - 1
t = dd.idxmin(); pk = nav.loc[:t].idxmax(); rec = nav.loc[t:][nav.loc[t:] >= nav.loc[pk]].index
state = pd.Series(np.where(eq, "주식", np.where(bd, "국채", "현금")), R.index).loc[x.index]
g = (state != state.shift()).cumsum(); L = state.groupby(g).agg(["first", "size"])
facts = {"기간": f"{x.index[0].date()} ~ {x.index[-1].date()}", "최대낙폭%": round(dd.min() * 100, 1), "낙폭_고점일": str(pk.date()), "낙폭_저점일": str(t.date()),
         "낙폭_회복일": str(rec[0].date()) if len(rec) else "미회복", "연_상태전환횟수": round(((state != state.shift()).sum() - 1) / (len(state) / 252), 1),
         **{f"{k}_비율%": round(v * 100, 0) for k, v in state.value_counts(normalize=True).items()},
         "가장긴_현금구간_거래일": int(L[L["first"] == "현금"]["size"].max())}
pd.Series(facts, name="값").to_csv("results/sens_v7_facts.csv", encoding="utf-8-sig"); print(pd.Series(facts).to_string())
