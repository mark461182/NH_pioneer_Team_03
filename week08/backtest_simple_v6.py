"""
7·8주차 최종형(v6): 200일선 ±1% 밴드 스위치 + 데일리 커버드콜

v6 변경 (2026-12-06): 200일선에 ±1% 밴드 추가 — 200일선보다 1% 아래로 내려가야 현금, 1% 위로 5일 연속이어야 복귀.
    936개 조합 그리드 + 연도별 워크포워드 검증 결과, 밴드만이 앞(2005~15)·뒤(2016~) 기간 모두에서 나빠지지 않은 개선.
    (워크포워드로 매년 '최적' 조합을 다시 고르는 방식은 고정 규칙보다 샤프 0.76→0.61, 최대낙폭 −10%→−21%로 오히려 악화)

작성: 2026-11-30, 실측 반영 2026-12-02 · 팀 풀옵션

v5 변경: NH API 실측(2026-12-02, ES 주간옵션) 결과를 기본값으로 반영
    - iv_scale 0.75 (짧은 만기 등가격 옵션이 VIX의 약 0.75배에 거래)
    - 옵션 거래비용 = 프리미엄의 2% (실측 스프레드 1~2%)
    - 레인지 기본값 끔 (iv 0.85 미만이면 레인지가 손해)

규칙 (전부)
    1. 지수가 200일선 위 → 투자 / 아래 → 전부 현금. 현금에서 투자로 돌아갈 때는 200일선 위 5일 연속 확인
    2. 투자 중 매일: S&P 선물 60% 매수 + 하루짜리 등가격 콜을 선물의 10%만큼 매도 (원본 타깃데일리커버드콜과 같은 비중)
    3. 레인지(선택 스위치): 하루짜리 아이언 콘도르, 명목 120%, 범위 max(1%, 1.5×최근 20일 하루 변동성), 날개 1%
       → 실측 iv_scale 0.85 이상이면 켜고(--range 1.2), 미만이면 끈다(--range 0)

실행
    python backtest_simple_v4.py --data mkt.csv
    python backtest_simple_v4.py --data mkt.csv --range 0
    python backtest_simple_v4.py --data mkt.csv --iv-scale 0.85

가정은 v3와 같음: 옵션 가격 = 전일 VIX × iv_scale 정규근사, 종가→종가 정산(밤사이 갭 포함),
옵션 비용 = 프리미엄 5% + 명목 0.2bp, 선물 비용 0.5bp, 현금 이자 연 3%
"""
import argparse
import os
from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm

PERIODS = {
    "2008 금융위기": ("2008-01-01", "2009-03-09"),
    "2018-02 볼마겟돈": ("2018-01-26", "2018-02-28"),
    "2020 코로나 급락": ("2020-02-19", "2020-03-23"),
    "2020 코로나 반등": ("2020-03-24", "2020-08-31"),
    "2022 하락": ("2022-01-03", "2022-10-12"),
    "2025-04 관세 급락": ("2025-04-02", "2025-04-08"),
    "2025-04 급반등": ("2025-04-09", "2025-05-20"),
    "2026 1분기 조정": ("2026-01-01", "2026-03-31"),
    "2026-11 조정": ("2026-10-29", "2026-11-20"),
}


def otm(x, sd):
    """외가 정도 x(>=0)인 하루짜리 옵션 가격 (명목 대비), 하루 표준편차 sd"""
    d = x / sd
    return sd * (norm.pdf(d) - d * (1 - norm.cdf(d)))


def load(path):
    if path:
        m = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        m = yf.download(["^GSPC", "^VIX"], start="2005-01-01", auto_adjust=False, progress=False)["Close"]
    return m.rename(columns={"^GSPC": "spx", "^VIX": "vix"})[["spx", "vix"]].dropna()


def run(m, fut_on=0.6, cc=0.10, rng=0.0, iv=0.75, confirm=5, rf=0.03, oc=0.02, band=0.01):
    d = m.copy()
    d["ret"] = d.spx.pct_change()
    d["sma200"] = d.spx.rolling(200).mean()
    d["rv20"] = d.ret.rolling(20).std()
    d = d.dropna()
    on, cnt, prev, nav = True, 0, 0.0, 1.0
    rows = []
    for i in range(1, len(d)):
        y, R = d.iloc[i - 1], d.ret.iloc[i]
        # 규칙 1: 200일선 스위치
        if on and y.spx < y.sma200 * (1 - band):
            on, cnt = False, 0
        elif not on:
            cnt = cnt + 1 if y.spx > y.sma200 * (1 + band) else 0
            on = cnt >= confirm
        sd = y.vix / 100 * iv / sqrt(252)
        f = fut_on if on else 0.0
        cost = abs(f - prev) * 0.00005
        prev = f
        p_fut = f * R
        # 규칙 2: 커버드콜
        p_cc = 0.0
        if on and cc > 0:
            n, pr = cc * f, otm(0.0, sd)
            p_cc = n * (pr - max(R, 0.0))
            cost += n * (oc * pr + 0.00002)
        # 규칙 3: 레인지
        p_rng = 0.0
        if on and rng > 0:
            a, w = max(0.01, 1.5 * y.rv20), 0.01
            sp, lp = otm(a, sd), otm(a + w, sd)
            p_rng = rng * (2 * (sp - lp) - min(max(R - a, 0), w) - min(max(-a - R, 0), w))
            cost += rng * (2 * oc * (sp + lp) + 4 * 0.00002)
        total = p_fut + p_cc + p_rng + rf / 252 - cost
        nav *= 1 + total
        rows.append(dict(date=d.index[i], on=on, ret=R, fut_pnl=p_fut, cc_pnl=p_cc, range_pnl=p_rng,
                         cost=cost, total=total, nav=nav))
    o = pd.DataFrame(rows).set_index("date")
    o["bh"] = (1 + o.ret).cumprod()
    return o


def stats(nav, rf=0.03):
    r = nav.pct_change().dropna()
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (252 / len(r)) - 1
    vol = r.std() * sqrt(252)
    mdd = (nav / nav.cummax() - 1).min()
    return {"연수익": cagr, "변동성": vol, "샤프": (r.mean() * 252 - rf) / vol, "최대낙폭": mdd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="mkt.csv 경로 (없으면 다운로드)")
    ap.add_argument("--fut", type=float, default=0.6, help="투자 중 선물 비중")
    ap.add_argument("--range", type=float, default=0.0, help="레인지 비중 (기본 0=끔, 실측 결과 반영)")
    ap.add_argument("--iv-scale", type=float, default=0.75, help="옵션 가격 = VIX × 이 값 (2026-12-02 실측 등가격 0.75)")
    ap.add_argument("--band", type=float, default=0.01, help="200일선 밴드 (0이면 v5와 동일)")
    ap.add_argument("--opt-cost", type=float, default=0.02, help="옵션 거래비용 = 프리미엄 × 이 값 (실측 스프레드 1~2%)")
    ap.add_argument("--out", default="results/v6_coveredcall")
    a = ap.parse_args()

    o = run(load(a.data), fut_on=a.fut, rng=a.range, iv=a.iv_scale, oc=a.opt_cost, band=a.band)
    os.makedirs(a.out, exist_ok=True)
    o.to_csv(f"{a.out}/daily.csv", encoding="utf-8-sig")
    rows = {"전략 v6": stats(o.nav), "전략 2005~2015": stats(o.nav.loc[:"2015-12-31"]),
            "전략 2016~": stats(o.nav.loc["2016-01-01":]), "S&P500 보유": stats(o.bh)}
    summ = pd.DataFrame(rows).T
    per = []
    for name, (s, e) in PERIODS.items():
        seg = o.loc[s:e]
        if len(seg) > 1:
            per.append({"구간": name, "전략": seg.nav.iloc[-1] / seg.nav.iloc[0] - 1,
                        "S&P500": seg.bh.iloc[-1] / seg.bh.iloc[0] - 1})
    per = pd.DataFrame(per)
    comp = (o[["fut_pnl", "cc_pnl", "range_pnl", "cost"]].mean() * 252).rename("연환산 기여")
    summ.to_csv(f"{a.out}/summary.csv", encoding="utf-8-sig")
    per.to_csv(f"{a.out}/periods.csv", encoding="utf-8-sig", index=False)
    pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
    print(f"\n[설정] 선물 {a.fut:.0%} · 콜 10% · 레인지 {a.range:.0%} · iv_scale {a.iv_scale} · 투자일 비율 {o.on.mean():.0%}")
    print("\n[성과 요약]\n", summ)
    print("\n[구간별]\n", per.to_string(index=False))
    print("\n[주머니별 연환산 기여]\n", comp)


if __name__ == "__main__":
    main()
