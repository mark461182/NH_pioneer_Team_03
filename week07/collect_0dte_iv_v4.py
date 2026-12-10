"""
7·8주차: NH선물 API로 S&P 단기 옵션 호가를 모아 'iv_scale'(옵션이 VIX 대비 얼마에 팔리나)을 실측한다.
작성: 2026-11-29 · 팀 풀옵션 · 시세 조회만 (주문 함수 없음)

왜 필요한가
    backtest_daily_income.py 는 하루짜리 옵션 가격을 'VIX × iv_scale' 로 가정한다.
    iv_scale 1.0 → 연 15%, 0.8 → 연 4%, 0.7 → 손실. 이 숫자 하나가 전략의 생사를 가른다.

언제 돌리나 (한국시간, 미국 겨울 정규장 23:30~06:00)
    --mode close  05:40~05:55 : '다음 거래일 만기' 옵션 = 종가→종가 하루짜리  ← 백테스트 가정과 정확히 같은 조건
    --mode open   23:40~23:55 : '오늘 만기' 옵션(0DTE) = 장중만 노출
    하루 두 번, 1~2주 모으면 충분하다. 매번 결과가 iv_quotes.csv 에 한 줄씩 쌓인다.

실행
    pip install pyyaml yfinance scipy
    python collect_0dte_iv.py --mode close
    python collect_0dte_iv.py --mode open
    python collect_0dte_iv.py --summary          # 지금까지 모은 것 요약
    python collect_0dte_iv_v3.py --probe --env paper                 # 서버에 있는 시리즈 코드 찾기
    python collect_0dte_iv_v3.py --env paper --series O_EW1Z26       # 코드 지정해서 수집

키: fetch_night_data.py 와 같은 ~/NHFutures/config/config.yaml 의 <env>.overseas
대상: CME 미니 S&P 요일별 옵션(O_E1A~O_E5D, 금요일 O_EW1~4) · 계약단위 $50 · 기초자산 ES 선물
      (NH 품목정보 기준. 계약 1개 명목금액이 약 $38만이라 실제 운용 규모 판단에도 쓴다)

측정 방법
    백테스트와 같은 가격식(정규근사)으로 각 옵션의 '남은 기간 표준편차 sd'를 역산하고,
    남은 기간을 거래일 T 로 환산해 iv_scale = sd×√(252/T) ÷ (VIX/100). 만기가 며칠짜리든 비교 가능.
    모의 서버에는 요일별 하루짜리(O_E1A 등)가 없고 금요일물(O_EW1~4)과 월물(O_ES)만 있음 → --series 로 지정
    open 모드는 장중만 남아서 같은 값이 작게 나온다(밤사이 몫이 빠짐). 비교용으로 같이 기록한다.
    호가 스프레드(매도호가−매수호가)/중간가 도 기록 → 백테스트 비용 가정(opt_cost_prem=5%) 점검용.
"""
import argparse
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from scipy.optimize import brentq
from scipy.stats import norm

BASE_URL = {"paper": "https://apidemo.futures.co.kr", "real": "https://api.futures.co.kr"}
CONFIG_PATH = Path.home() / "NHFutures" / "config" / "config.yaml"
OUT = Path("iv_quotes.csv")
ET = ZoneInfo("America/New_York")
MONTH = "FGHJKMNQUVXZ"
WEEKDAY_LETTER = {0: "A", 1: "B", 2: "C", 3: "D"}
ES_CANDIDATES = ["ESZ26", "ESH27", "ESM27"]
MONEYNESS = [-0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02]
SLEEP = 0.15


class NH:
    def __init__(self, env: str):
        cfg = (yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}).get(env) or {}
        keys = cfg.get("overseas") or {}
        self.base = str(cfg.get("base_url") or "").strip() or BASE_URL[env]
        ak, sk = str(keys.get("app_key") or "").strip(), str(keys.get("app_secret") or "").strip()
        if not ak or not sk:
            raise SystemExit(f"config.yaml 의 {env}.overseas 키가 비어 있습니다")
        data = urllib.parse.urlencode({"grant_type": "client_credentials", "appkey": ak, "appsecret": sk}).encode()
        with urllib.request.urlopen(urllib.request.Request(self.base + "/auth-service/v1/token", data=data), timeout=10) as r:
            self.token = json.loads(r.read())["access_token"]

    def post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(),
                                     headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
        for i in range(4):
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    time.sleep(SLEEP)
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                if e.code == 429 and i < 3:
                    time.sleep(1.5 * (i + 1)); continue
                raise RuntimeError(f"{path} HTTP {e.code}: {body[:300]}") from None
            except urllib.error.URLError:
                time.sleep(2)
        raise RuntimeError(f"{path} 재시도 초과")

    def price(self, exch: str, sym: str) -> dict:
        b = self.post("/trade/v1/overseas/price", {"Iccurs1": [{"iccurs1_exch_cd": exch, "iccurs1_sym": sym}]})
        rows = b.get("Occurs1") or []
        return rows[0] if rows else {}

    def chain(self, series: str) -> dict:
        return self.post("/trade/v1/overseas/price-all-option", {"exch_cd": "OCME", "sym": series})


def num(x):
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return 0.0


# ───────── 가격식: 백테스트 otm() 과 같은 정규근사 ─────────
def otm(x, sd):
    d = x / sd
    return sd * (norm.pdf(d) - d * (1 - norm.cdf(d)))


def implied_sd(prem_frac, x):
    """명목 대비 프리미엄, 외가 정도 x(>=0) → 남은 기간 표준편차"""
    if prem_frac <= 0:
        return None
    try:
        return brentq(lambda s: otm(x, s) - prem_frac, 1e-5, 0.5)
    except ValueError:
        return None


# ───────── 만기·시리즈 코드 ─────────
def us_trading_day(d: date, step: int) -> date:
    d += timedelta(days=step)
    while d.weekday() >= 5:
        d += timedelta(days=step)
    return d


def series_candidates(exp: date) -> list:
    n = (exp.day - 1) // 7 + 1
    m, yy = MONTH[exp.month - 1], f"{exp.year % 100:02d}"
    out = []
    for k in [n, n - 1, n + 1]:
        if k < 1 or k > 5:
            continue
        if exp.weekday() in WEEKDAY_LETTER:
            out.append(f"O_E{k}{WEEKDAY_LETTER[exp.weekday()]}{m}{yy}")
        else:
            out.append(f"O_EW{k}{m}{yy}")
    if exp.weekday() == 4 and n == 3:
        out.insert(0, f"O_ES{m}{yy}")   # 셋째 금요일은 월물/분기물
    return out


def front_es(c: NH):
    best = None
    for s in ES_CANDIDATES:
        p = c.price("FCME", s)
        v = num(p.get("occurs1_cum_trd_qty"))
        if p and (best is None or v > best[1]):
            best = (s, v, p)
    if not best:
        raise SystemExit("ES 선물 시세를 못 받았습니다 (종목코드 확인 필요)")
    s, _, p = best
    bid, ask, last = num(p.get("occurs1_bid_pric")), num(p.get("occurs1_ask_pric")), num(p.get("occurs1_last_pric"))
    F = (bid + ask) / 2 if bid > 0 and ask > 0 else last
    return s, F


def vix_now():
    try:
        import yfinance as yf
        h = yf.Ticker("^VIX").history(period="5d", interval="1d")
        return float(h.Close.iloc[-1])
    except Exception as e:
        print("  VIX 조회 실패:", e)
        return None


def collect(env: str, mode: str, series_override: str = None):
    now_et = datetime.now(ET)
    today_us = now_et.date()
    if mode == "close":
        exp = us_trading_day(today_us, +1)
    else:
        exp = today_us if today_us.weekday() < 5 else us_trading_day(today_us, +1)
    c = NH(env)
    fut, F = front_es(c)
    vix = vix_now()
    print(f"[{mode}] 미국시각 {now_et:%Y-%m-%d %H:%M} · 목표 만기 {exp} · {fut} F={F:.2f} · VIX={vix}")

    chain, series = None, None
    want = (exp - today_us).days                      # 잔존일(달력일) 기대값
    cands = series_candidates(exp)
    if series_override:                               # 코드를 직접 지정하면 잔존일 확인 없이 사용
        cands, want = [series_override], None
    for s in cands:
        try:
            b = c.chain(s)
        except RuntimeError as e:
            print(f"  시리즈 {s}: 없음 ({str(e)[-60:]})")
            continue
        rows = b.get("Occurs1") or []
        rem = int(num(b.get("rem_dy")))
        ok = bool(rows) and (want is None or abs(rem - want) <= 1)   # 다른 만기를 잘못 잡지 않게 잔존일로 확인
        print(f"  시리즈 {s}: {len(rows)}줄, 잔존일 {rem} (기대 {want}) {'← 사용' if ok else ''}")
        if ok:
            chain, series = b, s
            break
    if not chain:
        # 하루짜리 코드가 없으면(모의 서버) 잔존일이 가장 짧은 시리즈를 자동 선택
        found = [f for f in find_series(c) if f[1] >= 1]
        if not found:
            raise SystemExit("S&P 옵션 시리즈를 못 찾았습니다. --probe 로 확인하세요")
        code = min(found, key=lambda f: f[1])[0]
        chain, series = c.chain(code), code
        print(f"  하루짜리 없음 → 가장 짧은 시리즈 {code} (잔존일 {chain.get('rem_dy')}) 자동 선택")
    # 남은 기간(거래일 단위): 만기일까지 남은 종가 수 − 오늘 장이 이미 지난 비율
    exp_d = today_us + timedelta(days=int(num(chain.get("rem_dy"))))
    closes = int(np.busday_count(today_us, exp_d + timedelta(days=1)))
    t = now_et.hour + now_et.minute / 60
    elapsed = min(max((t - 9.5) / 6.5, 0.0), 1.0) if today_us.weekday() < 5 else 0.0
    T_days = max(closes - elapsed, 0.05)
    print(f"  만기 {exp_d} · 남은 거래일 환산 {T_days:.2f}일")

    strikes = {}
    for r in chain["Occurs1"]:
        k = num(r.get("occurs1_strk_pric"))
        if k > 0:
            strikes[k] = r
    ks = sorted(strikes)
    rows_out = []
    for m in MONEYNESS:
        target = F * (1 + m)
        k = min(ks, key=lambda x: abs(x - target))
        r = strikes[k]
        side = "c" if k >= F else "p"          # 항상 외가 쪽 옵션 사용 (ATM은 콜·풋 둘 다)
        sides = ["c", "p"] if m == 0 else [side]
        for sd_ in sides:
            bid, ask = num(r.get(f"occurs1_{sd_}_bid_pric")), num(r.get(f"occurs1_{sd_}_ask_pric"))
            if bid <= 0 or ask <= 0:
                continue
            mid = (bid + ask) / 2
            x = abs(k / F - 1)
            # 내가격이면 내재가치를 빼서 시간가치만 남김 (하루짜리라 금리 효과는 무시)
            intrinsic = max(F - k, 0) if sd_ == "c" else max(k - F, 0)
            tv = (mid - intrinsic) / F
            sd = implied_sd(tv, x)
            scale = (sd * (252 / T_days) ** 0.5) / (vix / 100) if (sd and vix) else None
            rows_out.append(dict(collected_kst=datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M"),
                                 mode=mode, series=series, expiry=exp_d.isoformat(), rem_dy=chain.get("rem_dy"),
                                 T_days=round(T_days, 3),
                                 fut=fut, F=round(F, 2), vix=vix, target_m=m, strike=k,
                                 moneyness=round(k / F - 1, 4), type=sd_.upper(), bid=bid, ask=ask, mid=mid,
                                 spread_pct=round((ask - bid) / mid, 4), sd_implied=round(sd, 6) if sd else None,
                                 iv_scale=round(scale, 3) if scale else None))
    new = not OUT.exists()
    with OUT.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()) if rows_out else ["empty"])
        if new:
            w.writeheader()
        w.writerows(rows_out)
    for r in rows_out:
        print(f"  {r['type']} K={r['strike']:.0f} ({r['moneyness']:+.2%}) 매수 {r['bid']} 매도 {r['ask']} "
              f"스프레드 {r['spread_pct']:.1%} · sd {r['sd_implied']} · iv_scale {r['iv_scale']}")
    print(f"→ {OUT} 에 {len(rows_out)}줄 추가")


def find_series(c, verbose=False):
    """서버에 있는 S&P 옵션 시리즈를 전부 찾아 (코드, 잔존일, 행사가 수) 목록으로 돌려준다"""
    today = datetime.now(ET).date()
    found = []
    for mon_off in [0, 1]:
        y, mth = today.year + (today.month + mon_off - 1) // 12, (today.month + mon_off - 1) % 12 + 1
        m, yy = MONTH[mth - 1], f"{y % 100:02d}"
        codes = [f"O_ES{m}{yy}"] + [f"O_EW{k}{m}{yy}" for k in range(1, 5)] + \
                [f"O_E{k}{d}{m}{yy}" for k in range(1, 6) for d in "ABCD"]
        for code in codes:
            try:
                b = c.chain(code)
            except RuntimeError:
                continue
            rows = b.get("Occurs1") or []
            if rows:
                found.append((code, int(num(b.get("rem_dy"))), len(rows)))
                if verbose:
                    print(f"  있음: {code}  잔존일 {b.get('rem_dy')}  행사가 {len(rows)}개")
    return found


def probe(env: str):
    found = find_series(NH(env), verbose=True)
    if not found:
        print("  S&P 옵션 시리즈를 하나도 못 찾음 → 이 서버(환경)에는 옵션 시세가 없거나 코드 형식이 다름")


def summary():
    import pandas as pd
    d = pd.read_csv(OUT)
    d["absm"] = d.moneyness.abs().round(3)
    d["만기"] = d["series"]
    t = d.groupby(["만기", "absm"]).agg(횟수=("iv_scale", "size"), iv_scale_평균=("iv_scale", "mean"),
                                         iv_scale_최소=("iv_scale", "min"), 스프레드_평균=("spread_pct", "mean"))
    print(t.round(3))
    print("\n백테스트에 넣을 값: close 모드의 ATM(0%)과 ±1% 평균 iv_scale")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["close", "open"], default="close")
    ap.add_argument("--env", default="real", help="real(시세 조회만) / paper")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--probe", action="store_true", help="서버에 있는 S&P 옵션 시리즈 코드 찾기")
    ap.add_argument("--series", default=None, help="시리즈 코드 직접 지정 (예: O_EW1Z26)")
    a = ap.parse_args()
    if a.probe:
        probe(a.env)
    elif a.summary:
        summary()
    else:
        collect(a.env, a.mode, a.series)
