"""
paper_trader_v7_v3.py — v7 전략을 NH선물 '모의' 계좌로 매일 운용
작성: 2026-12-07 · 수정: 2026-12-08 (v2: ZN 인도 통지일 전 강제 롤오버) · 2026-12-10 (v3: 주문 성공 코드 판정 수정) · 팀 풀옵션

v3 변경점 — 주문 성공 판정
  NH 주문 응답의 성공 코드는 err_cd "00000" 이다. v2는 "0"·"0000"만 성공으로 봐서
  접수된 주문을 실패로 판단하고 같은 주문을 한 번 더 보냈다 (2026-12-10 시연에서 발견: 5계약 주문이 10계약 체결).
  v3는 0으로만 이뤄진 코드를 모두 성공으로 본다.

v7 = v6 + "S&P 스위치가 꺼진 동안 미국 10년 국채 선물(ZN) 보유 (국채도 자기 200일선 위일 때만)"
  · S&P 켜짐                → ES 선물 60%  (국채 0)
  · S&P 꺼짐 + 국채 켜짐     → ZN 선물 60%  (ES 0)
  · S&P 꺼짐 + 국채 꺼짐     → 전부 현금
  스위치 규칙은 두 자산 모두 같음: 200일선 −1% 아래 하루면 끄기, +1% 위 5일 연속이면 켜기
  국채 신호는 IEF(배당 포함 가격)로 계산 → backtest_improve_v1.py 의 3a 안과 같은 규칙

하는 일 (하루 한 번)
  1) 두 신호 계산 → 2) 목표 계약 수 계산 → 3) 잔고와의 차이만 주문 (롤오버 포함) → 4) paper_daily_v7.csv 기록

안전장치 (v6와 같음)
  - 모의(paper) 서버만 사용 · --execute 없으면 계획만 출력
  - 차이만 주문 → 여러 번 실행해도 중복 주문 없음
  - 계약 수 상한: ES --max (기본 3), ZN --max-zn (기본 8)
  - 주문 실패 시 1회 재시도 후 중단
  - 콜 매도는 생략 (모의 서버 신규매도 불가 7093)

실행 (week7 폴더, collect_0dte_iv_v4.py 와 같은 폴더)
  python paper_trader_v7_v3.py                       # 오늘 신호와 주문 계획만
  python paper_trader_v7_v3.py --execute             # 계획대로 모의 주문
  python paper_trader_v7_v3.py --status              # 잔고만
  python paper_trader_v7_v3.py --force bond --execute   # 시연: S&P 꺼짐 + 국채 켜짐으로 가정
  python paper_trader_v7_v3.py --force equity --execute # 시연: S&P 켜짐으로 가정
  python paper_trader_v7_v3.py --force cash --execute   # 시연: 전부 정리
자동 실행: register_paper_daily_v7_v3.bat (월~금 08:10 KST)

v2 변경점 — ZN 강제 롤오버
  ZN은 실물 인도 상품이라, 만기월 직전 달 마지막 영업일(인도 통지 시작일, FND)을 넘겨 매수 포지션을 들고 있으면
  실제 국채를 인수해야 할 수 있다. 그래서 FND 7일 전부터는 그 월물을 근월 후보에서 빼고 다음 분기물을 근월로 삼는다.
  (예: ZNH27의 FND는 2027-02-26 → 2027-02-19부터 ZNM27로 넘김)
  보유 중인 옛 월물은 기존 롤오버 로직(근월이 아닌 보유분 정리 → 근월 매수)으로 자동 정리된다.
"""
import argparse
import calendar
import csv
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import collect_0dte_iv_v4 as C   # NH 클래스(토큰·post·price), front_es, num

KST = ZoneInfo("Asia/Seoul")
ES_MULT, ZN_MULT, RATIO = 50.0, 1000.0, 0.6
MA, BAND, CONFIRM = 200, 0.01, 5
ZN_EXCH = ["FCME", "FCBT", "FCBOT", "FCBO"]          # probe_zn.py 결과에 맞춰 첫 번째가 맞으면 그대로
ZN_ROLL_DAYS = 7                                   # 인도 통지일(FND) 며칠 전에 다음 월물로 넘길지
QMONTHS = [(3, "H"), (6, "M"), (9, "U"), (12, "Z")]
DAILY = Path("paper_daily_v7.csv")   # v1과 같은 기록 파일에 이어 씀
LOG = Path("live_log.csv")        # 요청·응답 원문 (계좌번호 포함 가능 → 공유 금지)


# ───────── 1. 신호 ─────────
def switch_state(px):
    sma = px.rolling(MA).mean()
    on, cnt = True, 0
    for p, s in zip(px.iloc[MA:], sma.iloc[MA:]):
        if on and p < s * (1 - BAND):
            on, cnt = False, 0
        elif not on:
            cnt = cnt + 1 if p > s * (1 + BAND) else 0
            on = cnt >= CONFIRM
    s = float(sma.iloc[-1])
    return dict(date=str(px.index[-1].date()), close=float(px.iloc[-1]), sma200=s,
                upper=s * (1 + BAND), lower=s * (1 - BAND), on=on, count=cnt)


def signals():
    import yfinance as yf
    eq = yf.Ticker("^GSPC").history(period="3y", interval="1d")["Close"].dropna()
    bd = yf.Ticker("IEF").history(period="3y", interval="1d", auto_adjust=True)["Close"].dropna()
    return switch_state(eq), switch_state(bd)


# ───────── 2. 시세 ─────────
def mid(p):
    bid, ask, last = C.num(p.get("occurs1_bid_pric")), C.num(p.get("occurs1_ask_pric")), C.num(p.get("occurs1_last_pric"))
    return (bid + ask) / 2 if bid > 0 and ask > 0 else last


def first_notice_day(year, month):
    """ZN 인도 통지 시작일: 만기월 직전 달의 마지막 영업일 (공휴일은 무시한 근사)"""
    y, m = (year, month - 1) if month > 1 else (year - 1, 12)
    d = date(y, m, calendar.monthrange(y, m)[1])
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def zn_candidates(today):
    """FND - ZN_ROLL_DAYS 가 지나지 않은 분기물을 가까운 순서로 2개"""
    out = []
    for y in (today.year, today.year + 1, today.year + 2):
        for m, code in QMONTHS:
            fnd = first_notice_day(y, m)
            if today < fnd - timedelta(days=ZN_ROLL_DAYS):
                out.append((f"ZN{code}{y % 100:02d}", fnd))
    return out[:2]


def front_zn(c, today=None):
    """인도 통지일이 충분히 남은 가장 가까운 월물 중 시세가 있는 것"""
    today = today or datetime.now(KST).date()
    for sym, fnd in zn_candidates(today):
        for ex in ZN_EXCH:
            try:
                p = c.price(ex, sym)
            except RuntimeError:
                continue
            if p and C.num(p.get("occurs1_last_pric")) > 0:
                return sym, mid(p), fnd
    return None, None, None


# ───────── 3. 잔고 ─────────
def holdings(c):
    b = c.post("/trade/v1/overseas/open-interest", {"nxt_key": ""})
    fut, opt = {}, []
    for r in b.get("Occurs1") or []:
        q = int(C.num(r.get("occurs1_cls_psb_qty")))
        if q <= 0:
            continue
        sym = str(r.get("occurs1_sym") or "").strip()
        signed = q if str(r.get("occurs1_trd_tp")) == "1" else -q
        if str(r.get("occurs1_fut_opt_tp")) == "1":
            fut[sym] = fut.get(sym, 0) + signed
        else:
            opt.append((sym, signed))
    return fut, opt


# ───────── 4. 주문 ─────────
def raw_log(action, req, resp):
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["시각(KST)", "동작", "요청", "응답"])
        w.writerow([datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"), action,
                    json.dumps(req, ensure_ascii=False), json.dumps(resp, ensure_ascii=False)[:2000]])


def order(c, sym, qty_signed, execute, tag):
    side = "1" if qty_signed > 0 else "2"
    qty = abs(qty_signed)
    body = {"qt_div_cd": "1", "sym": sym, "trd_div_cd": side, "glb_ord_tp_cd": "1",
            "ord_qty": str(qty), "ord_pric": "0", "stop_pric": "", "org_ord_no": "0"}
    print(f"  [{tag}] {sym} {'매수' if side == '1' else '매도'} {qty}계약 시장가" + ("" if execute else "  (계획)"))
    if not execute:
        return f"{tag}:계획"
    msg = ""
    for attempt in (1, 2):
        try:
            r = c.post("/trade/v1/overseas/order", body)
            raw_log(tag, body, r)
            err = r.get("err_cd")
            # v3: 성공 코드는 "00000". 예전에는 "0"·"0000"만 성공으로 봐서, 접수된 주문을 실패로 알고 한 번 더 보냈다
            if not err or set(str(err).strip()) <= {"0"}:
                print(f"     → 접수 (주문번호 {r.get('ord_no')})")
                return f"{tag}:접수"
            msg = f"오류 {err} {r.get('err_msg', '')}"
        except RuntimeError as e:
            msg = str(e)[-120:]
            raw_log(tag, body, {"error": msg})
        print(f"     → {attempt}차 실패: {msg}")
        time.sleep(2)
    raise SystemExit(f"[중단] {tag} 주문이 2번 실패했습니다: {msg}")


def daily_log(row):
    new = not DAILY.exists()
    with DAILY.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def plan_leg(c, held, prefix, front, target, execute, label):
    """prefix(ES/ZN)로 시작하는 보유분을 front 종목 target 계약으로 맞춤. 근월이 아닌 보유분은 정리(롤오버)."""
    acts = []
    for sym, q in held.items():
        if sym.startswith(prefix) and sym != front and q != 0:
            acts.append(order(c, sym, -q, execute, f"{label}-롤오버정리" if target else f"{label}-정리"))
    cur = held.get(front, 0) if front else 0
    diff = target - cur
    if front and diff != 0:
        tag = f"{label}-진입" if cur == 0 else (f"{label}-정리" if target == 0 else f"{label}-수량조정")
        acts.append(order(c, front, diff, execute, tag))
    return acts


# ───────── 5. 하루 실행 ─────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--capital", type=float, default=1_000_000, help="운용 금액(달러)")
    ap.add_argument("--max", type=int, default=3, help="ES 계약 수 상한")
    ap.add_argument("--max-zn", type=int, default=8, help="ZN 계약 수 상한")
    ap.add_argument("--force", choices=["equity", "bond", "cash"], help="시연용: 상태를 강제로 지정")
    ap.add_argument("--today", help=argparse.SUPPRESS)   # 테스트용 날짜 (YYYY-MM-DD)
    a = ap.parse_args()

    c = C.NH("paper")
    held, opt_held = holdings(c)
    if a.status:
        print("[잔고] 선물:", held or "없음", "· 옵션:", opt_held or "없음")
        return

    eq, bd = signals()
    if a.force:
        mode, applied = a.force, "시연-" + a.force
    else:
        mode = "equity" if eq["on"] else ("bond" if bd["on"] else "cash")
        applied = "신호"

    es_front, F = C.front_es(c)
    today = date.fromisoformat(a.today) if a.today else None
    zn_front, Z, zn_fnd = front_zn(c, today)
    es_target = max(1, min(a.max, int(RATIO * a.capital / (F * ES_MULT)))) if mode == "equity" else 0
    zn_target = 0
    if mode == "bond":
        if not zn_front:
            raise SystemExit("[중단] ZN 시세를 못 받았습니다. probe_zn.py 로 종목코드를 먼저 확인하세요.")
        zn_target = max(1, min(a.max_zn, int(RATIO * a.capital / (Z * ZN_MULT))))

    def line(name, s):
        st = "켜짐" if s["on"] else f"꺼짐 · 복귀 확인 {s['count']}/{CONFIRM}"
        return (f"[{name}] {s['date']} 종가 {s['close']:.2f} · 200일선 {s['sma200']:.2f} "
                f"(끄기선 {s['lower']:.2f} / 켜기선 {s['upper']:.2f}) → {st}")
    print(line("S&P500", eq))
    print(line("국채 IEF", bd))
    label = {"equity": "주식 (ES 60%)", "bond": "국채 (ZN 60%)", "cash": "현금"}[mode]
    print(f"[결정] {label}" + (f"  [{applied} 적용]" if applied != "신호" else ""))
    print(f"[시세] ES 근월 {es_front} {F:.2f} (1계약 ${F * ES_MULT:,.0f})"
          + (f" · ZN 근월 {zn_front} {Z:.4f} (1계약 ${Z * ZN_MULT:,.0f}, 인도통지일 {zn_fnd})" if zn_front else " · ZN 시세 없음"))
    print(f"[목표] ES {es_target}계약 · ZN {zn_target}계약 · [보유] {held or '없음'}")

    acts = plan_leg(c, held, "ES", es_front, es_target, a.execute, "ES")
    acts += plan_leg(c, held, "ZN", zn_front, zn_target, a.execute, "ZN")
    if mode != "equity":
        for sym, q in opt_held:
            acts.append(order(c, sym, -q, a.execute, "옵션-정리"))
    if not acts:
        print("[판단] 목표와 보유가 같음 → 주문 없음")

    daily_log({"실행시각": datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "신호일": eq["date"],
               "S&P종가": round(eq["close"], 2), "S&P200일선": round(eq["sma200"], 2),
               "S&P상태": "켜짐" if eq["on"] else f"꺼짐 {eq['count']}/{CONFIRM}",
               "국채종가": round(bd["close"], 2), "국채200일선": round(bd["sma200"], 2),
               "국채상태": "켜짐" if bd["on"] else f"꺼짐 {bd['count']}/{CONFIRM}",
               "결정": label, "적용": applied, "ES근월": es_front, "ES가격": round(F, 2),
               "ZN근월": zn_front or "", "ZN가격": round(Z, 4) if Z else "",
               "ES목표": es_target, "ZN목표": zn_target, "보유전": json.dumps(held, ensure_ascii=False),
               "주문": "|".join(acts) or "없음", "전송": "예" if a.execute else "계획"})
    if a.execute and acts:
        time.sleep(3)
        print("[확인] 주문 후 잔고:", holdings(c)[0] or "없음")


if __name__ == "__main__":
    sys.exit(main())
