"""
8주차 실행 검증 v2: v5 전략(200일선 스위치 + ES 선물 + 콜 매도)을 NH선물 '모의' 계좌로 한 번 돌린다
작성: 2026-12-02 · 팀 풀옵션
v2: 모의 서버가 일부 행사가 주문을 거절(7395 거절, 7400 통과) → 주문가능수량 조회로 통과하는 행사가를 자동 선택

목적은 수익이 아니라 "신호 → 주문 → 체결 → 정산"이 API로 끝까지 도는지 확인하는 것.
안전장치
    - 모의(paper) 환경만 허용. 실전(real) 주문은 코드에서 막아둠
    - 기본은 --dry-run 과 같음: 주문을 만들기만 하고 보내지 않음. 실제 전송은 --execute 를 붙여야 함
    - 모든 요청·응답을 live_log.csv 에 남김

실행 (week7 폴더, 키 파일은 collect_0dte_iv_v4.py 와 같은 ~/NHFutures/config/config.yaml 의 paper.overseas)
    python live_v5_paper_v2.py                      # 1) 신호·목표 포지션·주문 계획만 출력 (전송 안 함)
    python live_v5_paper_v2.py --execute            # 2) 계획대로 모의 주문 전송
    python live_v5_paper_v2.py --status             # 3) 잔고·주문내역 확인
    python live_v5_paper_v2.py --flatten --execute  # 4) 잔고를 읽어 보유분 전부 시장가 반대매매

규모
    ES 선물·ES 옵션 모두 1계약 = 지수 × $50 (약 $37만).
    v5 비율(선물 60%, 콜은 선물의 10%)을 그대로 지키려면 선물 10계약 이상이 필요.
    --test-size(기본) 는 실행 검증용으로 선물 1계약 + 콜 1계약 (콜 비중 100%, 비율과 다름을 로그에 표시).
    --notional 달러 를 주면 v5 비율대로 계약 수를 계산 (콜이 0계약이면 콜 주문 생략).
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import collect_0dte_iv_v4 as C   # NH 클래스, 시리즈 탐색, ES 선물 시세 재사용

KST = ZoneInfo("Asia/Seoul")
LOG = Path("live_log.csv")
MULT = 50.0              # ES 선물·옵션 승수
FUT_RATIO, CC_RATIO, CONFIRM = 0.6, 0.10, 5
OPT_TICK = 0.05          # ES 옵션 최소 호가단위(가격대에 따라 0.05/0.25) — 거절되면 0.25 로


# ───────── 1. 신호 ─────────
def signal():
    """S&P500 일봉으로 200일선 스위치 상태를 v5 규칙 그대로 재현"""
    import yfinance as yf
    px = yf.Ticker("^GSPC").history(period="2y", interval="1d")["Close"].dropna()
    sma = px.rolling(200).mean()
    on, cnt = True, 0
    for p, s in zip(px.iloc[200:], sma.iloc[200:]):
        if on and p < s:
            on, cnt = False, 0
        elif not on:
            cnt = cnt + 1 if p > s else 0
            on = cnt >= CONFIRM
    return dict(date=str(px.index[-1].date()), close=float(px.iloc[-1]), sma200=float(sma.iloc[-1]),
                on=on, confirm_count=cnt)


# ───────── 2. 옵션 고르기 ─────────
def pick_call(c, F):
    found = [f for f in C.find_series(c) if f[1] >= 1]
    if not found:
        raise SystemExit("옵션 시리즈를 못 찾았습니다")
    code = min(found, key=lambda f: f[1])[0]
    chain = c.chain(code)
    rows = [r for r in chain.get("Occurs1") or [] if C.num(r.get("occurs1_strk_pric")) > 0]
    rows.sort(key=lambda r: abs(C.num(r.get("occurs1_strk_pric")) - F))
    # 모의 서버는 시세가 있어도 주문을 못 받는 행사가가 있음(예: 7395 거절, 7400 통과)
    # → 등가격에서 가까운 순서로 '주문가능수량'을 조회해 통과하는 첫 행사가를 쓴다
    for r in rows[:8]:
        sym = str(r.get("occurs1_c_sym") or "").strip()
        bid = C.num(r.get("occurs1_c_bid_pric"))
        if not sym or bid <= 0:
            continue
        try:
            q = c.post("/trade/v1/overseas/orderable-quantity",
                       {"sym": sym, "glb_ord_tp_cd": "2", "ord_pric": tick(bid), "stop_pric": ""})
        except RuntimeError as e:
            print(f"  행사가 {C.num(r['occurs1_strk_pric']):.0f} 주문 불가 → 다음 ({str(e)[-60:]})")
            continue
        return dict(series=code, rem_dy=chain.get("rem_dy"), strike=C.num(r["occurs1_strk_pric"]), sym=sym,
                    bid=bid, ask=C.num(r.get("occurs1_c_ask_pric")),
                    sell_psb=C.num(q.get("new_sel_ord_psb_qty")))
    raise SystemExit("주문 가능한 등가격 근처 콜을 찾지 못했습니다")


def tick(x, t=OPT_TICK):
    return f"{math.floor(x / t + 1e-9) * t:.2f}"


# ───────── 3. 주문 ─────────
def order_body(sym, side, qty, limit=None):
    """side: '1' 매수, '2' 매도 · limit 없으면 시장가"""
    return {"qt_div_cd": "1", "sym": sym, "trd_div_cd": side,
            "glb_ord_tp_cd": "2" if limit else "1", "ord_qty": str(qty),
            "ord_pric": limit if limit else "0", "stop_pric": "", "org_ord_no": "0"}


def log(action, req, resp):
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["시각(KST)", "동작", "요청", "응답"])
        w.writerow([datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"), action,
                    json.dumps(req, ensure_ascii=False), json.dumps(resp, ensure_ascii=False)[:2000]])


def send(c, action, body, execute):
    print(f"  [{action}] {body['sym']} {'매수' if body['trd_div_cd'] == '1' else '매도'} {body['ord_qty']}계약 "
          f"{'지정가 ' + body['ord_pric'] if body['glb_ord_tp_cd'] == '2' else '시장가'}")
    if not execute:
        log(action + " (계획)", body, {})
        return None
    try:
        resp = c.post("/trade/v1/overseas/order", body)
    except RuntimeError as e:
        resp = {"error": str(e)}
    err = resp.get("err_cd") or resp.get("error")
    print(f"     → 주문번호 {resp.get('ord_no')} · {'오류 ' + str(err) + ' ' + str(resp.get('err_msg', '')) if err else '접수'}")
    log(action, body, resp)
    return resp


def status(c):
    for path, payload, name in [("/trade/v1/overseas/open-interest", {"nxt_key": ""}, "잔고"),
                                ("/trade/v1/overseas/order-history", {"inq_div": "0", "trd_div_cd": "0", "nxt_key": ""}, "주문내역")]:
        try:
            b = c.post(path, payload)
        except RuntimeError as e:
            print(f"[{name}] 조회 실패: {e}")
            continue
        rows = b.get("Occurs1") or []
        print(f"\n[{name}] {len(rows)}건")
        for r in rows[:20]:
            keep = {k.replace("occurs1_", ""): v for k, v in r.items()
                    if any(s in k for s in ("sym", "qty", "pric", "bs", "trd_div", "ord_no", "stat", "err", "pl"))}
            print("  ", keep)
        log(name + " 조회", payload, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="실제로 모의 주문 전송 (없으면 계획만)")
    ap.add_argument("--status", action="store_true", help="잔고·주문내역 조회")
    ap.add_argument("--flatten", action="store_true", help="선물 매도 + 콜 환매로 정리")
    ap.add_argument("--ignore-signal", action="store_true", help="신호가 현금이어도 검증용으로 주문")
    ap.add_argument("--notional", type=float, default=0, help="v5 비율로 계산할 운용 명목금액(달러). 0이면 검증용 1계약")
    a = ap.parse_args()

    c = C.NH("paper")    # 실전(real)은 의도적으로 지원하지 않음
    if a.status:
        status(c)
        return

    if a.flatten:
        # 잔고를 읽어 보유 중인 것만 반대매매 (선물·옵션 모두 시장가)
        b = c.post("/trade/v1/overseas/open-interest", {"nxt_key": ""})
        rows = [r for r in b.get("Occurs1") or [] if C.num(r.get("occurs1_cls_psb_qty")) > 0]
        if not rows:
            print("[정리] 보유 포지션 없음")
        for r in rows:
            sym = str(r.get("occurs1_sym")).strip()
            qty = int(C.num(r.get("occurs1_cls_psb_qty")))
            side = "2" if str(r.get("occurs1_trd_tp")) == "1" else "1"     # 매수 보유 → 매도, 매도 보유 → 매수
            send(c, "정리-" + ("선물" if str(r.get("occurs1_fut_opt_tp")) == "1" else "옵션"),
                 order_body(sym, side, qty), a.execute)
        return

    fut, F = C.front_es(c)
    sig = signal()
    print(f"[신호] {sig['date']} S&P {sig['close']:.1f} / 200일선 {sig['sma200']:.1f} → "
          f"{'투자' if sig['on'] else '현금'} (복귀 확인 {sig['confirm_count']}/{CONFIRM})")
    print(f"[시세] {fut} F={F:.2f}")
    log("신호", sig, {"fut": fut, "F": F})

    call = pick_call(c, F)
    print(f"[옵션] {call['series']} 잔존 {call['rem_dy']}일 · 콜 {call['sym']} 매수 {call['bid']} / 매도 {call['ask']} · 신규매도 가능 {call['sell_psb']:.0f}계약")

    if a.notional > 0:
        n_fut = int(FUT_RATIO * a.notional / (F * MULT))
        n_cc = int(round(CC_RATIO * n_fut))
        note = f"v5 비율 (명목 ${a.notional:,.0f})"
    else:
        n_fut, n_cc = 1, 1
        note = "검증용 1계약 (콜 비중 100% — v5 비율 아님)"
    print(f"[규모] 선물 {n_fut}계약 · 콜 {n_cc}계약 · {note}")

    if not sig["on"] and not a.ignore_signal:
        print("[판단] 현금 상태 → 전략상 신규 주문 없음. 주문 경로만 검증하려면 --ignore-signal 을 붙이세요")
        return
    send(c, "진입-선물매수", order_body(fut, "1", n_fut), a.execute)
    if n_cc > 0 and call["sym"] and call["bid"] > 0:
        send(c, "진입-콜매도", order_body(call["sym"], "2", n_cc, tick(call["bid"])), a.execute)
    else:
        print("  콜 주문 생략 (계약 수 0 또는 호가 없음)")
    if not a.execute:
        print("\n※ 계획만 출력했습니다. 문제가 없으면 --execute 를 붙여 다시 실행하세요.")


if __name__ == "__main__":
    sys.exit(main())
