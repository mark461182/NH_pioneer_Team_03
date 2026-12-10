"""probe_zn.py (2026-12-07) — NH 모의 서버에서 미국 10년 국채 선물(ZN) 종목코드·시세·주문가능수량 확인
주문은 보내지 않습니다 (시세 조회 + 주문가능수량 조회만).
실행: python probe_zn.py   → 결과를 화면과 probe_zn_log.txt 에 저장
"""
import json
import sys
from pathlib import Path

import collect_0dte_iv_v4 as C

EXCH = ["FCME", "FCBT", "FCBOT", "FCBO", "FCBTO"]
SYMS = ["ZNH27", "ZNZ26", "ZNM27", "TYH27"]
OUT = Path("probe_zn_log.txt")


def main():
    lines = []
    say = lambda s: (print(s), lines.append(s))
    c = C.NH("paper")
    found = []
    for ex in EXCH:
        for s in SYMS:
            try:
                p = c.price(ex, s)
            except RuntimeError as e:
                say(f"[{ex} {s}] 오류 {str(e)[-120:]}")
                continue
            if p and C.num(p.get("occurs1_last_pric")) > 0:
                say(f"[{ex} {s}] 있음 · 현재가 {p.get('occurs1_last_pric')} · 매수호가 {p.get('occurs1_bid_pric')} "
                    f"· 매도호가 {p.get('occurs1_ask_pric')} · 거래량 {p.get('occurs1_cum_trd_qty')}")
                found.append((ex, s, p))
            else:
                say(f"[{ex} {s}] 없음")
    if not found:
        say("\n결론: ZN 시세를 못 받았습니다. 종목코드 형식이 다를 수 있습니다.")
    else:
        ex, s, p = max(found, key=lambda t: C.num(t[2].get("occurs1_cum_trd_qty")))
        say(f"\n거래량 기준 근월: {ex} {s}")
        say("원본 필드: " + json.dumps({k: v for k, v in p.items()}, ensure_ascii=False)[:1500])
        try:
            q = c.post("/trade/v1/overseas/orderable-quantity",
                       {"sym": s, "glb_ord_tp_cd": "1", "ord_pric": "0", "stop_pric": ""})
            say("주문가능수량 응답: " + json.dumps(q, ensure_ascii=False)[:600])
        except RuntimeError as e:
            say("주문가능수량 오류: " + str(e)[-300:])
    OUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
