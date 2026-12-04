"""Plan v5 comm, M0: value and crossover of communication (docs/COMM_PARTNER_PLAN_v5.md, 7).
Twin partner with a message channel, scripted egos, no LLM (CPU).

    PYTHONPATH=src:lib/overcooked_ai python -m coop.m0 --cards configs/coop/personas/batch_comm.yaml \\
        --out outputs/m0 --workers 4

Egos per card (the informed ones act with ``proactive_soft``: their part first, then anything
useful, since the strict complement wasted the ego's time in v4 V0):

* ``best_response``: the card's complement, silent (B = 0 knowledge baseline);
* ``br+always_query`` / ``br+always_request``: the same actions with a fixed message policy;
* ``best_response_comm``: the message policy that suits the card plus the actions that use it:
  it takes the order the partner is not on (``independent`` split), queries when the partner's
  order is unknown if the partner is a ``responder`` (a ``reporter`` tells it anyway), and, if
  the partner is ``flexible``, requests the other order and counts on it being done;
* ``steady`` (no knowledge, silent), ``steady+always_query`` (messages without knowledge),
  ``steady+always_request``, and the v4 reactive set (the best one chosen on the calibration
  seeds).

``best_response_comm`` is also played at budgets B in {0, 1, 3} (the oracle budget curve; the
others are unlimited). Per card, paired 95% t intervals over the judge seeds:

* ``d_comm`` = best_response_comm − the best fixed communication policy (best of
  best_response, br+always_query, br+always_request on the calibration seeds);
* knowledge without messages (best_response) vs messages without knowledge (steady+always_query);
* message counts, redundant queries, request efficacy (share of requests the partner acted on).

Pass (plan §7 M0): the best fixed policy differs between the two pilot cards; d_comm > 0 with
the interval excluding 0 on both; steady+always_query stays below best_response_comm.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

MENU = ["boiled_potato_slices", "baked_carrot_soup", "sliced_carrot_and_potato_stew"]
REF = {"boiled_potato_slices": 48, "baked_carrot_soup": 68, "sliced_carrot_and_potato_stew": 57.5}
FIXED = ["best_response", "br+always_query", "br+always_request"]


def egos_for(card) -> List[str]:
    from .voi import REACTIVE
    return FIXED + ["best_response_comm", "best_response_comm@B0", "best_response_comm@B1", "best_response_comm@B3",
                    "steady", "steady+always_query", "steady+always_request"] + [r for r in REACTIVE if r != "steady"]


def comm_policy(card) -> Dict[str, Any]:
    lat = card.latent
    flexible = (lat["adherence"] if isinstance(lat["adherence"], str) else lat["adherence"]["on_urgent"]) == "flexible"
    return {"query": "when_unknown" if lat.get("communication") == "responder" else None,
            "request": flexible, "assume_complies": flexible}


def make_ego(name: str, card, menu: List[str]):
    from .context_partner import ContextPlayer
    from .rules import load_library, parse_rule
    from .voi import _ctx_ego
    base, _, budget = name.partition("@")
    if base == "best_response":
        return ContextPlayer(card.rules, menu, "ego", "proactive_soft", name=name, near_cooking=True), None
    if base.startswith("br+"):
        comm = {"query": "always"} if base.endswith("always_query") else {"request": True}
        return ContextPlayer(card.rules, menu, "ego", "proactive_soft", name=name, near_cooking=True, comm=comm), None
    if base == "best_response_comm":
        split = [parse_rule({"default_work": {"mode": "whole"}}, load_library())]
        b = None if not budget else int(budget[1:])
        return ContextPlayer(split, menu, "ego", "proactive_soft", name=name, near_cooking=True,
                             comm=comm_policy(card)), b
    if base.startswith("steady+"):
        comm = {"query": "always"} if base.endswith("always_query") else {"request": True}
        return ContextPlayer([], menu, "ego", "steady", name=name, comm=comm), None
    return _ctx_ego(name, {}, None, menu), None


def _job(arg):
    from .context_partner import ContextPlayer
    from .messages import Channel
    from .persona_check import play_rule_episode
    from .rules import load_cards
    cards_path, card_name, ego_name, seed, s = arg
    card = load_cards(cards_path)[card_name]
    twin = ContextPlayer(card.rules, s["menu"], "partner", "card", name=card_name, near_cooking=True, latent=card.latent)
    ego, budget = make_ego(ego_name, card, s["menu"])
    ch = Channel(0, 1, msg_cost=s["msg_cost"], budget=budget)
    r = play_rule_episode(s["menu"], s["layout"], s["horizon"], seed, card.rules, ego, s["view_radius"], s["open_orders"],
                          deadlines=s["deadlines"], order_mode="controlled", partner_player=twin, channel=ch)
    m = r["messages"]
    req = r["requests"]
    return {"score": r["score"], "expired": r["orders_expired"], "guards": r["guards"], "ego_msgs": m["ego_total"],
            "partner_msgs": m["partner_total"], "ego_by_type": m["ego"], "redundant": m["redundant_queries"],
            "queries": m["ego"].get("query_intent", 0), "requests": len(req), "complied": sum(x["complied"] for x in req),
            "rejected": m["rejected"]}


def run(cards_path: Path, calibrate: List[int], judge: List[int], episodes: int, s: Dict[str, Any], workers: int = 1,
        cards: Optional[List[str]] = None) -> Dict[str, Any]:
    from multiprocessing import Pool
    from .rules import load_cards
    from .voi import REACTIVE, paired_ci
    all_cards = {n: c for n, c in load_cards(cards_path).items() if c.latent is not None}
    names = cards or list(all_cards)
    seeds = list(calibrate) + list(judge)
    egos = {n: egos_for(all_cards[n]) for n in names}
    jobs = [(str(cards_path), n, e, sd * 1000 + k, s) for n in names for e in egos[n] for sd in seeds
            for k in range(episodes)]
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_job, jobs, chunksize=4)
    else:
        res = [_job(j) for j in jobs]
    got = {(j[1], j[2], j[3]): r for j, r in zip(jobs, res)}
    per = lambda n, e, sd, k="score": statistics.fmean(got[(n, e, sd * 1000 + x)][k] for x in range(episodes))
    mean = lambda n, e, ss, k="score": statistics.fmean(per(n, e, sd, k) for sd in ss)
    d = lambda n, a, b: paired_ci([per(n, a, sd) - per(n, b, sd) for sd in judge])
    rep: Dict[str, Any] = {"settings": s, "calibrate": calibrate, "judge": judge, "episodes": episodes, "cards": {}}
    for n in names:
        best_fixed = max(FIXED, key=lambda e: mean(n, e, calibrate))
        best_react = max(REACTIVE, key=lambda e: mean(n, e, calibrate))
        rows = {e: {k: mean(n, e, judge, k) for k in ("score", "expired", "guards", "ego_msgs", "partner_msgs",
                                                      "queries", "redundant", "requests", "complied", "rejected")}
                for e in egos[n]}
        rep["cards"][n] = {
            "latent": all_cards[n].latent, "policy": comm_policy(all_cards[n]), "rows": rows,
            "best_fixed": best_fixed, "best_reactive": best_react,
            "d_comm": d(n, "best_response_comm", best_fixed),
            "d_comm_vs_reactive": d(n, "best_response_comm", best_react),
            "knowledge_vs_messages": d(n, "best_response", "steady+always_query"),
            "brc_vs_query_no_knowledge": d(n, "best_response_comm", "steady+always_query"),
            "budget_curve": {b: mean(n, f"best_response_comm{'@B' + b if b != 'inf' else ''}", judge)
                             for b in ("0", "1", "3", "inf")}}
    lo = lambda x: x["lo"] is not None and x["lo"] > 0
    c = rep["cards"]
    rep["checks"] = {
        "best fixed communication policy differs between the cards": len({c[n]["best_fixed"] for n in names}) > 1,
        "d_comm > 0 (interval) on every card": all(lo(c[n]["d_comm"]) for n in names),
        "steady+always_query below best_response_comm on every card": all(lo(c[n]["brc_vs_query_no_knowledge"]) for n in names),
    }
    return rep


def fmt(rep: Dict[str, Any]) -> str:
    f = lambda x: "-" if x.get("mean") is None else (f"{x['mean']:+6.1f} [{x['lo']:+6.1f},{x['hi']:+6.1f}]"
                                                     if x.get("lo") is not None else f"{x['mean']:+6.1f}")
    s = rep["settings"]
    L = [f"M0 (plan v5 comm): {s['layout']}, {s['menu']}, timers {s['deadlines']}, radius {s['view_radius']}, "
         f"msg_cost {s['msg_cost']}; calibration {rep['calibrate']}, judge {rep['judge']}, {rep['episodes']} episodes each"]
    for n, c in rep["cards"].items():
        L += ["", f"== {n}  (policy that suits it: {c['policy']}) =="]
        L.append(f"  {'ego':<26}{'score':>8}{'expired':>9}{'ego msgs':>10}{'queries':>9}{'redundant':>11}"
                 f"{'requests':>10}{'complied':>10}{'partner msgs':>14}")
        for e, r in c["rows"].items():
            L.append(f"  {e:<26}{r['score']:8.1f}{r['expired']:9.2f}{r['ego_msgs']:10.1f}{r['queries']:9.1f}"
                     f"{r['redundant']:11.1f}{r['requests']:10.1f}{r['complied']:10.1f}{r['partner_msgs']:14.1f}")
        L.append(f"  best fixed communication policy (calibration): {c['best_fixed']}; best reactive: {c['best_reactive']}")
        L.append(f"  d_comm (best_response_comm - best fixed): {f(c['d_comm'])}")
        L.append(f"  best_response_comm - best reactive: {f(c['d_comm_vs_reactive'])}")
        L.append(f"  knowledge without messages - messages without knowledge (best_response - steady+always_query): "
                 f"{f(c['knowledge_vs_messages'])}")
        L.append(f"  best_response_comm - steady+always_query: {f(c['brc_vs_query_no_knowledge'])}")
        L.append("  budget curve (best_response_comm): " + "  ".join(f"B={b}: {v:.1f}" for b, v in c["budget_curve"].items()))
    L.append("")
    L += [f"  {'PASS' if v else 'fail'}  {k}" for k, v in rep["checks"].items()]
    L.append(f"M0: {'PASS' if all(rep['checks'].values()) else 'FAIL'}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cards", type=Path, default=Path("configs/coop/personas/batch_comm.yaml"))
    ap.add_argument("--only", nargs="+", help="only these cards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--eval-seeds", nargs="+", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--msg-cost", type=int, default=1)       # one message = one action (step)
    ap.add_argument("--view-radius", type=int, default=2)
    ap.add_argument("--slack", type=float, default=2.0)
    ap.add_argument("--urgent-steps", type=int, default=25)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    s = {"layout": "open_ing2_env", "menu": MENU, "horizon": 300, "open_orders": 2, "view_radius": args.view_radius,
         "msg_cost": args.msg_cost,
         "deadlines": {"slack": args.slack, "reference": REF, "urgent_steps": args.urgent_steps, "expiry_penalty": 20}}
    t0 = time.time()
    rep = run(args.cards, args.seeds, args.eval_seeds, args.episodes, s, args.workers, args.only)
    rep["seconds"] = time.time() - t0
    text = fmt(rep)
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"m0_c{args.msg_cost}_r{args.view_radius}_s{args.slack}"
    (args.out / f"{tag}.json").write_text(json.dumps(rep, indent=1, default=str))
    (args.out / f"{tag}.txt").write_text(text)
    with open(args.out / "tuning_log.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": s, "checks": rep["checks"]}) + "\n")


if __name__ == "__main__":
    main()
