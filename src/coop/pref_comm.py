"""PM0: do messages pay with the preference partners, and does knowing the partner replace them?
(comm plan v5 on the learning partners of plan v5 revision 2). Twin partner, scripted egos, no LLM.

    PYTHONPATH=src:lib/overcooked_ai python -m coop.pref_comm --out outputs/pref_comm --workers 8

Partners: the 8 preference twins (``coop.preferences``) with a message channel
(``coop.messages``, one message = ``msg_cost`` steps, default 1). Each answers
"what are you working on?" with its order, its next step and the utensil it uses; a
``reporter`` also announces each order it takes (``--communication``: responder, reporter or
balanced). Egos, all the steady base of ``preferences.make_ego`` acting on a belief about the poles:

* ``informed``: the true partner's poles, silent;
* ``best_fixed``: the partner-blind card with the best mean over all partners on the calibration
  seeds, silent;
* ``fixed+ask``: starts from best_fixed and asks when it does not know what the partner is on
  (the partner out of view, no fresh answer); it sets its orders and station beliefs from the
  answers (the side of the utensil the partner names; the order it names among the open ones,
  read only while the ego itself is on no order, since the partner leaves the ego's order to it).
  Plating cannot be asked about: no message reveals it;
* ``fixed+ask_always``: as fixed+ask, asking at every decision;
* ``informed+ask``: the informed ego asking as fixed+ask (what asking costs when one knows).

Report per partner (team score = deliveries - lam x violations, paired 95% intervals over judge
seeds): ``d_ask = fixed+ask - best_fixed`` (messages without knowledge),
``d_know = informed - fixed+ask`` (knowledge over asking), ``d_cost = informed - informed+ask``
(asking when it is not needed), with messages and violations per episode.

Checks: d_ask > 0 on at least 6 of 8 partners (messages carry partner knowledge here);
d_know > 0 on at least 6 of 8 (asking does not replace knowing, so memory can pay);
mean d_cost >= 0 (an ego that knows should stop asking).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .preferences import AXES, all_partners, comm_style, make_partner, partner_name, poles_of

MENU = ["boiled_potato_slices", "baked_carrot_soup", "sliced_carrot_and_potato_stew"]
REF = {"boiled_potato_slices": 48, "baked_carrot_soup": 68, "sliced_carrot_and_potato_stew": 57.5}
EGOS = ("informed", "best_fixed", "fixed+ask", "fixed+ask_always", "informed+ask")


def settings(args=None) -> Dict[str, Any]:
    s = {"layout": "open_ing2_env", "menu": MENU, "horizon": 300, "open_orders": 2, "view_radius": 2,
         "deadlines": {"slack": 2.0, "reference": REF, "urgent_steps": 25, "expiry_penalty": 20}, "window": 15,
         "msg_cost": 1, "communication": "responder", "on_request": "keeps"}
    if args is not None:
        s.update(view_radius=args.view_radius, msg_cost=args.msg_cost, communication=args.communication)
    return s


def make_asking_ego(poles: Dict[str, str], menu, query: str, learn: bool = True, name: str = "asking_ego"):
    """A preference ego that asks the partner (``query``: when_unknown | always) and, with
    ``learn``, sets its orders and station beliefs from the answers and reports."""
    from .preferences import _mixins
    PrefEgo = _mixins()[1]

    class AskingEgo(PrefEgo):
        def _communicate(self, ctx):
            if learn:
                for m in list(self.channel.inbox[self.index]):
                    if m.type in ("answer", "report"):
                        self._learn(m.slot, ctx["open"])
            super()._communicate(ctx)

        def _learn(self, slot, open_):
            order, u = slot.get("order"), slot.get("utensil")
            # the order: only while this ego is on no order (the partner leaves the ego's order to
            # it, so an answer given while the ego works on one says nothing about the preference)
            if order and len(open_) >= 2 and open_[0] != open_[-1] and order in open_ and self._self_on() is None:
                self.poles["orders"] = "you_newest" if order == open_[0] else "you_oldest"
            if u in self._home("home_left"):
                self.poles["station"] = "home_left"
            elif u in self._home("home_right"):
                self.poles["station"] = "home_right"
            self.learned.append({"t": self._now(), **{a: self.poles[a] for a in ("orders", "station")}})

    ego = AskingEgo(poles, menu, name)
    ego.comm = {"query": query}
    ego.learned = []
    return ego


def play(s: Dict[str, Any], partner: Dict[str, str], ego: str, belief: Dict[str, str], seed: int) -> Dict[str, Any]:
    from .env import ContinuousOrderEnv
    from .kitchen import Kitchen
    from .messages import Channel
    from .preferences import SatisfactionJudge, make_ego
    env = ContinuousOrderEnv(s["menu"], layout=s["layout"], horizon=s["horizon"], open_orders=s["open_orders"],
                             deadlines=s["deadlines"], order_mode="controlled")
    with contextlib.redirect_stdout(io.StringIO()):
        start = env.reset(seed)
    twin = make_partner(partner, s["menu"], partner_name(partner),
                        communication=comm_style(partner, s["communication"]), on_request=s["on_request"])
    asks = ego.endswith("+ask") or ego.endswith("+ask_always")
    if asks:
        player = make_asking_ego(dict(belief), s["menu"], "always" if ego.endswith("always") else "when_unknown")
    else:
        player = make_ego(dict(belief), s["menu"], ego)
    player.reset(env.mdp, 0, seed, view_radius=s["view_radius"])
    twin.reset(env.mdp, 1, seed, view_radius=s["view_radius"])
    ch = Channel(0, 1, msg_cost=s["msg_cost"])
    player.attach_channel(ch)
    twin.attach_channel(ch)
    judge = SatisfactionJudge(Kitchen(env.mdp, 0, start), partner, 0, 1, s["open_orders"], s["window"])
    while not env.done:
        t, pre = env.t, env.state
        moves = [player.act(pre, t), twin.act(pre, t)]
        with contextlib.redirect_stdout(io.StringIO()):
            env.step([m[0] for m in moves], [m[1] for m in moves])
        judge.observe(t, pre, env.state)
    summ = env.summary()
    learned = getattr(player, "learned", [])
    return {"deliveries": summ["score"], "violations": judge.summary()["by_axis"], "messages": ch.summary(),
            "expired": summ.get("orders_expired", 0),
            "final_belief": {a: player.poles[a] for a in AXES}, "learned_updates": len(learned)}


def team(r: Dict[str, Any], lam: float) -> float:
    return r["deliveries"] - lam * sum(r["violations"].values())


def _job(arg):
    s, partner, ego, belief, seed = arg
    return play(s, partner, ego, belief, seed)


def _pool_map(fn, jobs, workers):
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            return pool.map(fn, jobs, chunksize=2)
    return [fn(j) for j in jobs]


def paired(xs: List[float]) -> Dict[str, Optional[float]]:
    from .voi import paired_ci
    return paired_ci(xs)


def run(calibrate: List[int], judge: List[int], episodes: int = 3, lam: float = 10, workers: int = 1,
        s: Optional[Dict[str, Any]] = None, best_fixed: Optional[str] = None) -> Dict[str, Any]:
    s = s or settings()
    partners = all_partners()
    names = [partner_name(p) for p in partners]
    t0 = time.time()
    if best_fixed is None:       # the partner-blind card: best mean over all partners on calibration seeds (silent)
        jobs = [(s, p, f"card:{e}", poles_of(e), sd * 1000 + k) for p in partners for e in names
                for sd in calibrate for k in range(episodes)]
        res = _pool_map(_job, jobs, workers)
        val: Dict[str, List[float]] = {e: [] for e in names}
        for j, r in zip(jobs, res):
            val[j[2][5:]].append(team(r, lam))
        best_fixed = max(names, key=lambda e: statistics.fmean(val[e]))
    bf = poles_of(best_fixed)
    jobs = []
    for p in partners:
        for e in EGOS:
            belief = p if e.startswith("informed") else bf
            jobs += [(s, p, e, belief, sd * 1000 + k) for sd in judge for k in range(episodes)]
    res = _pool_map(_job, jobs, workers)
    got = {(partner_name(j[1]), j[2], j[4]): r for j, r in zip(jobs, res)}

    def per_seed(p, e, sd, fn):
        return statistics.fmean(fn(got[(p, e, sd * 1000 + k)]) for k in range(episodes))

    score = lambda r: team(r, lam)
    rows = {}
    for p, poles in zip(names, partners):
        d = lambda a, b: paired([per_seed(p, a, sd, score) - per_seed(p, b, sd, score) for sd in judge])
        mean = lambda e, fn: statistics.fmean(per_seed(p, e, sd, fn) for sd in judge)
        rows[p] = {
            "communication": comm_style(poles, s["communication"]),
            "score": {e: mean(e, score) for e in EGOS},
            "violations": {e: mean(e, lambda r: sum(r["violations"].values())) for e in EGOS},
            "messages": {e: mean(e, lambda r: r["messages"]["ego_total"]) for e in EGOS},
            "partner_messages": {e: mean(e, lambda r: r["messages"]["partner_total"]) for e in EGOS},
            "redundant": {e: mean(e, lambda r: r["messages"]["redundant_queries"]) for e in EGOS},
            "belief_right": {e: mean(e, lambda r: statistics.fmean(r["final_belief"][a] == poles[a]
                                                                   for a in ("orders", "station"))) for e in EGOS},
            "d_ask": d("fixed+ask", "best_fixed"), "d_ask_always": d("fixed+ask_always", "best_fixed"),
            "d_know": d("informed", "fixed+ask"), "d_cost": d("informed", "informed+ask")}
    lo = lambda x: x["lo"] is not None and x["lo"] > 0
    checks = {"d_ask > 0 on >= 6 of 8 partners (messages carry partner knowledge)":
              sum(lo(r["d_ask"]) for r in rows.values()) >= 6,
              "d_know > 0 on >= 6 of 8 partners (asking does not replace knowing)":
              sum(lo(r["d_know"]) for r in rows.values()) >= 6,
              "mean d_cost >= 0 (asking is not needed when informed)":
              statistics.fmean(r["d_cost"]["mean"] for r in rows.values()) >= 0}
    return {"settings": s, "lam": lam, "calibrate": calibrate, "judge": judge, "episodes": episodes,
            "best_fixed": best_fixed, "partners": rows, "checks": checks, "seconds": time.time() - t0}


def fmt(rep: Dict[str, Any]) -> str:
    f = lambda d: "-" if d.get("mean") is None else (f"{d['mean']:+6.1f} [{d['lo']:+6.1f},{d['hi']:+6.1f}]"
                                                     if d.get("lo") is not None else f"{d['mean']:+6.1f}")
    s = rep["settings"]
    L = [f"PM0 (messages on the preference partners): {s['layout']}, radius {s['view_radius']}, msg_cost "
         f"{s['msg_cost']}, communication {s['communication']}, lam {rep['lam']}; best_fixed = {rep['best_fixed']}; "
         f"calibration {rep['calibrate']}, judge {rep['judge']}, {rep['episodes']} episodes each",
         "team score per episode (ego messages per episode):"]
    L.append(f"  {'partner':<34}{'comm':<10}" + "".join(f"{e:>22}" for e in EGOS))
    for p, r in rep["partners"].items():
        L.append(f"  {p:<34}{r['communication']:<10}" + "".join(
            f"{r['score'][e]:>14.1f} ({r['messages'][e]:4.1f})" for e in EGOS))
    L.append("violations per episode; share of orders/station beliefs right at the end:")
    for p, r in rep["partners"].items():
        L.append(f"  {p:<34}" + "".join(f"{e} {r['violations'][e]:.2f}/{100 * r['belief_right'][e]:.0f}%  "
                                         for e in EGOS))
    L.append(f"  {'partner':<34}{'d_ask':<26}{'d_ask_always':<26}{'d_know':<26}{'d_cost':<26}")
    for p, r in rep["partners"].items():
        L.append(f"  {p:<34}" + "".join(f"{f(r[k]):<26}" for k in ("d_ask", "d_ask_always", "d_know", "d_cost")))
    mean = lambda k: statistics.fmean(r[k]["mean"] for r in rep["partners"].values())
    L.append(f"  mean over partners: d_ask {mean('d_ask'):+.1f}, d_ask_always {mean('d_ask_always'):+.1f}, "
             f"d_know {mean('d_know'):+.1f}, d_cost {mean('d_cost'):+.1f}")
    L += [f"    {'PASS' if v else 'fail'}  {k}" for k, v in rep["checks"].items()]
    L.append(f"  PM0: {'PASS' if all(rep['checks'].values()) else 'FAIL'}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--eval-seeds", nargs="+", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--lam", type=float, default=10)
    ap.add_argument("--msg-cost", type=int, default=1)
    ap.add_argument("--view-radius", type=int, default=2)
    ap.add_argument("--communication", default="responder", choices=["responder", "reporter", "balanced"])
    ap.add_argument("--best-fixed", help="skip calibration and use this card as best_fixed")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    rep = run(args.seeds, args.eval_seeds, args.episodes, args.lam, args.workers, settings(args), args.best_fixed)
    text = fmt(rep)
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"pm0_{args.communication}_c{args.msg_cost}_r{args.view_radius}_lam{args.lam:g}"
    (args.out / f"{tag}.json").write_text(json.dumps(rep, indent=1, default=str))
    (args.out / f"{tag}.txt").write_text(text)
    with open(args.out / "tuning_log.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": rep["settings"],
                             "best_fixed": rep["best_fixed"], "checks": rep["checks"]}) + "\n")


if __name__ == "__main__":
    main()
