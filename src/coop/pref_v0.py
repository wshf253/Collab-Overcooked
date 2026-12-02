"""Plan v5 V0: does knowing the partner's preferences pay, and can it be learned over days?
(docs/SHIFT_PREFERENCE_PLAN_v5.md, 5). Twin partner, scripted egos, no LLM.

    PYTHONPATH=src:lib/overcooked_ai python -m coop.pref_v0 --out outputs/pref_v0 --workers 4

Partners: the 8 pole combinations (``coop.preferences``, revision 2: orders, station,
plating), each played by the ``whole`` twin with the behaviour of its poles. Egos:

* ``card:<partner>``: a steady ego acting on that partner's preferences (``preferences.make_ego``). The
  true partner's is ``informed``; with one axis flipped it is ``wrong:<axis>``; the one with
  the best mean over all partners on the calibration seeds is ``best_fixed`` (no partner
  knowledge). All share the steady base, so they differ only in how they treat preferences;
* the reactive set of v4 V0 (``steady``, ``always/never_take_urgent``, ``wait_and_see:k``);
* ``bayes_learner``: a belief over the 8 partners (independent axes, uniform prior). Each
  episode it plays the card with the best expected score under its belief (the value table is
  the ego x partner crossover on the calibration seeds). After each episode it updates on noisy
  cues from what it saw the partner do (``CUE_LIK``); after each day on the day feedback, which
  names at most one violated pole. 5 days x 3 episodes, a fresh learner per (partner, seed).

Team score = deliveries - lam x violations. The scripted egos do not depend on ``lam``, so
the crossover is computed once and scored for every ``lam``.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .preferences import AXES, all_partners, day_feedback, flip, make_ego, make_partner, partner_name, poles_of

MENU = ["boiled_potato_slices", "baked_carrot_soup", "sliced_carrot_and_potato_stew"]
REF = {"boiled_potato_slices": 48, "baked_carrot_soup": 68, "sliced_carrot_and_potato_stew": 57.5}
# Cues the scripted learner gets from what it saw the partner do (in its view): which side's
# utensil the partner loaded (station; it may use the other side when its own is busy), which
# order it worked on (orders; it takes the other one when the ego is on its own). Likelihood
# of the cue under the pole it points to vs the other pole. Plating gives no cue: only the
# day feedback reveals it.
CUE_LIK = {"station": (0.85, 0.15), "orders": (0.7, 0.3)}


def settings(args=None) -> Dict[str, Any]:
    s = {"layout": "open_ing2_env", "menu": MENU, "horizon": 300, "open_orders": 2, "view_radius": 2,
         "deadlines": {"slack": 2.0, "reference": REF, "urgent_steps": 25, "expiry_penalty": 20}, "window": 15}
    if args is not None:
        s["deadlines"] = dict(s["deadlines"], slack=args.slack, urgent_steps=args.urgent_steps,
                              expiry_penalty=args.expiry_penalty)
        s["window"] = args.window
    return s


def play(s: Dict[str, Any], partner: Dict[str, str], ego: str, seed: int) -> Dict[str, Any]:
    """One episode; ``ego`` is ``card:<name>`` or a reactive policy name."""
    from .env import ContinuousOrderEnv
    from .kitchen import Kitchen
    from .preferences import SatisfactionJudge
    from .voi import _ctx_ego
    env = ContinuousOrderEnv(s["menu"], layout=s["layout"], horizon=s["horizon"], open_orders=s["open_orders"],
                             deadlines=s["deadlines"], order_mode="controlled")
    with contextlib.redirect_stdout(io.StringIO()):
        start = env.reset(seed)
    twin = make_partner(partner, s["menu"], partner_name(partner))
    if ego.startswith("card:"):
        player = make_ego(poles_of(ego[5:]), s["menu"], ego)
    else:
        player = _ctx_ego(ego, {}, None, s["menu"])
    player.reset(env.mdp, 0, seed, view_radius=s["view_radius"])
    twin.reset(env.mdp, 1, seed, view_radius=s["view_radius"])
    kit = Kitchen(env.mdp, 0, start)
    judge = SatisfactionJudge(kit, partner, 0, 1, s["open_orders"], s["window"])
    from .preferences import _parse, home_set
    left, right = home_set(kit, "home_left"), home_set(kit, "home_right")
    cues: List[Tuple[str, str]] = []
    while not env.done:
        t, pre = env.t, env.state
        moves = [player.act(pre, t), twin.act(pre, t)]
        with contextlib.redirect_stdout(io.StringIO()):
            env.step([m[0] for m in moves], [m[1] for m in moves])
        judge.observe(t, pre, env.state)
        verb, args = _parse((env.state.ml_actions or [None, None])[1])
        if verb == "put_obj_in_utensil" and args and twin._in_other_view():
            if args[0] in left:
                cues.append(("station", "home_left"))
            elif args[0] in right:
                cues.append(("station", "home_right"))
    judge.finish()
    summ = env.summary()
    for d in twin.decision_log:          # which order the partner chose, when the ego saw it
        if d.get("in_other_view") and d["job"].get("order") is not None:
            cues.append(("orders", "you_newest" if d["job"]["order"] == 0 else "you_oldest"))
    return {"deliveries": summ["score"], "violations": judge.summary()["by_axis"], "events": dict(judge.summary()["events"]),
            "expired": summ.get("orders_expired", 0), "guards": len(twin.guards),
            "violation_list": judge.violations, "cues": cues}


def team(r: Dict[str, Any], lam: float) -> float:
    return r["deliveries"] - lam * sum(r["violations"].values())


def _job(arg):
    s, partner, ego, seed = arg
    return play(s, partner, ego, seed)


# ---------------------------------------------------------------------- #
# Bayesian learner
# ---------------------------------------------------------------------- #
class Learner:
    def __init__(self, value: Dict[Tuple[str, str], float]):
        self.value = value                                      # (ego card, partner) -> mean team score
        self.p_b = {a: 0.5 for a in AXES}                       # P(pole B) per axis
        self.known: set = set()                                 # axes the day feedback named

    def belief(self) -> Dict[str, float]:
        out = {}
        for p in all_partners():
            pr = 1.0
            for a, (x, y) in AXES.items():
                pr *= self.p_b[a] if p[a] == y else 1 - self.p_b[a]
            out[partner_name(p)] = pr
        return out

    def choose(self) -> str:
        b = self.belief()
        egos = sorted({e for e, _ in self.value})
        return max(egos, key=lambda e: sum(w * self.value[(e, p)] for p, w in b.items()))

    def cue(self, axis: str, pole: str) -> None:
        if axis not in CUE_LIK or axis in self.known:       # what the partner said beats noisy cues
            return
        hit, miss = CUE_LIK[axis]
        lb, la = (hit, miss) if pole == AXES[axis][1] else (miss, hit)    # P(cue | B), P(cue | A)
        pb = self.p_b[axis]
        self.p_b[axis] = min(0.999, max(0.001, pb * lb / (pb * lb + (1 - pb) * la)))

    def feedback(self, fb: Dict[str, Any]) -> None:
        if fb.get("axis"):
            self.p_b[fb["axis"]] = 1.0 if fb["pole"] == AXES[fb["axis"]][1] else 0.0
            self.known.add(fb["axis"])


def _learner_job(arg):
    s, partner, seed, value, days, eps = arg
    ln = Learner(value)
    out = []
    for day in range(1, days + 1):
        viol = []
        for ep in range(eps):
            ego = ln.choose()
            r = play(s, partner, f"card:{ego}", seed * 1000 + day * 10 + ep)
            out.append({"day": day, "ep": ep, "ego": ego, "informed": ego == partner_name(partner),
                        "deliveries": r["deliveries"], "violations": r["violations"], "cues": r["cues"]})
            for axis, pole in r["cues"][:40]:      # at most 40 cues per episode
                ln.cue(axis, pole)
            viol += r["violation_list"]
        fb = day_feedback(viol)
        out[-1]["feedback"] = fb
        ln.feedback(fb)
    return out


# ---------------------------------------------------------------------- #
def paired(xs: List[float]) -> Dict[str, Optional[float]]:
    from .voi import paired_ci
    return paired_ci(xs)


def run(out: Path, calibrate: List[int], judge: List[int], episodes: int = 3, days: int = 5, lams=(5, 10, 20),
        workers: int = 1, s: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from multiprocessing import Pool
    from .voi import REACTIVE
    s = s or settings()
    partners = all_partners()
    names = [partner_name(p) for p in partners]
    egos = [f"card:{n}" for n in names] + list(REACTIVE)
    seeds = list(calibrate) + list(judge)
    jobs = [(s, p, e, sd * 1000 + k) for p in partners for e in egos for sd in seeds for k in range(episodes)]
    t0 = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(_job, jobs, chunksize=4)
    else:
        res = [_job(j) for j in jobs]
    got = {(partner_name(j[1]), j[2], j[3]): r for j, r in zip(jobs, res)}

    def per_seed(p, e, sd, lam, key=None):
        rs = [got[(p, e, sd * 1000 + k)] for k in range(episodes)]
        if key is None:
            return statistics.fmean(team(r, lam) for r in rs)
        return statistics.fmean(sum(r[key].values()) if isinstance(r[key], dict) else r[key] for r in rs)

    rep: Dict[str, Any] = {"settings": s, "calibrate": calibrate, "judge": judge, "episodes": episodes,
                           "lams": list(lams), "by_lam": {}, "events": {}, "seconds_crossover": time.time() - t0}
    for p in names:
        rep["events"][p] = {a: statistics.fmean(got[(p, f"card:{p}", sd * 1000 + k)]["events"].get(a, 0)
                                                for sd in seeds for k in range(episodes)) for a in AXES}
    for lam in lams:
        cal = lambda p, e: statistics.fmean(per_seed(p, e, sd, lam) for sd in calibrate)
        value = {(e[5:], p): cal(p, e) for p in names for e in egos if e.startswith("card:")}
        best_fixed = max(names, key=lambda e: statistics.fmean(value[(e, p)] for p in names))
        rows = {}
        for p, poles in zip(names, partners):
            inf = f"card:{p}"
            best_react = max(REACTIVE, key=lambda e: cal(p, e))
            d = lambda other: paired([per_seed(p, inf, sd, lam) - per_seed(p, other, sd, lam) for sd in judge])
            rows[p] = {"informed": statistics.fmean(per_seed(p, inf, sd, lam) for sd in judge),
                       "d_fixed": d(f"card:{best_fixed}"), "d_reactive": d(best_react), "best_reactive": best_react,
                       "d_axis": {a: d(f"card:{partner_name(flip(poles, [a]))}") for a in AXES},
                       "violations_informed": statistics.fmean(per_seed(p, inf, sd, lam, "violations") for sd in judge),
                       "violations_fixed": statistics.fmean(per_seed(p, f"card:{best_fixed}", sd, lam, "violations")
                                                            for sd in judge),
                       "expired_informed": statistics.fmean(per_seed(p, inf, sd, lam, "expired") for sd in judge)}
        rep["by_lam"][str(lam)] = {"best_fixed": best_fixed, "partners": rows, "value": {f"{e}|{p}": v for (e, p), v in value.items()}}
        # learner on the judge seeds, with this lam's value table
        ljobs = [(s, poles, sd, value, days, episodes) for poles in partners for sd in judge]
        if workers > 1:
            with Pool(workers) as pool:
                lres = pool.map(_learner_job, ljobs, chunksize=1)
        else:
            lres = [_learner_job(j) for j in ljobs]
        curves = []           # per (partner, seed): team score per day
        informed_share = defaultdict(list)
        for (s_, poles, sd, *_), eps in zip(ljobs, lres):
            row = []
            for day in range(1, days + 1):
                de = [x for x in eps if x["day"] == day]
                row.append(statistics.fmean(x["deliveries"] - lam * sum(x["violations"].values()) for x in de))
                informed_share[day] += [x["informed"] for x in de]
            curves.append({"partner": partner_name(poles), "seed": sd, "days": row,
                           "informed": rep["by_lam"][str(lam)]["partners"][partner_name(poles)]["informed"],
                           "feedback": [x.get("feedback") for x in eps if x.get("feedback")]})
        d51 = paired([c["days"][-1] - c["days"][0] for c in curves])
        gap1 = paired([c["informed"] - c["days"][0] for c in curves])
        rep["by_lam"][str(lam)]["learner"] = {
            "mean_by_day": [statistics.fmean(c["days"][d] for c in curves) for d in range(days)],
            "informed_mean": statistics.fmean(c["informed"] for c in curves),
            "fixed_mean": statistics.fmean(rows[p]["informed"] - rows[p]["d_fixed"]["mean"] for p in names),
            "day5_minus_day1": d51, "informed_minus_day1": gap1,
            "share_informed_by_day": [statistics.fmean(informed_share[d]) for d in range(1, days + 1)],
            "curves": curves}
        rep["by_lam"][str(lam)]["checks"] = checks(rep["by_lam"][str(lam)], names, partners)
    return rep


def checks(r: Dict[str, Any], names, partners) -> Dict[str, bool]:
    lo = lambda d: d["lo"] is not None and d["lo"] > 0
    rows = r["partners"]
    axis_ok = {}
    for a, (x, y) in AXES.items():
        pos = [lo(rows[n]["d_axis"][a]) for n in names]
        grp = {pole: [rows[n]["d_axis"][a]["mean"] for n, p in zip(names, partners) if p[a] == pole] for pole in (x, y)}
        axis_ok[a] = sum(pos) >= len(names) / 2 and all(statistics.fmean(v) > 0 for v in grp.values())
    ln = r["learner"]
    days = ln["mean_by_day"]
    return {"d_fixed>0 on >=6 of 8 partners": sum(lo(rows[n]["d_fixed"]) for n in names) >= 6,
            **{f"axis {a}: d>0 on half the partners, crossover": ok for a, ok in axis_ok.items()},
            "learning curve rises (day 5 - day 1 > 0)": lo(ln["day5_minus_day1"]),
            "day 5 at least halfway from day 1 to informed": days[-1] >= days[0] + 0.5 * (ln["informed_mean"] - days[0]),
            "not finished on day 1 (informed - day 1 > 0)": lo(ln["informed_minus_day1"])}


def fmt(rep: Dict[str, Any]) -> str:
    f = lambda d: "-" if d.get("mean") is None else (f"{d['mean']:+6.1f} [{d['lo']:+6.1f},{d['hi']:+6.1f}]"
                                                     if d.get("lo") is not None else f"{d['mean']:+6.1f}")
    s = rep["settings"]
    L = [f"Plan v5 V0: {s['layout']}, {s['menu']}, timers {s['deadlines']}, radius {s['view_radius']}, window "
         f"{s['window']}; calibration {rep['calibrate']}, judge {rep['judge']}, {rep['episodes']} episodes each",
         "events per episode (informed ego): " + "; ".join(
             f"{p}: " + ", ".join(f"{a} {v:.1f}" for a, v in ev.items()) for p, ev in list(rep["events"].items())[:2]) + " ..."]
    for lam, r in rep["by_lam"].items():
        L += ["", f"===== lam = {lam} (team score = deliveries - lam x violations); best_fixed = {r['best_fixed']} ====="]
        L.append(f"  {'partner':<34}{'informed':>9}{'viol inf/fixed':>15}  {'d_fixed':<24}{'d_reactive':<24}"
                 + "".join(f"{'d_' + a:<24}" for a in AXES))
        for p, x in r["partners"].items():
            L.append(f"  {p:<34}{x['informed']:9.1f}{x['violations_informed']:7.2f}/{x['violations_fixed']:<7.2f}  "
                     f"{f(x['d_fixed']):<24}{f(x['d_reactive']):<24}" + "".join(f"{f(x['d_axis'][a]):<24}" for a in AXES))
        ln = r["learner"]
        L.append("  learner, team score by day: " + "  ".join(f"d{i + 1} {v:.1f}" for i, v in enumerate(ln["mean_by_day"]))
                 + f"   (informed {ln['informed_mean']:.1f}, best_fixed {ln['fixed_mean']:.1f})")
        L.append("  share of episodes the learner played the informed card: "
                 + "  ".join(f"d{i + 1} {100 * v:.0f}%" for i, v in enumerate(ln["share_informed_by_day"])))
        L.append(f"  day 5 - day 1: {f(ln['day5_minus_day1'])}; informed - day 1: {f(ln['informed_minus_day1'])}")
        L += [f"    {'PASS' if v else 'fail'}  {k}" for k, v in r["checks"].items()]
        L.append(f"  V0 at lam {lam}: {'PASS' if all(r['checks'].values()) else 'FAIL'}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--eval-seeds", nargs="+", type=int, default=[4, 5, 6, 7])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--lams", nargs="+", type=float, default=[5, 10, 20])
    ap.add_argument("--slack", type=float, default=2.0)
    ap.add_argument("--urgent-steps", type=int, default=25)
    ap.add_argument("--expiry-penalty", type=float, default=20)
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    rep = run(args.out, args.seeds, args.eval_seeds, args.episodes, args.days, args.lams, args.workers, settings(args))
    text = fmt(rep)
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "v0.json").write_text(json.dumps(rep, indent=1, default=str))
    (args.out / "v0.txt").write_text(text)
    with open(args.out / "tuning_log.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": rep["settings"],
                             "checks": {lam: r["checks"] for lam, r in rep["by_lam"].items()}}) + "\n")


if __name__ == "__main__":
    main()
