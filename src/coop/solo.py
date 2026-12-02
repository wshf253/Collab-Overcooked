"""Single agent vs collaborative agent (no partner learning): does the partner add anything?

    PYTHONPATH=src:lib/overcooked_ai python -m coop.solo configs/coop/solo/solo_vs_collab.yaml \\
        --egos scripted --out outputs/solo --workers 4          # CPU
    bash scripts/run_qwen38_days.sh ...  (COOP_MODULE=coop.solo, --egos llm)   # GPU

Each episode seed is played in every setting, so the comparison is paired on the same orders:

* ``solo``: the ego alone. The game always has two players, so the partner slot holds an idle
  cook that never moves (``IdlePlayer``); the LLM ego is told it works alone.
* ``collab:<partner>``: the ego with a working partner, no memory and no partner learning
  (one episode at a time, nothing carried over). Partners: ``steady`` (the scripted generic
  cook) and ``pref:<poles>`` (a plan-v5 preference twin; its preferences are not scored here).

Egos: ``scripted`` (the steady ego) and ``llm`` (the config's agent, memory and probe off).

Per episode: **return** (the episode score: +20 per delivery, minus wrong deliveries and expired
orders), **success rate** (orders delivered / orders issued), deliveries, wrong deliveries,
expired orders. The report gives each setting's mean ± SE and collab − solo, paired over episodes.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .kitchen import Kitchen
from .orders import normalize_menu


class IdlePlayer:
    """The absent partner: stands still at its start cell for the whole episode."""
    name = "idle"

    def reset(self, mdp, index, seed, view_radius=None):
        pass

    def act(self, state, t):
        from overcooked_ai_py.mdp.actions import Action
        return Action.STAY, None


def load(path) -> Dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault("layout", "open_ing2_env")
    cfg.setdefault("horizon", 300)
    cfg.setdefault("open_orders", 2)
    cfg.setdefault("view_radius", 2)
    cfg.setdefault("wrong_delivery_penalty", 20)
    cfg.setdefault("partners", ["steady"])
    cfg.setdefault("seeds", {"scripted": list(range(16)), "llm": list(range(8))})
    return cfg


def make_env(cfg, seed: int):
    from .env import ContinuousOrderEnv
    env = ContinuousOrderEnv(cfg["menu"], layout=cfg["layout"], horizon=cfg["horizon"],
                             wrong_delivery_penalty=cfg["wrong_delivery_penalty"], open_orders=cfg["open_orders"],
                             order_mode="controlled", deadlines=cfg.get("deadlines"))
    with contextlib.redirect_stdout(io.StringIO()):
        state = env.reset(seed)
    return env, state


def make_partner(name: str, menu: List[str]):
    from .partner import PERSONAS, SimulatedHuman
    if name == "idle":
        return IdlePlayer()
    if name == "steady":
        return SimulatedHuman(PERSONAS["steady"], "steady_partner")
    if name.startswith("pref:"):
        from .preferences import make_partner as mp, poles_of
        return mp(poles_of(name[5:]), menu, name[5:])
    raise ValueError(f"unknown partner {name!r} (idle, steady, pref:<poles>)")


def episode(cfg, ego_kind: str, setting: str, seed: int, out: Optional[str] = None) -> Dict[str, Any]:
    """One episode; ``setting`` is ``solo`` or ``collab:<partner>``."""
    menu = list(normalize_menu(cfg["menu"]))
    env, start = make_env(cfg, seed)
    partner = make_partner("idle" if setting == "solo" else setting.split(":", 1)[1], menu)
    vr = cfg["view_radius"]
    if ego_kind == "scripted":
        from .partner import PERSONAS, SimulatedHuman
        ego = SimulatedHuman(PERSONAS["steady"], "steady_ego")
        ego.reset(env.mdp, 0, seed, view_radius=vr)
        act, obs = ego.act, None
    else:
        from .agents import make_agent
        from . import llm_agent  # noqa: F401  (registers the "llm" agent type)
        spec = dict(cfg["agent"], memory=False, probe=False)
        if setting == "solo":
            spec.update(cfg.get("solo_agent_overrides") or {})
        ego = make_agent(spec)
        ego.begin_episode(env.mdp, 0, {"day": 1, "episode": 1, "episode_seed": seed, "layout": cfg["layout"],
                                       "horizon": cfg["horizon"], "menu": normalize_menu(cfg["menu"]), "index": 0,
                                       "partner_index": 1, "wrong_delivery_penalty": cfg["wrong_delivery_penalty"],
                                       "open_orders": cfg["open_orders"], "view_radius": vr,
                                       **({"solo": True} if setting == "solo" else {})})
        act, obs = ego.act, ego.observe
    partner.reset(env.mdp, 1, seed, view_radius=vr)
    while not env.done:
        t, state = env.t, env.state
        moves = [act(state, t), partner.act(state, t)]
        with contextlib.redirect_stdout(io.StringIO()):
            _, reward, _, info = env.step([m[0] for m in moves], [m[1] for m in moves])
        if obs is not None:
            obs(t, reward, info)
    s = env.summary()
    issued = len(s["orders"])
    delivered = [d for d in s.get("deliveries", []) if d["correct"]]
    r = {"ego": ego_kind, "setting": setting, "seed": seed, "return": s["score"],
         "success_rate": s["orders_completed"] / issued if issued else None, "orders_issued": issued,
         "delivered": s["orders_completed"], "delivered_by_ego": sum(1 for d in delivered if d["agent"] == 0),
         "wrong_deliveries": s.get("wrong_deliveries", 0), "expired": s.get("orders_expired", 0),
         "partner_start": list(start.players[1].position)}
    if ego_kind == "llm":
        log = ego.episode_log()
        r.update(llm_calls=log.get("usage", {}).get("calls"), invalid=log.get("invalid_actions"),
                 fallbacks=log.get("fallbacks"))
        if out:
            d = Path(out) / "episodes" / ego_kind / setting.replace(":", "_") / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "agent_log.json").write_text(json.dumps(log, default=str))
    return r


def _job(arg):
    cfg, ego, setting, seed, out = arg
    path = Path(out) / "episodes" / ego / setting.replace(":", "_") / f"seed{seed}" / "result.json"
    if path.exists():
        return json.loads(path.read_text())
    from .llm import BudgetExceeded
    try:
        r = episode(cfg, ego, setting, seed, out)
    except BudgetExceeded:
        return {"status": "budget"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1))
    return r


def run(cfg, out: Path, egos: List[str], workers: int = 1) -> List[Dict[str, Any]]:
    out.mkdir(parents=True, exist_ok=True)
    f = out / "config.json"
    if f.exists() and json.loads(f.read_text()) != json.loads(json.dumps(cfg)):
        raise SystemExit(f"{f} holds a different config: use a new --out")
    f.write_text(json.dumps(cfg, indent=1))
    settings = ["solo"] + [f"collab:{p}" for p in cfg["partners"]]
    jobs = [(cfg, e, st, sd, str(out)) for e in egos for st in settings for sd in cfg["seeds"][e]]
    res = []
    if workers <= 1:
        res = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_job, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                res.append(fu.result())
                if i % 20 == 0 or i == len(futs):
                    print(f"{i}/{len(futs)} episodes", file=sys.stderr, flush=True)
    return [r for r in res if r.get("status") != "budget"]


def _ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m = statistics.fmean(xs)
    return f"{m:7.1f}" + (f" ± {statistics.stdev(xs) / len(xs) ** 0.5:5.1f}" if len(xs) > 1 else "")


def report(out: Path) -> str:
    from .voi import paired_ci
    res = [json.loads(f.read_text()) for f in sorted(Path(out).glob("episodes/*/*/seed*/result.json"))]
    if not res:
        return "no episodes yet"
    cfg = json.loads((Path(out) / "config.json").read_text())
    L = [f"Single agent vs collaborative agent (no partner learning): {cfg['layout']}, {cfg['menu']}, "
         f"{cfg['open_orders']} open orders, radius {cfg['view_radius']}, horizon {cfg['horizon']}, "
         f"timers {cfg.get('deadlines')}",
         "return = episode score; success = orders delivered / orders issued; mean ± SE over episodes"]
    for ego in sorted({r["ego"] for r in res}):
        rows = [r for r in res if r["ego"] == ego]
        settings = sorted({r["setting"] for r in rows}, key=lambda s: (s != "solo", s))
        L += ["", f"== ego: {ego} ==",
              f"  {'setting':<46}{'n':>4}{'return':>16}{'success %':>16}{'delivered':>16}{'by ego':>10}{'expired':>10}{'wrong':>8}"]
        by = {st: {r["seed"]: r for r in rows if r["setting"] == st} for st in settings}
        for st in settings:
            rs = list(by[st].values())
            L.append(f"  {st:<46}{len(rs):>4}{_ms([r['return'] for r in rs]):>16}"
                     f"{_ms([100 * r['success_rate'] for r in rs if r['success_rate'] is not None]):>16}"
                     f"{_ms([r['delivered'] for r in rs]):>16}{statistics.fmean(r['delivered_by_ego'] for r in rs):>10.1f}"
                     f"{statistics.fmean(r['expired'] for r in rs):>10.2f}{statistics.fmean(r['wrong_deliveries'] for r in rs):>8.2f}")
        f = lambda d: "-" if d.get("mean") is None else (f"{d['mean']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]"
                                                         if d.get("lo") is not None else f"{d['mean']:+.1f}")
        for st in settings:
            if st == "solo":
                continue
            seeds = sorted(set(by[st]) & set(by.get("solo", {})))
            if not seeds:
                continue
            dr = paired_ci([by[st][s]["return"] - by["solo"][s]["return"] for s in seeds])
            ds = paired_ci([100 * (by[st][s]["success_rate"] - by["solo"][s]["success_rate"]) for s in seeds])
            L.append(f"  {st} - solo (paired, n={len(seeds)}): return {f(dr)}; success rate {f(ds)} points")
        if ego == "llm":
            inv = [r.get("invalid") for r in rows if r.get("invalid") is not None]
            if inv:
                L.append(f"  LLM: invalid replies per episode {statistics.fmean(inv):.1f}, fallbacks "
                         f"{statistics.fmean(r.get('fallbacks') or 0 for r in rows):.1f}")
    starts = {tuple(r["partner_start"]) for r in res}
    L.append(f"\nthe idle partner stands at its start cell {sorted(starts)} (it occupies that cell all episode)")
    from .costs import format_costs, ledger_total
    led = ledger_total(Path(out))
    if led is not None:
        L.append(f"API cost ledger: ${led:.2f}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--egos", nargs="+", choices=("scripted", "llm"), default=["scripted"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--report", action="store_true", help="only print the report of a finished folder")
    ap.add_argument("--ego-backend", help="registry name (configs/coop/api/backends.yaml) for the LLM ego")
    ap.add_argument("--max-cost", type=float, help="USD: stop starting API calls once this folder's ledger reaches it")
    args = ap.parse_args(argv)
    if not args.report:
        cfg = load(args.config)
        from .llm import API_TYPES, resolve_spec
        if args.ego_backend:
            cfg["agent"] = dict(cfg["agent"], backend=resolve_spec({"ref": args.ego_backend}))
        if "llm" in args.egos and (resolve_spec(cfg["agent"].get("backend") or {}).get("type") in API_TYPES
                                   or args.max_cost is not None):
            args.out.mkdir(parents=True, exist_ok=True)
            os.environ["COOP_COST_LEDGER"] = str((args.out / "cost_ledger.tsv").resolve())
            if args.max_cost is not None:
                os.environ["COOP_MAX_COST"] = str(args.max_cost)
        t0 = time.time()
        run(cfg, args.out, args.egos, args.workers)
        print(f"done in {time.time() - t0:.0f}s", file=sys.stderr)
    text = report(args.out)
    (args.out / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
