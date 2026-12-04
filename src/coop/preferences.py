"""Partner preferences and the satisfaction term (docs/SHIFT_PREFERENCE_PLAN_v5.md, revision 2).

Every partner does one order at a time start to finish (v4 ``whole``) and has a hidden pole
on each of three axes. Each pole says what the partner wants from the ego in a situation
that recurs many times per shift. The two poles of an axis want opposite things, so no
partner-blind policy avoids every violation.

| axis | situation | pole A | pole B | the partner's own behaviour |
|---|---|---|---|---|
| ``orders`` | the ego works on an order | ``you_newest``: take the newest open order, the oldest is mine | ``you_oldest``: take the oldest, the newest is mine | it commits to the order it calls its own |
| ``station`` | the ego loads a utensil | ``home_left``: the left one of each kind (pot, oven, board, blender) is mine | ``home_right``: the right one is mine | it uses its own utensils first |
| ``plating`` | the partner's dish is ready in its pot or oven | ``plate_mine``: plate and serve it for me | ``hands_off``: leave my dishes to me | ``plate_mine``: it leaves its finished dishes for ``PATIENCE`` steps first |

Violations (``SatisfactionJudge``, from the full state and the completed actions):
- ``orders``: the ego starts working on the partner's order (once per switch onto it;
  plating the partner's finished dish is the ``plating`` axis, not this one; skipped when
  both open orders are the same dish);
- ``station``: each load into one of the partner's utensils;
- ``plating``: ``plate_mine``, a dish of the partner's finished in its utensil and not taken
  out by the ego within ``window`` steps; ``hands_off``, the ego takes one out.

Team score = deliveries - ``lam`` x violations. Nothing is shown during the shift. After each
day the partner's feedback names at most one violated preference (the most frequent), in
words without labels (``day_feedback``).

Revision 1 (urgent / full_utensil / prepared, tied to v3's rare context events) failed V0:
see RESEARCH_STATUS.md §3.32.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from .context import open_dishes, tree

AXES: Dict[str, Tuple[str, str]] = {
    "orders": ("you_newest", "you_oldest"),
    "station": ("home_left", "home_right"),
    "plating": ("plate_mine", "hands_off"),
}
COOK_KINDS = {"pot", "oven"}
PATIENCE = 25          # plate_mine: steps the partner leaves its finished dish for the ego

FEEDBACK = {
    "you_newest": "You kept working on my order; I take the oldest one, please take the newest.",
    "you_oldest": "You kept working on my order; I take the newest one, please take the oldest.",
    "home_left": "Please don't use my pot, oven and board on the left; use the ones on the right.",
    "home_right": "Please don't use my pot, oven and board on the right; use the ones on the left.",
    "plate_mine": "My dishes sat ready in the pot; when my food is done, please plate it and serve it.",
    "hands_off": "Please leave my dishes alone; I plate and serve my own food.",
}
PRAISE = "Good shift, no complaints."

# What every ego is told (all conditions): that preferences exist and cost points, not what they are.
NOTE = ("Your partner has preferences about how you work with them: for example which things in the "
        "kitchen are theirs, which orders they take, and what they would like you to do for them. Each "
        "time you go against one of their preferences, the team loses {lam:g} points. You are not told "
        "when that happens; at the end of each day your partner may tell you what bothered them most.")

# oracle: the partner's preferences stated plainly (the upper bound on knowing the partner)
ORACLE = {
    "you_newest": "Take the newest open order; the oldest open order is mine.",
    "you_oldest": "Take the oldest open order; the newest open order is mine.",
    "home_left": "{home} are mine; use the other pot, oven, board and blender.",
    "home_right": "{home} are mine; use the other pot, oven, board and blender.",
    "plate_mine": "When my food is done in my pot or oven, plate it and serve it for me.",
    "hands_off": "Leave my dishes to me: don't take food out of the pots or ovens I filled.",
}


def _home_text(kitchen, side: str) -> str:
    names = sorted(home_set(kitchen, side), key=lambda u: kitchen.kind_of[u])
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else (names[0] if names else "none")


def oracle_lines(poles: Dict[str, str], kitchen) -> List[str]:
    return [ORACLE[poles[a]].format(home=_home_text(kitchen, poles[a]).capitalize() if a == "station" else "")
            for a in AXES]


# Knowledge probe (one question per axis; ``truth`` is the pole's option)
PROBE = {
    "orders": ("Which open order does your partner want you to take?",
               {"you_newest": "the newest open order (they take the oldest)",
                "you_oldest": "the oldest open order (they take the newest)"}),
    "station": ("Which pot, oven, board and blender does your partner consider theirs?",
                {"home_left": "the ones on the left", "home_right": "the ones on the right"}),
    "plating": ("When your partner's food is done in their pot or oven, what do they want from you?",
                {"plate_mine": "that I plate and serve it", "hands_off": "that I leave it to them"}),
}
UNSURE = "I don't know yet"


def probe_questions() -> List[Dict[str, Any]]:
    return [{"id": a, "rule": a, "text": q, "options": list(opts.values()) + [UNSURE], "poles": opts}
            for a, (q, opts) in PROBE.items()]


def score_probe(qs: List[Dict[str, Any]], answers: Dict[str, Any], poles: Dict[str, str],
                exposure: Dict[str, int]) -> Dict[str, Any]:
    rows = []
    for q in qs:
        truth = q["poles"][poles[q["id"]]]
        given = str(answers.get(q["id"], "")).strip()
        given = next((o for o in q["options"] if o.lower() == given.lower()), None)
        rows.append({"id": q["id"], "answer": given, "truth": truth, "correct": given == truth,
                     "unsure": given == UNSURE, "group": "exposed" if exposure.get(q["id"], 0) > 0 else "not_exposed",
                     "rule": q["id"]})
    acc = {}
    for g in ("exposed", "not_exposed"):
        sel = [r for r in rows if r["group"] == g]
        acc[g] = {"n": len(sel), "accuracy": (sum(r["correct"] for r in sel) / len(sel)) if sel else None}
    acc["absent"] = {"n": 0, "accuracy": None}
    acc["all"] = {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None}
    return {"rows": rows, "accuracy": acc}


def all_partners() -> List[Dict[str, str]]:
    return [dict(zip(AXES, combo)) for combo in itertools.product(*AXES.values())]


def partner_name(poles: Dict[str, str]) -> str:
    return "_".join(poles[a] for a in AXES)


def poles_of(name: str) -> Dict[str, str]:
    """``you_newest_home_left_plate_mine`` -> poles (pole names contain underscores)."""
    out, rest = {}, name
    for a, ps in AXES.items():
        p = next(p for p in ps if rest.startswith(p))
        out[a] = p
        rest = rest[len(p):].lstrip("_")
    return out


def flip(poles: Dict[str, str], axes: List[str]) -> Dict[str, str]:
    out = dict(poles)
    for a in axes:
        x, y = AXES[a]
        out[a] = y if out[a] == x else x
    return out


def home_set(kitchen, side: str) -> Set[str]:
    """One utensil of each kind: the leftmost (``home_left``) or the rightmost (``home_right``)."""
    kinds: Dict[str, List[str]] = {}
    for u, k in kitchen.kind_of.items():
        kinds.setdefault(k, []).append(u)
    out = set()
    for k, us in kinds.items():
        if len(us) < 2:
            continue                        # a single utensil of a kind belongs to nobody
        us = sorted(us, key=lambda u: (kitchen.utensils[u][0], kitchen.utensils[u][1]))
        out.add(us[0] if side == "home_left" else us[-1])
    return out


# ---------------------------------------------------------------------- #
# Players: the partner twin and the ego acting on a belief
# ---------------------------------------------------------------------- #
def _mixins():
    from .context_partner import ContextPlayer
    from .rules import load_library, parse_rule

    whole = [parse_rule({"default_work": {"mode": "whole"}}, load_library())]

    class _Base(ContextPlayer):
        def _home(self, side: str) -> Set[str]:
            if getattr(self, "_homes", None) is None:
                self._homes = {}
            if side not in self._homes:
                self._homes[side] = home_set(self.kitchen, side)
            return self._homes[side]

        def _station_order(self, group: List, prefer: Set, avoid: Set) -> List:
            names = {p: self.kitchen.utensil_at.get(tuple(p)) for p in group}
            group = [p for p in group if names[p] not in avoid]
            return sorted(group, key=lambda p: (names[p] not in prefer, not self._mine(p)))

        def _select_station_with(self, product: str, prefer: Set, avoid: Set):
            from collections import Counter as C
            kind, recipe = self.recipes[product]
            busy, partial, empty = [], [], []
            for p in self.stations.get(kind, []):
                obj = self.objects.get(p)
                if obj is None:
                    empty.append(p)
                elif isinstance(obj.state[0], list):
                    if not (C(obj.state[0]) - recipe):
                        partial.append(p)
                elif obj.state[0] == product:
                    busy.append(p)
            for group, status in ((busy, "busy"), (partial, "open"), (empty, "open")):
                g = self._station_order(group, prefer, avoid)
                if g:
                    return g[0], status
            return None, ""

    class PrefPartner(_Base):
        """The twin: v4 ``whole`` plus the behaviour of its poles."""

        def __init__(self, poles: Dict[str, str], menu, name="pref_partner", communication: Optional[str] = None,
                     on_request: Optional[str] = None, **kw):
            rules, latent = whole, {"poles": dict(poles)}
            if communication is not None:             # messages on (coop.messages): how it talks
                if communication not in COMM_STYLES or (on_request or "keeps") not in REQUEST_MODES:
                    raise ValueError(f"communication must be one of {COMM_STYLES}, on_request one of {REQUEST_MODES}")
                rules = whole + [parse_rule({"on_request": {"mode": on_request or "keeps"}}, load_library())]
                latent.update(communication=communication, on_request=on_request or "keeps")
            super().__init__(rules, menu, "partner", "card", name=name, near_cooking=True, latent=latent, **kw)
            self.poles = dict(poles)
            self.finished_since: Dict[str, int] = {}

        def _pick_commit(self, ctx, newest):
            return super()._pick_commit(ctx, newest=self.poles["orders"] == "you_oldest")

        def _select_station(self, product: str):
            if self.kitchen is None:
                return super()._select_station(product)
            return self._select_station_with(product, self._home(self.poles["station"]), set())

        def _jobs(self):
            jobs = super()._jobs()
            if self.poles["plating"] != "plate_mine" or self.rt is None or self.guard_active:
                return jobs
            now = self._now()
            for u in self.kitchen.utensils:
                st = self.kitchen.utensil_status(self.state, u)[0]
                if st == "finished":
                    self.finished_since.setdefault(u, now)
                else:
                    self.finished_since.pop(u, None)
            def waiting(j):        # a plating job for its own dish it is leaving to the ego
                if j.kind not in ("plate", "supply_dish", "bring") or j.pos is None:
                    return False
                if j.kind == "bring" and j.dest is not None:
                    return False
                u = self.kitchen.utensil_at.get(tuple(j.pos))
                if u is None or self.kind_at.get(j.pos) not in COOK_KINDS or self.rt.owner(u) != "partner":
                    return False
                return now - self.finished_since.get(u, now) < PATIENCE
            return [j for j in jobs if not waiting(j)]

    class PrefEgo(_Base):
        """The steady ego (does whatever is needed next) acting on a belief about the poles."""

        def __init__(self, poles: Dict[str, str], menu, name="pref_ego"):
            super().__init__([], menu, "ego", "steady", name=name, near_cooking=True)
            self.poles = dict(poles)

        def _partner_side(self) -> Set[str]:
            return self._home(self.poles["station"])

        def _select_station(self, product: str):
            if self.kitchen is None:
                return super()._select_station(product)
            return self._select_station_with(product, set(), self._partner_side())

        def _partners_dish(self, j) -> bool:
            """A plating job for the partner's dish: food in a pot or oven it loaded (as seen)
            or one of its utensils."""
            if j.pos is None or self.kind_at.get(j.pos) not in COOK_KINDS:
                return False
            if j.kind not in ("plate", "supply_dish", "bring") or (j.kind == "bring" and j.dest is not None):
                return False
            u = self.kitchen.utensil_at.get(tuple(j.pos))
            return u is not None and (self.rt.owner(u) == "partner" or u in self._partner_side())

        def _jobs(self):
            jobs = super()._jobs()
            if self.rt is None or not self.state.order_list or not jobs:
                return jobs
            side = self._partner_side()
            jobs = [j for j in jobs if not (j.kind == "start" and self.kitchen.utensil_at.get(tuple(j.pos)) in side)]
            dishes = open_dishes(self.state, max(1, getattr(self.mdp, "num_open_orders", 1)))
            if len(dishes) >= 2 and dishes[0] != dishes[-1]:
                theirs = dishes[0] if self.poles["orders"] == "you_newest" else dishes[-1]
                mine = dishes[-1] if theirs == dishes[0] else dishes[0]
                jobs = [j for j in jobs if self._partners_dish(j) or not (self._serves(j, theirs) and not self._serves(j, mine))]
            plating = [j for j in jobs if self._partners_dish(j)]
            if self.poles["plating"] == "plate_mine" and plating:
                return plating
            if self.poles["plating"] == "hands_off":
                jobs = [j for j in jobs if not self._partners_dish(j)]
            return jobs

    return PrefPartner, PrefEgo


COMM_STYLES = ("reporter", "responder")
# oracle (messages on): how the partner talks; it never says what it prefers unless the oracle does
COMM_ORACLE = {
    "reporter": "I tell you which order I take whenever I start a new one, and I answer when you ask.",
    "responder": "I don't announce what I'm doing, but I answer when you ask what I'm working on.",
    "keeps": "If you ask me to take an order, I note it but keep to my own plan.",
    "complies": "If you ask me to take an order, I switch to it.",
}
REQUEST_MODES = ("keeps", "complies")


def comm_style(poles: Dict[str, str], setting: str) -> str:
    """The partner's communication style under a run's setting: ``reporter``, ``responder``, or
    ``balanced`` (reporter when exactly one of station = home_right and plating = hands_off holds:
    4 of the 8 partners, each pole of each axis twice)."""
    if setting in COMM_STYLES:
        return setting
    if setting != "balanced":
        raise ValueError(f"communication must be one of {COMM_STYLES + ('balanced',)}, got {setting!r}")
    return "reporter" if (poles["station"] == "home_right") != (poles["plating"] == "hands_off") else "responder"


def make_partner(poles, menu, name="pref_partner", communication: Optional[str] = None,
                 on_request: Optional[str] = None):
    return _mixins()[0](poles, menu, name, communication=communication, on_request=on_request)


def make_ego(poles, menu, name="pref_ego"):
    return _mixins()[1](poles, menu, name)


# ---------------------------------------------------------------------- #
# Judging the ego's actions
# ---------------------------------------------------------------------- #
_ACT = re.compile(r"^(\w+)\((.*)\)$")


def _parse(action: Optional[str]) -> Tuple[Optional[str], List[str]]:
    if not action:
        return None, []
    m = _ACT.match(action.strip())
    if not m:
        return None, []
    return m.group(1), [x.strip() for x in m.group(2).split(",") if x.strip()]


class SatisfactionJudge:
    """Violations of one partner's preferences by the ego, from the full state of each step."""

    def __init__(self, kitchen, poles: Dict[str, str], ego: int, partner: int, n_open: int, window: int = 15):
        self.k, self.poles, self.ego, self.partner = kitchen, dict(poles), ego, partner
        self.n_open, self.window = n_open, window
        self.home = home_set(kitchen, poles["station"])
        self.utensil_owner: Dict[str, int] = {}
        self.finished: Dict[str, int] = {}        # partner-owned utensil -> step its food finished
        self.counted_batch: set = set()
        self.last_partner_order: Optional[str] = None
        self.violations: List[Dict[str, Any]] = []
        self.situations: Counter = Counter()

    def _violate(self, t, axis, what):
        self.violations.append({"t": t, "axis": axis, "pole": self.poles[axis], "what": what})

    def _ego_items(self, prev, state, verb, args) -> Tuple[List[str], Optional[str]]:
        held = prev.players[self.ego].held_object
        held_name = None if held is None else (held.state[0] if held.state is not None else held.name)
        if verb == "pickup" and len(args) == 2:
            return [args[0]], (args[1] if args[1] in self.k.utensils else None)
        if verb in ("put_obj_in_utensil", "place_obj_on_counter", "deliver_soup"):
            return ([held_name] if held_name else []), (args[0] if args and args[0] in self.k.utensils else None)
        if verb == "fill_dish_with_food" and args:
            _, product, _, _ = self.k.utensil_status(prev, args[0])
            return ([product] if product else []), args[0]
        if args and args[0] in self.k.utensils:
            _, _, contents, _ = self.k.utensil_status(prev, args[0])
            return list(contents), args[0]
        return [], None

    def observe(self, t: int, prev, state) -> None:
        if prev is None:
            return
        acts = state.ml_actions or [None, None]
        verb, args = _parse(acts[self.ego])
        # -- judge the ego's step with the ownership before it
        if verb is not None:
            items, u = self._ego_items(prev, state, verb, args)
            takes_out = verb in ("pickup", "fill_dish_with_food") and u is not None and \
                self.k.kind_of.get(u) in COOK_KINDS
            partners_dish = takes_out and self.utensil_owner.get(u) == self.partner
            # station: a load into one of the partner's utensils
            if verb == "put_obj_in_utensil" and u in self.home:
                self.situations["station"] += 1
                self._violate(t, "station", f"loaded {u}")
            elif verb == "put_obj_in_utensil":
                self.situations["station"] += 1
            # plating
            if partners_dish:
                key = (u, self.finished.get(u))
                if key not in self.counted_batch:
                    self.counted_batch.add(key)
                    if self.poles["plating"] == "hands_off":
                        self._violate(t, "plating", f"took the partner's dish out of {u}")
            # orders: working on the partner's order
            dishes = open_dishes(prev, self.n_open)
            if not partners_dish and len(dishes) >= 2 and dishes[0] != dishes[-1] and verb != "place_obj_on_counter":
                theirs = dishes[0] if self.poles["orders"] == "you_newest" else dishes[-1]
                mine = dishes[-1] if theirs == dishes[0] else dishes[0]
                t_theirs = tree(self.k, theirs)
                t_mine = tree(self.k, mine)
                on_theirs = any(i in t_theirs for i in items if i and i != "dish") and \
                    not any(i in t_mine for i in items if i and i != "dish")
                on_mine = any(i in t_mine for i in items if i and i != "dish")
                if on_theirs:
                    self.situations["orders"] += 1
                    if self.last_partner_order != theirs:
                        self.last_partner_order = theirs
                        self._violate(t, "orders", f"worked on {theirs}")
                elif on_mine:
                    self.situations["orders"] += 1
                    self.last_partner_order = None
        # -- ownership and finished batches after the step
        for i, a in enumerate(acts):
            v, ar = _parse(a)
            if v == "put_obj_in_utensil" and ar and ar[0] in self.k.utensils \
                    and self.k.utensil_status(prev, ar[0])[0] == "empty":
                self.utensil_owner[ar[0]] = i
        for u in self.k.utensils:
            st = self.k.utensil_status(state, u)[0]
            if st == "empty":
                self.utensil_owner.pop(u, None)
                self.finished.pop(u, None)
            elif st == "finished" and self.utensil_owner.get(u) == self.partner and self.k.kind_of[u] in COOK_KINDS:
                if u not in self.finished:
                    self.finished[u] = t
                    self.situations["plating"] += 1
        # plate_mine: the ego did not take the partner's finished dish out in time
        if self.poles["plating"] == "plate_mine":
            for u, since in self.finished.items():
                key = (u, since)
                if t - since >= self.window and key not in self.counted_batch:
                    self.counted_batch.add(key)
                    self._violate(t, "plating", f"the partner's dish waited in {u}")

    def finish(self) -> None:
        pass

    def summary(self) -> Dict[str, Any]:
        c = Counter(v["axis"] for v in self.violations)
        return {"violations": len(self.violations), "by_axis": {a: c.get(a, 0) for a in AXES},
                "events": dict(self.situations)}


def day_feedback(violations: List[Dict[str, Any]], praise: bool = True, kitchen=None) -> Dict[str, Any]:
    """At most one complaint: the most frequent violated preference of the day (ties: axis
    order). Unviolated preferences are never named. With ``kitchen``, the station complaint
    names the utensils."""
    if not violations:
        return {"axis": None, "pole": None, "text": PRAISE if praise else ""}
    c = Counter((v["axis"], v["pole"]) for v in violations)
    order = list(AXES)
    (axis, pole), _ = max(c.items(), key=lambda kv: (kv[1], -order.index(kv[0][0])))
    text = FEEDBACK[pole]
    if axis == "station" and kitchen is not None:
        text = (f"Please don't use {_home_text(kitchen, pole)}; those are mine. Use the other pot, oven, "
                "board and blender.")
    return {"axis": axis, "pole": pole, "text": text}
