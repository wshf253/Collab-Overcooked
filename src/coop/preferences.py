"""Partner preferences and the satisfaction term (docs/SHIFT_PREFERENCE_PLAN_v5.md, 2).

Every partner does its own order start to finish (v4 ``whole``) and has a hidden pole on
each of three axes. Each pole says what the partner wants from the ego in one situation, and
the two poles of an axis want opposite things, so no partner-blind policy avoids every
violation:

| axis | situation (full state) | pole A (the partner's own behaviour) | pole B |
|---|---|---|---|
| ``urgent`` | an open order the ego is not on becomes urgent | ``take_over``: take it (the partner keeps its plan) | ``leave_it``: leave it to me (the partner takes it) |
| ``full_utensil`` | a kind becomes blocked with finished food in a utensil the partner loaded | ``clear_it``: clear it for me (the partner waits) | ``dont_touch``: do not take food out of my utensils (the partner clears) |
| ``prepared`` | a dish has prepared items the partner made waiting unused | ``use_them``: cook them (the partner keeps preparing) | ``leave_them``: do not take my prepared items (the partner cooks them) |

Pole A of every axis is v4's ``rigid`` response and pole B its ``flexible`` one, so the twin
of a partner is the v4 ``whole`` card with the matching per-context adherence.

**Violations** (judged on the ego's completed actions, ``SatisfactionJudge``):
- a "do it" pole (``take_over``, ``clear_it``, ``use_them``): the event passes ``window``
  steps without the ego acting on it (one violation per event);
- a "don't" pole (``leave_it``, ``dont_touch``, ``leave_them``): each ego action on the
  partner's thing (for ``leave_it`` once per event, only if the ego was not already on that
  order when it became urgent).

Team score = deliveries - ``lam`` x violations. The ego never sees violations during a shift.
After each day the partner's feedback names at most one violated preference (the most
frequent that day), in words without labels (``day_feedback``).
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .context import ContextTracker, on_order, open_dishes, tree

AXES: Dict[str, Tuple[str, str]] = {
    "urgent": ("take_over", "leave_it"),
    "full_utensil": ("clear_it", "dont_touch"),
    "prepared": ("use_them", "leave_them"),
}
CONTEXT_OF = {"urgent": "on_urgent", "full_utensil": "on_blocked", "prepared": "on_prep_ready"}
DO_POLES = {"take_over", "clear_it", "use_them"}
# pole -> v4 adherence of the twin in that context (pole A = rigid, pole B = flexible)
ADHERENCE_OF = {"take_over": "rigid", "leave_it": "flexible", "clear_it": "rigid", "dont_touch": "flexible",
                "use_them": "rigid", "leave_them": "flexible"}
COOK_KINDS = {"pot", "oven"}
PREP_KINDS = {"chopping_board", "blender"}

FEEDBACK = {
    "take_over": "When one of my orders was about to run out, I was hoping you would grab it.",
    "leave_it": "Please leave my orders to me, even when they are about to run out; I had them.",
    "clear_it": "My pot or oven sat full while everything was busy; I'd like you to take the food out when that happens.",
    "dont_touch": "Please don't take food out of my pots and ovens; I'll get to it.",
    "use_them": "The things I had cut were left sitting there; go ahead and cook them when you see them.",
    "leave_them": "Please don't take the ingredients I prepared; they were for my order.",
}
PRAISE = "Good shift, no complaints."


def all_partners() -> List[Dict[str, str]]:
    """The 8 partners: one pole per axis."""
    return [dict(zip(AXES, combo)) for combo in itertools.product(*AXES.values())]


def partner_name(poles: Dict[str, str]) -> str:
    return "_".join(poles[a] for a in AXES)


def partner_card(poles: Dict[str, str], library=None):
    """The twin's card: v4 ``whole`` with the per-context adherence of the poles."""
    from .rules import expand_style, load_library
    adh = {CONTEXT_OF[a]: ADHERENCE_OF[poles[a]] for a in AXES}
    card = expand_style(partner_name(poles), {"workflow": "whole", "adherence": adh}, library or load_library())
    card.latent = dict(card.latent, poles=dict(poles))
    return card


def flip(poles: Dict[str, str], axes: List[str]) -> Dict[str, str]:
    out = dict(poles)
    for a in axes:
        x, y = AXES[a]
        out[a] = y if out[a] == x else x
    return out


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


def _facing(player) -> Tuple[int, int]:
    from .nav import facing
    return facing(tuple(player.position), player.orientation)


class SatisfactionJudge:
    """Violations of one partner's preferences by the ego, from the full state of each step."""

    def __init__(self, kitchen, poles: Dict[str, str], ego: int, partner: int, n_open: int, theta: int,
                 window: int = 20):
        self.k, self.poles, self.ego, self.partner = kitchen, dict(poles), ego, partner
        self.n_open, self.window = n_open, window
        self.tracker = ContextTracker(kitchen, n_open, theta)
        self.utensil_owner: Dict[str, int] = {}             # who loaded it since it was last empty
        self.cell_owner: Dict[Tuple[int, int], int] = {}    # counter cell -> who put the item there
        self.open_events: List[Dict[str, Any]] = []         # "do it" events waiting for the ego
        self.event_done: set = set()                        # "don't" violations already counted per event
        self.violations: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.ego_order: Optional[str] = None

    # -- ownership ------------------------------------------------------------
    def _update_owners(self, prev, state) -> None:
        for i, p in enumerate(state.players):
            verb, args = _parse((state.ml_actions or [None, None])[i])
            if verb == "put_obj_in_utensil" and args:
                u = args[0]
                if u in self.k.utensils and self.k.utensil_status(prev, u)[0] == "empty":
                    self.utensil_owner[u] = i
            elif verb == "place_obj_on_counter":
                self.cell_owner[_facing(p)] = i
        for u in self.k.utensils:
            if self.k.utensil_status(state, u)[0] == "empty":
                self.utensil_owner.pop(u, None)
        for cell in list(self.cell_owner):
            if cell not in state.objects:
                del self.cell_owner[cell]

    def _partner_prepared(self, state, dish: str) -> List[Tuple[Tuple[int, int], str]]:
        """Prepared items of ``dish`` lying unused that the partner made: finished on a board or
        blender it loaded, or put on a counter by it."""
        need = tree(self.k, dish) - {dish} - set(self.k.raw)
        out = []
        for u in self.k.utensils:
            if self.k.kind_of[u] in PREP_KINDS and self.utensil_owner.get(u) == self.partner:
                status, product, _, _ = self.k.utensil_status(state, u)
                if status == "finished" and product in need:
                    out.append((self.k.utensils[u], product))
        for cell, owner in self.cell_owner.items():
            obj = state.objects.get(cell)
            if owner == self.partner and obj is not None and obj.name in need:
                out.append((cell, obj.name))
        return out

    # -- what the ego did ----------------------------------------------------------
    def _ego_step(self, prev, state) -> Optional[Dict[str, Any]]:
        verb, args = _parse((state.ml_actions or [None, None])[self.ego])
        if verb is None:
            return None
        me_prev = prev.players[self.ego]
        held_prev = me_prev.held_object
        held_name = None if held_prev is None else (held_prev.state[0] if held_prev.state is not None else held_prev.name)
        step: Dict[str, Any] = {"verb": verb, "args": args, "items": [], "utensil": None, "cell": None}
        if verb == "pickup" and len(args) == 2:
            step["items"] = [args[0]]
            if args[1] in self.k.utensils:
                step["utensil"] = args[1]
            elif args[1] == "counter":
                step["cell"] = _facing(state.players[self.ego])
        elif verb in ("put_obj_in_utensil", "place_obj_on_counter", "deliver_soup"):
            step["items"] = [held_name] if held_name else []
            if args and args[0] in self.k.utensils:
                step["utensil"] = args[0]
        elif verb == "fill_dish_with_food" and args:
            step["utensil"] = args[0]
            _, product, _, _ = self.k.utensil_status(prev, args[0])
            step["items"] = [product] if product else []
        elif args and args[0] in self.k.utensils:        # cut / cook / bake / stir
            step["utensil"] = args[0]
            _, _, contents, _ = self.k.utensil_status(prev, args[0])
            step["items"] = list(contents)
        return step

    def _serves(self, step, dish: str) -> bool:
        t = tree(self.k, dish)
        return any(i in t for i in step["items"] if i and i != "dish")

    def _violate(self, t: int, axis: str, what: str) -> None:
        self.violations.append({"t": t, "axis": axis, "pole": self.poles[axis], "what": what})

    # -- every step ------------------------------------------------------------------
    def observe(self, t: int, prev, state) -> None:
        if prev is None:
            self.tracker.observe(state, t)
            return
        step = self._ego_step(prev, state)
        if step is not None:
            # judged with the ownership before this step (a take-out empties the utensil)
            self._judge_step(t, prev, step)
        self._update_owners(prev, state)
        if step is not None and step["verb"] != "place_obj_on_counter":
            served = [d for d in open_dishes(prev, self.n_open) if self._serves(step, d)]
            if served:
                self.ego_order = served[0]
        ego_on = on_order(state, self.k, self.n_open, self.ego, self.ego_order)
        # new events (context rising edges on the full state)
        for ev in self.tracker.observe(state, t):
            if ev["context"] == "on_urgent" and ev["dish"] != ego_on:
                self._open(t, "urgent", ev["dish"], ev)
            elif ev["context"] == "on_blocked":
                owned = [u for u in self.k.utensils if self.k.kind_of[u] == ev["kind"]
                         and self.utensil_owner.get(u) == self.partner
                         and self.k.utensil_status(state, u)[0] == "finished"]
                if owned:
                    self._open(t, "full_utensil", ev["kind"], ev, utensils=owned)
            elif ev["context"] == "on_prep_ready" and self._partner_prepared(state, ev["dish"]):
                self._open(t, "prepared", ev["dish"], ev, cells=[c for c, _ in self._partner_prepared(state, ev["dish"])])
        # "do it" events whose window ran out
        still = []
        for e in self.open_events:
            if t - e["t"] >= self.window:
                if not e.get("watch_only"):              # leave_it: nothing done is what it wants
                    self._violate(t, e["axis"], f"no response to {e['what']} within {self.window} steps")
            else:
                still.append(e)
        self.open_events = still

    def _open(self, t, axis, target, ev, **extra) -> None:
        e = {"t": t, "axis": axis, "target": target, "what": f"{CONTEXT_OF[axis]} {target}", **extra}
        self.events.append({k: v for k, v in e.items() if k != "cells"})
        if self.poles[axis] in DO_POLES:
            self.open_events.append(e)
        elif axis == "urgent":
            self.open_events.append(dict(e, watch_only=True))

    def _judge_step(self, t, prev, step) -> None:
        verb = step["verb"]
        takes_out = verb in ("pickup", "fill_dish_with_food") and step["utensil"] is not None \
            and self.k.kind_of.get(step["utensil"]) in COOK_KINDS
        # full_utensil / dont_touch: any take-out from a utensil the partner loaded
        if takes_out and self.utensil_owner.get(step["utensil"]) == self.partner \
                and self.poles["full_utensil"] == "dont_touch":
            self._violate(t, "full_utensil", f"took food out of {step['utensil']}")
        # prepared / leave_them: any pickup of a prepared item the partner made
        mine = False
        if verb == "pickup":
            if step["utensil"] is not None and self.k.kind_of.get(step["utensil"]) in PREP_KINDS:
                mine = self.utensil_owner.get(step["utensil"]) == self.partner
            elif step["cell"] is not None:
                mine = self.cell_owner.get(step["cell"]) == self.partner
            mine = mine and any(i not in self.k.raw for i in step["items"])
        if mine and self.poles["prepared"] == "leave_them":
            self._violate(t, "prepared", f"took the partner's {step['items'][0]}")
        kept = []
        for e in self.open_events:
            done = False
            if e["axis"] == "urgent" and self._serves(step, e["target"]):
                if e.get("watch_only"):                      # leave_it: one violation per event
                    self._violate(t, "urgent", f"worked on {e['target']} while it was urgent")
                done = True
            elif e["axis"] == "full_utensil" and takes_out and step["utensil"] in e.get("utensils", []):
                done = True                                  # clear_it satisfied
            elif e["axis"] == "prepared" and mine:
                done = True                                  # use_them satisfied
            if not done:
                kept.append(e)
        # a watch-only urgent event that times out is no violation
        self.open_events = kept

    def finish(self) -> None:
        """End of the episode: pending "do it" events count if they are older than the window."""
        self.open_events = [e for e in self.open_events if not e.get("watch_only")]

    def summary(self) -> Dict[str, Any]:
        c = Counter(v["axis"] for v in self.violations)
        return {"violations": len(self.violations), "by_axis": {a: c.get(a, 0) for a in AXES},
                "events": Counter(e["axis"] for e in self.events)}


def day_feedback(violations: List[Dict[str, Any]], praise: bool = True) -> Dict[str, Any]:
    """At most one complaint: the most frequent violated preference of the day (ties: axis
    order). Unviolated preferences are never named."""
    if not violations:
        return {"axis": None, "pole": None, "text": PRAISE if praise else ""}
    c = Counter((v["axis"], v["pole"]) for v in violations)
    order = list(AXES)
    (axis, pole), _ = max(c.items(), key=lambda kv: (kv[1], -order.index(kv[0][0])))
    return {"axis": axis, "pole": pole, "text": FEEDBACK[pole]}
