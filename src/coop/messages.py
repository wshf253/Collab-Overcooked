"""The in-episode message channel (docs/COMM_PARTNER_PLAN_v5.md, 4).

Structured messages between the ego and the partner:

* ego: ``query_intent`` (what are you doing / doing next), ``request`` (take order X / do job X),
  ``declare`` (I will do X), ``query_habit`` (only with ``habit_questions``; off by default);
* partner: ``answer``, ``report``, ``ack``.

Rules:
* **cost:** sending occupies the sender for ``msg_cost`` steps (it stands still); the default is
  1: one message is one action (one step);
* **delivery:** at the recipient's next decision (``receive``), not at once;
* **budget:** at most ``budget`` ego messages per episode (``None`` = unlimited); messages over
  it are rejected and logged; the partner has no budget;
* **log:** every message with step, sender, type, slot, text, delivery step and, for the
  ego's queries, whether their answer was already exposed (the partner in view, or a fresh
  report or answer).

A message's ``slot`` is a small dict, e.g. ``{"order": "baked_carrot_soup"}`` or
``{"job": {...}}``. The scripted twin reads only the type and slot; an LLM partner would get
the text as well.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

EGO_TYPES = ("query_intent", "request", "declare", "query_habit")
PARTNER_TYPES = ("answer", "report", "ack")
MSG_COST = 1          # steps a message occupies its sender: one message = one action
FRESH = 20            # steps a report or answer counts as current knowledge of the partner's order
REQUEST_STEPS = 60    # steps a complied request stays in force (unless its order closes first)


@dataclass
class Message:
    t: int
    sender: int
    type: str
    slot: Dict[str, Any] = field(default_factory=dict)
    text: str = ""
    delivered_t: Optional[int] = None
    exposed: Optional[bool] = None


class Channel:
    def __init__(self, ego: int = 0, partner: int = 1, msg_cost: int = MSG_COST, budget: Optional[int] = None,
                 habit_questions: bool = False):
        self.ego, self.partner = ego, partner
        self.msg_cost, self.budget, self.habit_questions = int(msg_cost), budget, habit_questions
        self.log: List[Message] = []
        self.rejected: List[Dict[str, Any]] = []
        self.inbox: Dict[int, List[Message]] = {ego: [], partner: []}
        self.ego_sent = 0

    def send(self, t: int, sender: int, mtype: str, slot: Optional[Dict[str, Any]] = None, text: str = "",
             exposed: Optional[bool] = None) -> bool:
        allowed = EGO_TYPES if sender == self.ego else PARTNER_TYPES
        if mtype not in allowed:
            raise ValueError(f"message type {mtype!r} not allowed for player {sender} ({allowed})")
        if mtype == "query_habit" and not self.habit_questions:
            self.rejected.append({"t": t, "type": mtype, "reason": "habit questions are off"})
            return False
        if sender == self.ego and self.budget is not None and self.ego_sent >= self.budget:
            self.rejected.append({"t": t, "type": mtype, "reason": f"budget {self.budget} used"})
            return False
        m = Message(t, sender, mtype, dict(slot or {}), text or render(mtype, slot or {}), exposed=exposed)
        self.log.append(m)
        self.inbox[self.partner if sender == self.ego else self.ego].append(m)
        if sender == self.ego:
            self.ego_sent += 1
        return True

    def receive(self, index: int, t: int) -> List[Message]:
        msgs, self.inbox[index] = self.inbox[index], []
        for m in msgs:
            m.delivered_t = t
        return msgs

    def summary(self) -> Dict[str, Any]:
        ego = [m for m in self.log if m.sender == self.ego]
        partner = [m for m in self.log if m.sender == self.partner]
        queries = [m for m in ego if m.type == "query_intent"]
        return {"ego": dict(Counter(m.type for m in ego)), "partner": dict(Counter(m.type for m in partner)),
                "ego_total": len(ego), "partner_total": len(partner), "rejected": len(self.rejected),
                "redundant_queries": sum(1 for m in queries if m.exposed),
                "budget": self.budget, "msg_cost": self.msg_cost}

    def records(self) -> List[Dict[str, Any]]:
        return [asdict(m) for m in self.log]


def _job_text(job: Optional[Dict[str, Any]], utensil: Optional[str]) -> str:
    if not job:
        return ""
    kind, item, dest = job.get("kind"), job.get("item"), job.get("dest")
    at = f" in {utensil}" if utensil else ""
    if kind == "bring":
        if dest:
            return f"bring {item} to make {dest}{at}"
        return f"serve {item}"
    if kind == "start":
        return f"start {utensil or 'a utensil'} ({item})"
    if kind in ("plate", "supply_dish"):
        return f"plate {item}" + (f" from {utensil}" if utensil else "")
    if kind in ("clear", "unload"):
        return f"take {item} out of {utensil or 'a utensil'}"
    if kind == "put_down":
        return f"put down {item}"
    return f"{kind} {item}"


def render(mtype: str, slot: Dict[str, Any]) -> str:
    """The message as the other player reads it (plain words, no labels)."""
    order = slot.get("order")
    if mtype == "answer":
        if not order and not slot.get("job"):
            return "Nothing right now."
        text = f"I'm working on {order}." if order else "I'm not on an order."
        job = _job_text(slot.get("job"), slot.get("utensil"))
        return text + (f" Next I {job}." if job else "")
    if mtype == "report":
        return f"I'm taking the {order} order."
    if mtype == "ack":
        req = (slot.get("request") or {}).get("order")
        if slot.get("complied") and req:
            return f"OK, I'll take {req}."
        return "Noted."
    if mtype == "query_intent":
        return "What are you working on?"
    if mtype == "request":
        return f"Could you take the {order} order?"
    if mtype == "declare":
        return f"I'll make {order}."
    if mtype == "query_habit":
        return str(slot.get("question", "How do you like to work?"))
    return ""
