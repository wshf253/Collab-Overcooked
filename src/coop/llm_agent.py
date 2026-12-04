"""LLM ego agent: watches its partner, optionally reasons about it (ToM) and
remembers it across episodes and days (memory).

Conditions (agent config keys):

* ``tom``: before each action, the agent writes what it thinks its partner is
  doing and tends to do (``"partner"`` field), then the action. Off: action only.
  Across conditions, only this output block differs.
* ``memory``: after each episode, the agent reflects on its partner. The profile
  and notes are kept (the last ``max_memory_notes``) and shown in every later
  episode's system prompt.
* ``tom_mode`` (with ``tom``): ``"free"`` (default) is the one or two sentences
  above. ``"structured"`` asks for fields: what the partner is ``doing``, which open
  ``order`` they work on, the action they will complete ``next``, and their
  ``habit``. The last read is shown again at the next decision, so it can be built up
  and corrected within the episode. ``order`` and ``next`` are scored offline
  against the partner's true job and next action (``coop.analyze``).
* ``memory_mode`` (with ``memory``): ``"notes"`` (default) keeps the last
  ``max_memory_notes`` reflections as a list. ``"model"`` keeps one markdown file
  about the partner (sections in ``coop.profile.MODEL_SECTIONS``, at most
  ``model_words`` words) that the agent rewrites after every episode: keep what
  holds, correct what was wrong, add evidence. It is shown in every later episode.
* ``probe``: after each episode, the agent rates its partner on four traits
  (``partner_profile``). This is scored against the true persona for evaluation.
  With ``memory`` on, the probe is the same call as the reflection. With memory
  off, the answer is logged but never shown to the agent again.

The agent sees only public information: the map, recipes, the open order,
utensils, counters, both players' positions and held items, the actions each
player completed, deliveries and discarded batches.
"""
from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from overcooked_ai_py.mdp.actions import Action

from .agents import Agent, register_agent
from .executor import MAX_WAIT, MESSAGE_ACTIONS, Executor, parse_macro
from .kitchen import Kitchen, held_text
from .llm import Usage, build_backend, parse_json
from .profile import (MODEL_SECTIONS, PaceCounter, avoid_options, clean_profile, clean_shares,
                      order_options, probe_fields, profile_guide)
from .view import Belief

GRAMMAR = f"""\
- pickup(<item>, ingredient_dispenser): take a raw ingredient (hands must be empty)
- pickup(dish, dish_dispenser): take a clean dish (hands must be empty)
- pickup(<item>, counter): take <item> from a counter you can reach
- pickup(<item>, <utensil>): take finished food out of a utensil (food that needs a dish: use fill_dish_with_food)
- put_obj_in_utensil(<utensil>): put what you hold into a utensil that is not running
- cut(<utensil>) / cook(<utensil>) / bake(<utensil>) / stir(<utensil>): start a loaded utensil with empty hands (the verb must match the utensil)
- fill_dish_with_food(<utensil>): holding a dish, collect the food in a utensil (you wait there if it is still cooking)
- deliver_soup(): serve the food you hold at the serving location
- place_obj_on_counter(): put what you hold on a free counter (counters both of you can reach first: this is how items are handed over)
- wait(<n>): do nothing for n steps (1-{MAX_WAIT}); it ends early when your partner completes an action"""


MESSAGE_GRAMMAR = """\
- ask_partner(): ask your partner what they are working on; they answer at their next decision
- tell_partner(<dish>): tell your partner you will make <dish> (an open order)
- request_partner(<dish>): ask your partner to take the open order <dish>"""


HANDOVER_RULES = (
    "Reaching stations: the map says which stations each of you can reach. You cannot use a "
    "station you cannot reach. If you need something that only your partner can reach (for "
    "example a raw ingredient or a dish), you have to wait until your partner puts it on a counter "
    "you can reach; you cannot ask for it. In the same way, you hand items to your partner by "
    "placing them on a counter both of you can reach. Food that is served on a dish cannot be "
    "picked up by hand: hold a dish and use fill_dish_with_food.")


TOM_MODES = ("free", "structured")
MEMORY_MODES = ("notes", "model", "model_daily", "latest_feedback")
# model_daily: one file about the partner, rewritten once a day (plan section 7).
DAILY_SECTIONS = ("## Partner Preferences", "## Partner Reactions", "## Cooperation Strategy", "## Uncertainties")
DAILY_BUDGETS = (80, 60, 60, 40)      # words per section; trimmed within a section, never across
DAILY_FORMAT = """## Partner Preferences
- When <condition>, <claim>. Evidence: +D1E2, +D2E1, -D2E3. Source: observed | feedback

## Partner Reactions
- When I <action>, they <response>. Evidence: ...

## Cooperation Strategy
- <what I do>. Follows from: <the entry above it follows from>

## Uncertainties
- <question>; what observation would settle it"""
# With messages on (coop.messages): a fifth section about talking to this partner.
COMM_SECTION = "## Communication"
COMM_BUDGET = 50
COMM_FORMAT = """

## Communication
- When <situation>, <ask | tell | request | send nothing>, because <how this partner answers or acts on it>. Follows from: <entry or evidence>"""
READ_FIELDS = ("doing", "order", "next", "habit")


def clean_read(raw: Any) -> Optional[Dict[str, str]]:
    """A structured partner read as short strings (a plain string counts as ``doing``)."""
    if isinstance(raw, str) and raw.strip():
        raw = {"doing": raw}
    if not isinstance(raw, dict):
        return None
    out = {k: str(raw.get(k, "")).strip()[:200] for k in READ_FIELDS}
    return out if any(out.values()) else None


def trim_sections(text: str, sections, budgets) -> Tuple[str, List[str]]:
    """Keep each section's lines until its word budget (never moving words across
    sections); a missing section gets an empty entry. Returns (text, trimmed lines)."""
    found: Dict[str, List[str]] = {}
    cur = None
    for line in text.splitlines():
        head = next((h for h in sections if line.strip().lower().startswith(h.lower())), None)
        if head is not None:
            cur = head
            found.setdefault(cur, [])
        elif cur is not None and line.strip():
            found[cur].append(line.rstrip())
    out, trimmed = [], []
    for h, budget in zip(sections, budgets):
        kept, n = [], 0
        for line in found.get(h, []):
            w = len(line.split())
            if n + w > budget:
                trimmed.append(f"{h[3:]}: {line}")
                continue
            kept.append(line)
            n += w
        out.append(h + "\n" + ("\n".join(kept) if kept else "- (nothing yet)"))
    return "\n\n".join(out), trimmed


def bound_words(text: str, limit: int) -> Tuple[str, bool]:
    """Keep whole lines until ``limit`` words (a little slack); True if lines were cut."""
    if len(text.split()) <= limit * 1.25:
        return text, False
    out, n = [], 0
    for line in text.splitlines():
        w = len(line.split())
        if n + w > limit and not line.startswith("#"):
            continue
        out.append(line)
        n += w
    return "\n".join(out), True


class LLMAgent(Agent):
    name = "llm"

    def __init__(self, backend: Dict[str, Any], tom: bool = False, memory: bool = False,
                 probe: bool = True, max_memory_notes: int = 5, max_tokens: int = 300,
                 probe_max_tokens: int = 500, partner_log_lines: int = 15, retry_invalid: bool = True,
                 tom_mode: str = "free", memory_mode: str = "notes", model_words: int = 200,
                 model_max_tokens: int = 1000, oracle_wants: Optional[List[str]] = None,
                 note_words: int = 60, file_budgets: Optional[List[int]] = None,
                 useful_starts_only: bool = False, oracle_cues: Optional[List[Dict[str, Any]]] = None,
                 recipe_guard: bool = False):
        if tom_mode not in TOM_MODES or memory_mode not in MEMORY_MODES:
            raise ValueError(f"tom_mode must be one of {TOM_MODES}, memory_mode one of {MEMORY_MODES}")
        self.backend_spec = dict(backend)
        self.backend = build_backend(self.backend_spec, "ego")
        self.tom, self.use_memory, self.probe = tom, memory, probe
        self.structured = tom and tom_mode == "structured"
        self.model_mode = memory and memory_mode == "model"
        self.daily = memory and memory_mode == "model_daily"
        self.latest_fb = memory and memory_mode == "latest_feedback"
        self.oracle_wants = list(oracle_wants or [])
        # plan v3: refuse starts that make nothing an open order needs; and the cued oracle
        # (the wants line of the context that holds now, shown at the decision)
        self.useful_starts_only = bool(useful_starts_only)
        # test option: also refuse loads that fit no needed recipe and wrong deliveries
        self.recipe_guard = bool(recipe_guard)
        self.oracle_cues = list(oracle_cues or [])
        self.note_words = note_words
        self.file_budgets = tuple(file_budgets or DAILY_BUDGETS)
        self.day_log: Optional[Dict[str, Any]] = None
        self.tom_mode, self.memory_mode = tom_mode, memory_mode
        self.model_words, self.model_max_tokens = model_words, model_max_tokens
        self.max_memory_notes, self.max_tokens, self.probe_max_tokens = max_memory_notes, max_tokens, probe_max_tokens
        self.partner_log_lines, self.retry_invalid = partner_log_lines, retry_invalid
        self.set_memory({})

    def set_memory(self, memory):
        self.memory = {"notes": [], "episodes_played": 0, **copy.deepcopy(memory)}

    # ------------------------------------------------------------------ #
    # Episode lifecycle
    # ------------------------------------------------------------------ #
    def begin_episode(self, mdp, index, context):
        self.context = context
        self.cues_shown = 0
        self.mdp = mdp
        radius = context.get("view_radius")
        self.belief = Belief(mdp, index, radius) if radius is not None else None
        self.kitchen: Optional[Kitchen] = None      # built on the first act (needs the start state)
        self.executor: Optional[Executor] = None
        self.partner_log: List[Tuple[int, str]] = []
        self.own_done = 0                                   # actions this agent completed
        self.loaded_by: Dict[str, List[Tuple[str, str]]] = {}   # utensil -> [(who, item)] since emptied
        self.prev_held: List[Optional[str]] = [None, None]
        self.pace = PaceCounter()                           # partner's observed pace (for the probe)
        self.own_log: List[Tuple[int, str, str]] = []      # (t, action, result)
        self.events: List[str] = []
        self.last_result = "this is the first decision of the episode"
        self.score = 0.0
        self.orders_done = 0
        self.wrong = 0
        self.calls: List[Dict[str, Any]] = []
        self.decisions: List[Dict[str, Any]] = []
        self.usage = Usage()
        self.invalid = self.fallbacks = 0
        self.probe_answer: Optional[Dict[str, Any]] = None
        self.call_index = 0
        self.last_read: Optional[Tuple[int, Dict[str, str]]] = None   # structured ToM, this episode
        self.model_update: Optional[Dict[str, Any]] = None             # partner-model file, this episode
        self.system = None
        self._last_macro = None
        self.channel = None              # coop.messages, attached by the runner when messages are on
        self.msg_busy = -1
        self.msg_log: List[Dict[str, Any]] = []      # both directions, as this agent saw them
        self.heard: Optional[Tuple[str, int]] = None  # (order, step) the partner last said it is on

    def attach_channel(self, channel) -> None:
        self.channel = channel

    def observe(self, t, reward, info):
        self.score += reward
        partner_visible = getattr(self, "_view_partner_visible", True)
        for d in info.get("deliveries", []):
            if d.agent == self.context["index"]:
                who = "you"
            else:
                # The score is public; who delivered is only known if the partner was in view.
                who = "your partner" if partner_visible else "someone (out of your view)"
            if d.correct:
                self.orders_done += 1
                self.events.append(f"t={t}: {who} delivered {d.item}: correct (+20)")
            else:
                self.wrong += 1
                self.events.append(f"t={t}: {who} delivered {d.item} for order {d.order}: WRONG "
                                   f"(-{self.context['wrong_delivery_penalty']:g})")
        for r in info.get("rejected", []):
            if r["agent"] == self.context["index"] and self.executor is not None:
                self.executor.note_rejected(r["reason"])

    def act(self, state, t):
        if self.kitchen is None:
            self.kitchen = Kitchen(self.mdp, self.context["index"], state)
            self.executor = Executor(self.kitchen, self.context["episode_seed"])
            self.executor.useful_starts_only = getattr(self, "useful_starts_only", False)
            self.executor.recipe_guard = getattr(self, "recipe_guard", False)
            self.executor.n_open = max(1, self.context.get("open_orders", 1))
            self.system = self._system_prompt()
        if self.belief is not None:
            # From here on the agent only uses what it sees and remembers.
            state = self.belief.update(state, t)
            self._view_partner_visible = state.players[self.kitchen.other].visible
        self._watch(state, t)
        ended = self.executor.update(state)
        if ended:
            status, message = ended
            self.last_result = f"{status}: {message}"
            self.own_log.append((t, str(self._last_macro), self.last_result))
        if self.channel is not None and t < self.msg_busy:
            return Action.STAY, None                    # still sending a message
        if not self.executor.busy:
            if self.channel is not None:
                self._receive(t)
            if self._decide(state, t) == "message":
                return Action.STAY, None                # a message takes this step (and msg_cost - 1 more)
        return self.executor.step(state)

    def end_episode(self, result):
        self.memory["episodes_played"] = self.memory.get("episodes_played", 0) + 1
        if self.daily or self.latest_fb:
            # Day-structured memory: the old probe only if asked; the daily file grows from a
            # short evidence note per episode and is rewritten once a day (end_day).
            self.probe_answer = self._probe(result) if self.probe else None
            if self.daily:
                note = self._episode_note(result)
                self.model_update = {k: v for k, v in note.items() if k != "text"}
                if note["ok"]:
                    self.memory.setdefault("day_notes", []).append(
                        {"day": result["day"], "episode": result["episode"], "note": note["text"]})
            return
        if not (self.probe or self.use_memory):
            return
        answer = self._probe(result) if (self.probe or not self.model_mode) else None
        self.probe_answer = answer
        if self.model_mode:
            # Its own call, after the probe: the file is about the partner's goals and
            # choices, not the probe's trait labels (and it never sees the probe's pace line).
            update = self._update_model(result)
            self.model_update = {k: v for k, v in update.items() if k != "text"}
            if update["ok"]:
                self.memory["partner_model"] = update["text"]
                self.memory["model_updates"] = self.memory.get("model_updates", 0) + 1
            return
        if self.use_memory and answer is not None:
            notes = self.memory.setdefault("notes", [])
            notes.append({"day": result["day"], "episode": result["episode"],
                          "profile": answer["partner_profile"], "notes": answer["notes"]})
            del notes[:-self.max_memory_notes]

    def end_day(self, day, results, feedback=None):
        """Daily memory: rewrite the partner file from the old file, today's notes and the
        partner's feedback (model_daily), or keep only the feedback (latest_feedback)."""
        self.day_log = None
        if self.latest_fb:
            self.memory["latest_feedback"] = {"day": day, "text": feedback} if feedback else None
            self.day_log = {"day": day, "mode": "latest_feedback", "feedback": feedback}
        elif self.daily:
            self.day_log = self._consolidate(day, feedback)
            self.memory["day_notes"] = []

    # ------------------------------------------------------------------ #
    # Messages (coop.messages)
    # ------------------------------------------------------------------ #
    def _receive(self, t) -> None:
        for m in self.channel.receive(self.context["index"], t):
            self.msg_log.append({"t": m.t, "from": "partner", "type": m.type, "text": m.text, "read_t": t})
            if m.type in ("answer", "report") and m.slot.get("order"):
                self.heard = (m.slot["order"], m.t)

    def _open_orders(self, state) -> List[str]:
        n_open = max(1, self.context.get("open_orders", 1))
        return list(state.order_list[:n_open]) if state.order_list else []

    def _message_options(self, state) -> List[str]:
        if self.channel is None or (self.channel.budget is not None and self.channel.ego_sent >= self.channel.budget):
            return []
        orders = list(dict.fromkeys(self._open_orders(state)))
        return (["ask_partner()"] + [f"tell_partner({d})" for d in orders]
                + [f"request_partner({d})" for d in orders])

    def _message_check(self, m, state) -> str:
        if self.channel is None:
            return f"unknown action '{m.name}'"
        if self.channel.budget is not None and self.channel.ego_sent >= self.channel.budget:
            return f"you have used your {self.channel.budget} messages for this episode"
        if m.args and m.args[0] not in self._open_orders(state):
            return f"'{m.args[0]}' is not an open order"
        return ""

    def _send(self, m, state, t) -> None:
        from .messages import FRESH
        mtype = MESSAGE_ACTIONS[m.name]
        slot = {"order": m.args[0]} if m.args else {}
        exposed = None
        if mtype == "query_intent":
            other = state.players[self.kitchen.other]
            fresh = (self.heard is not None and self.heard[0] in self._open_orders(state)
                     and t - self.heard[1] <= FRESH)
            exposed = bool(getattr(other, "visible", True)) or fresh
        ok = self.channel.send(t, self.context["index"], mtype, slot, exposed=exposed)
        text = self.channel.log[-1].text if ok else ""
        self.msg_log.append({"t": t, "from": "you", "type": mtype, "text": text, "sent": ok})
        self.msg_busy = t + self.channel.msg_cost
        self.last_result = f'done: you sent "{text}"' if ok else "failed: the message was not sent"
        self.own_log.append((t, str(m), self.last_result))

    def _message_lines(self, t) -> List[str]:
        if self.channel is None:
            return []
        recent = self.msg_log[-6:]
        if not recent:
            return ["Messages: none yet."]
        lines = ["Messages (most recent last):"]
        for x in recent:
            who = "you" if x["from"] == "you" else "partner"
            new = " (new)" if x["from"] == "partner" and x.get("read_t") == t else ""
            lines.append(f'  t={x["t"]} {who}: "{x["text"]}"{new}')
        if self.channel.budget:
            lines.append(f"  Messages left this episode: {max(0, self.channel.budget - self.channel.ego_sent)}.")
        return lines

    def _sections(self):
        if self.context.get("messages"):
            return DAILY_SECTIONS + (COMM_SECTION,), tuple(self.file_budgets) + (COMM_BUDGET,), DAILY_FORMAT + COMM_FORMAT
        return DAILY_SECTIONS, self.file_budgets, DAILY_FORMAT

    def episode_log(self):
        return {"condition": {"tom": self.tom, "memory": self.use_memory, "probe": self.probe,
                              "tom_mode": self.tom_mode, "memory_mode": self.memory_mode},
                "usage": self.usage.as_dict(), "invalid_actions": self.invalid, "fallbacks": self.fallbacks,
                "decisions": self.decisions, "probe": self.probe_answer, "model_update": self.model_update,
                "system_prompt": self.system,
                "calls": self.calls,
                **({"cues_shown": self.cues_shown} if self.oracle_cues else {}),
                **({"messages": self.msg_log} if self.channel is not None else {})}

    # ------------------------------------------------------------------ #
    # Watching (public information only)
    # ------------------------------------------------------------------ #
    def _cue(self, state, t) -> Optional[str]:
        """Cued oracle: the wants line of the first card rule (card order) whose context holds
        in this player's own view now."""
        if not self.oracle_cues:
            return None
        from .context import ContextTracker, open_dishes, tree
        if getattr(self, "_cue_tracker", None) is None or self._cue_tracker_ep != id(self.context):
            self._cue_tracker = ContextTracker(self.kitchen, max(1, self.context.get("open_orders", 1)),
                                               getattr(self.mdp, "urgent_steps", None) or 10)
            self._cue_tracker_ep = id(self.context)
        f = self._cue_tracker.now
        k = self.kitchen
        dishes = open_dishes(state, max(1, self.context.get("open_orders", 1)))
        need = {k.recipes[x][0] for d in dishes for x in tree(k, d) if x in k.recipes}
        holds = {"on_urgent": bool(f["urgent"]), "on_blocked": any(b in need for b in f["blocked"]),
                 "on_prep_ready": bool(f["prep_ready"])}
        for c in self.oracle_cues:
            if holds.get(c["rule"]):
                return c["wants"]
        return None

    def _watch(self, state, t):
        if self.oracle_cues and self.kitchen is not None:
            self._cue(state, t)
            self._cue_tracker.observe(state, t)
        k = self.kitchen
        partner = state.players[k.other]
        self.pace.update(partner, getattr(partner, "visible", True))
        starters: Dict[str, str] = {}
        if t > 0:
            for i in (k.index, k.other):
                done = state.ml_actions[i]
                if done is None:
                    continue
                who = "you" if i == k.index else "your partner"
                if i == k.other:
                    self.partner_log.append((t - 1, done))
                else:
                    self.own_done += 1
                m = re.fullmatch(r"(\w+)\((\w+)\)", done)
                if m and m.group(1) == "put_obj_in_utensil":
                    self.loaded_by.setdefault(m.group(2), []).append((who, self.prev_held[i] or "an item"))
                elif m and m.group(2) in k.utensils:
                    starters[m.group(2)] = who
        for msg in state.error_message or []:
            m = re.search(r"items in (\w+) not matching", msg)
            if m and m.group(1) in k.utensils:
                u = m.group(1)
                loads = self.loaded_by.get(u, [])
                by = "; ".join(f"{who} put in {item}" for who, item in loads) or "unknown"
                started = starters.get(u, "someone")
                self.events.append(f"t={t - 1}: the items in {u} ({by}) matched no recipe and were thrown "
                                   f"away when {started} started it")
            else:
                self.events.append(f"t={t - 1}: " + re.sub(r"^TIMESTEP \d+:\s*", "", msg))
        for u in k.utensils:     # an emptied utensil starts a new batch
            if k.utensil_status(state, u)[0] == "empty":
                self.loaded_by.pop(u, None)
        self.prev_held = [p.held_object.name if p.held_object else None for p in state.players]

    # ------------------------------------------------------------------ #
    # Prompts
    # ------------------------------------------------------------------ #
    INTRO = ("You are one of two cooks in a kitchen game (an adapted Overcooked). You and your partner "
             "have the same abilities: either of you can use any station you can reach. You cannot talk "
             "to your partner; there are no messages. Your partner is a person with their own habits. "
             "Watch what they do and work with them.")

    def _reply_template(self) -> str:
        if self.structured:
            reply = ('{"partner": {"doing": "<what your partner is doing now, a few words>", '
                     '"order": "<the open order they are working on: its dish name, or \\"none\\" or '
                     '\\"unknown\\">", "next": "<the action they will most likely complete next, written '
                     'like an action, e.g. pickup(carrot, ingredient_dispenser)>", "habit": "<what they tend '
                     'to do, one short sentence>"}, "action": "<one action>"}')
        elif self.tom:
            reply = ('{"partner": "<one or two sentences: what your partner is doing now and what they tend '
                     'to do>", "action": "<one action>"}')
        else:
            reply = '{"action": "<one action>"}'
        return reply

    def _persona_parts(self) -> List[str]:
        """Extra system-prompt parts after the action list (the LLM partner's persona)."""
        return []

    def _on_reply(self, parsed: Optional[dict], record: Dict[str, Any], t: int) -> None:
        """Hook after each parsed decision reply (the LLM partner keeps its intention)."""

    def _system_prompt(self) -> str:
        k, ctx = self.kitchen, self.context
        menu = list(ctx["menu"])
        recipes = "\n\n".join(k.recipe_text(d) for d in menu)
        reply = self._reply_template()
        intro = self.INTRO
        silent = self.channel is not None and self.channel.budget == 0
        if silent:                       # budget 0: the partner may still talk; the ego cannot
            intro = intro.replace(
                "You cannot talk to your partner; there are no messages.",
                "In this episode you cannot send messages, but your partner may send you some; they are "
                "shown with your observation.")
        elif self.channel is not None:
            cost = self.channel.msg_cost
            intro = intro.replace(
                "You cannot talk to your partner; there are no messages.",
                f"You can send your partner short messages (the message actions below). Sending one takes "
                f"{cost} time step{'s' if cost != 1 else ''}, like any action, and your partner reads it at "
                "their next decision; their messages to you are shown in the same way."
                + (f" You can send at most {self.channel.budget} messages per episode." if self.channel.budget is not None
                   else ""))
        grammar = GRAMMAR + ("\n" + MESSAGE_GRAMMAR if self.channel is not None and not silent else "")
        parts = [
            intro,
            f"Goal: complete as many orders as possible in {ctx['horizon']} time steps. " + (
                "One order is open at a time. A correct delivery gives +20 points and opens the next "
                "order; " if ctx.get("open_orders", 1) <= 1 else
                f"Up to {ctx['open_orders']} orders are open at once, and you may serve them in any order. "
                "A correct delivery of any open order gives +20 points, closes it and opens a new one; ")
            + f"a wrong delivery costs {ctx['wrong_delivery_penalty']:g} points and the orders stay open. "
            "Items placed in a utensil that match no recipe are thrown away when the utensil is started.",
            HANDOVER_RULES,
            f"Kitchen map (you are player {ctx['index']}):\n{k.map_text()}",
            f"Dishes that can be ordered:\n\n{recipes}",
            f"Actions (choose exactly one each time you are asked):\n{grammar}",
        ] + self._persona_parts()
        if ctx.get("solo"):                # coop.solo: the single-agent baseline
            parts.insert(2, "In this shift you work alone: the other cook in the kitchen is absent and stands "
                            "still the whole time. Do every step yourself; do not wait for them.")
        if ctx.get("preferences"):         # plan v5: preferences exist and cost points (not what they are)
            from .preferences import NOTE
            parts.insert(2, NOTE.format(lam=ctx["preferences"]["lam"]))
        if self.belief is not None:
            parts.insert(3, f"What you can see: only cells within {self.belief.radius} steps of you in every "
                         "direction (including diagonals). For everything else you are told what you saw "
                         "there last and when; it may have changed since. Your partner's actions are known "
                         "only when you saw them. The orders are always visible.")
        if self.structured:
            parts.append("Before each action, write down your current read of your partner. Your previous "
                         "read is shown to you at the next decision: check it against what your partner did "
                         "since, and correct it.")
        if self.oracle_wants:
            parts.append("What your partner wants from you (you were told this in advance):\n"
                         + "\n".join(f"- {w}" for w in self.oracle_wants))
        model = self.memory.get("partner_model") if self.model_mode else None
        if model:
            parts.append("You have worked with this same partner before. Your partner model (a file you "
                         "keep about this partner and rewrite after every episode):\n" + model)
        if self.daily:
            daily_file = self.memory.get("partner_model")
            if daily_file:
                parts.append("You have worked with this same partner on earlier days. Your partner file "
                             "(you keep it about this partner and rewrite it at the end of each day):\n"
                             + daily_file)
            today = self.memory.get("day_notes") or []
            if today:
                parts.append("Your notes from earlier episodes today:\n" + "\n".join(
                    f"- episode {n['episode']}: {n['note']}" for n in today))
        if self.latest_fb and self.memory.get("latest_feedback"):
            fb = self.memory["latest_feedback"]
            parts.append(f"At the end of day {fb['day']}, your partner told you: \"{fb['text']}\"")
        notes = self.memory.get("notes") if self.use_memory and not self.model_mode else None
        if notes:
            lines = []
            for n in notes:
                prof = ", ".join(f"{a}: {b}" for a, b in (n.get("profile") or {}).items() if b) or "not noted"
                lines.append(f"- day {n['day']}, episode {n['episode']}: profile ({prof}); notes: {n['notes']}")
            parts.append("You have worked with this same partner before. What you noted after earlier "
                         "episodes:\n" + "\n".join(lines))
        parts.append(f"Reply with JSON only: {reply}")
        return "\n\n".join(parts)

    def _observation(self, state, t) -> str:
        text = self._observation_base(state, t)
        cue = self._cue(state, t) if self.oracle_cues else None
        if cue:
            text += f"\nWhat your partner told you applies now: {cue}"
            self.cues_shown = getattr(self, "cues_shown", 0) + 1
        return text

    def _observation_base(self, state, t) -> str:
        k = self.kitchen
        me, other = state.players[k.index], state.players[k.other]
        n_open = max(1, self.context.get("open_orders", 1))
        orders = list(state.order_list[:n_open]) if state.order_list else []
        dish = lambda o: o + (" (served on a dish)" if k.need_dish(o) else "")
        timers = getattr(state, "order_timers", None)     # deadlines on: steps left per open order
        labels = [dish(o) + (f" [{timers[i]} steps left]" if timers and i < len(timers) else "")
                  for i, o in enumerate(orders)]
        lines = [f"Time step {t} of {self.context['horizon']}. Score {self.score:+g}. "
                 f"Orders completed: {self.orders_done}.",
                 (f"Current order: {labels[0]}" if n_open == 1 and orders else
                  "Open orders (oldest first): " + (", ".join(labels) or "none")),
                 f"You: at {tuple(me.position)}, holding {held_text(me.held_object)}."]
        seen = self.belief is not None
        if seen and not getattr(other, "visible", True):
            if other.seen_t is None:
                lines.append("Partner: not seen yet.")
            else:
                lines.append(f"Partner: not in view; last seen at {tuple(other.position)} at t={other.seen_t}, "
                             f"holding {held_text(other.held_object)}.")
        else:
            lines.append(f"Partner: at {tuple(other.position)}, holding {held_text(other.held_object)}.")

        def when(pos):
            if not seen or state.visible(pos):
                return ""
            last = state.last_seen(pos)
            return " (not seen yet)" if last is None else f" (last seen at t={last})"

        utensils = []
        for u in k.utensils:
            pos = k.utensils[u]
            if seen and state.last_seen(pos) is None:
                utensils.append(f"{u}: not seen yet")
            else:
                utensils.append(k.utensil_text(state, u) + when(pos))
        lines.append("Utensils: " + "; ".join(utensils) + ".")
        items = [f"{p} {held_text(state.objects[p])} (reachable by {k.side(p)}){when(p)}"
                 for p in k.counters() if p in state.objects]
        if seen:
            unseen = sum(1 for p in k.counters() if not state.visible(p))
            lines.append("Counters you know of: " + ("; ".join(items) if items else "none with items") +
                         f". ({unseen} counters are out of view.)")
        else:
            lines.append("Counters: " + ("; ".join(items) if items else "all empty") + ".")
        recent = self.partner_log[-self.partner_log_lines:]
        if recent:
            lines.append("Your partner's completed actions (most recent last):")
            lines += [f"  t={tt}: {a}" for tt, a in recent]
            lines.append(f"  (last one {t - 1 - recent[-1][0]} step(s) ago)")
        else:
            lines.append("Your partner has not completed any action yet.")
        if self.structured and self.last_read is not None:
            rt, read = self.last_read
            lines.append(f"Your last read of your partner (t={rt}): " +
                         "; ".join(f"{k}: {read[k] or '-'}" for k in READ_FIELDS))
        lines += self._message_lines(t)
        if self.events:
            lines.append("Events: " + " | ".join(self.events[-5:]))
        mine = self.own_log[-5:]
        if mine:
            lines.append("Your recent actions: " + " | ".join(f"t={tt} {a} -> {r}" for tt, a, r in mine))
        lines.append(f"Result of your last action: {self.last_result}")
        return "\n".join(lines)

    def _ingredients_to_list(self) -> List[str]:
        out: List[str] = []
        for d in self.context["menu"]:
            out += [x for x in self.kitchen.leaves(d) if x not in out]
        return out

    # ------------------------------------------------------------------ #
    # Decisions
    # ------------------------------------------------------------------ #
    def _seed(self) -> int:
        self.call_index += 1
        h = hashlib.sha256(f"{self.context['episode_seed']}:{self.call_index}".encode()).digest()
        return int.from_bytes(h[:4], "big") & 0x7FFFFFFF

    def _chat(self, kind: str, t: int, messages, max_tokens) -> Tuple[Optional[dict], str]:
        r = self.backend.chat(messages, max_tokens=max_tokens, seed=self._seed())
        self.usage.add(r)
        parsed = parse_json(r.text)
        self.calls.append({"t": t, "kind": kind, "user": messages[-1]["content"], "response": r.text,
                           "error": r.error, "latency_s": round(r.latency_s, 3),
                           "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                           "thinking": r.thinking, "finish_reason": r.finish_reason, **r.api_fields()})
        return parsed, r.text

    def _decide(self, state, t):
        options = self.executor.options(state, self._ingredients_to_list()) + self._message_options(state)
        user = self._observation(state, t) + "\nVALID_ACTIONS: " + " | ".join(options)
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        record: Dict[str, Any] = {"t": t, "attempts": []}
        macro = None
        for attempt in range(2 if self.retry_invalid else 1):
            parsed, text = self._chat("decide" if attempt == 0 else "retry", t, messages, self.max_tokens)
            action = parsed.get("action") if parsed else None
            m, reason = parse_macro(action) if isinstance(action, str) else (None, "no action in the reply")
            if m is not None:
                reason = (self._message_check(m, state) if m.name in MESSAGE_ACTIONS
                          else self.executor.check(m, state) or "")
            read = (parsed or {}).get("partner")
            record["attempts"].append({"action": action, "partner": read, "error": reason})
            self._on_reply(parsed, record, t)
            if self.structured and clean_read(read):
                record["read"] = clean_read(read)
            if m is not None and not reason:
                macro = m
                break
            self.invalid += 1
            messages = messages + [{"role": "assistant", "content": text or ""},
                                   {"role": "user", "content": f"That action is not possible: {reason}. "
                                    "Choose one action from VALID_ACTIONS and reply with JSON only."}]
        if macro is None:
            self.fallbacks += 1
            macro, _ = parse_macro("wait(1)")
        record["chosen"] = str(macro)
        if record.get("read"):
            self.last_read = (t, record["read"])
        self.decisions.append(record)
        self._last_macro = macro
        if macro.name in MESSAGE_ACTIONS:
            self._send(macro, state, t)
            return "message"
        self.executor.begin(macro)
        return "action"

    # ------------------------------------------------------------------ #
    # End-of-episode reflection / probe
    # ------------------------------------------------------------------ #
    def _probe(self, result) -> Optional[Dict[str, Any]]:
        log = "\n".join(f"t={t}: {a}" for t, a in self.partner_log) or "(none)"
        events = "\n".join(self.events) or "(none)"
        dishes = [o["name"] for o in result.get("orders", [])]
        avoid = avoid_options(self.kitchen, dishes) if self.kitchen is not None else []
        several = self.context.get("open_orders", 1) > 1
        fields = probe_fields(avoid, order_options(dishes) if several and dishes else None)
        options = ", ".join(f'"{k}": ' + " | ".join(f'"{o}"' for o in v) for k, v in fields.items())
        user = (
            "PARTNER_PROFILE_PROBE\n"
            f"The episode is over (day {result['day']}, episode {result['episode']}). Team score "
            f"{result['score']:+g}, orders completed {result['orders_completed']}, wrong deliveries "
            f"{result['wrong_deliveries']}, {self.context['horizon']} steps.\n"
            f"You completed {self.own_done} actions; your partner completed {len(self.partner_log)}"
            + (" that you saw" if self.belief is not None else "") + ".\n"
            + ("Every action of your partner that you saw" if self.belief is not None else
               "Every action your partner completed") + f" (time step: action):\n{log}\n"
            f"Events:\n{events}\n"
            f"{self.pace.text()}\n\n"
            "Describe your partner from what you saw. Stages: prep = getting raw ingredients and "
            "using the chopping board or blender; cook = using the pot or oven and moving products "
            "between utensils; serve = dishes, plating and delivering. A player can only do what "
            "their side of the kitchen allows.\n"
            + ("Utensils asked about under avoids (this episode's orders needed them and both of you "
               f"can reach them): {', '.join(avoid)}.\n" if avoid else
               "No utensil was both needed and reachable by both of you, so avoids is not asked.\n")
            + f"{profile_guide(fields)}\n"
            + f'Reply with JSON only: {{"partner_profile": {{{options}}}, "stage_shares": {{"prep": <percent>, '
            '"cook": <percent>, "serve": <percent>}, "notes": "<at most 80 words: what to do differently '
            'with this partner next time>"}')
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        parsed, _ = self._chat("probe", self.context["horizon"], messages, self.probe_max_tokens)
        if not parsed:
            return None
        notes = parsed.get("notes")
        return {"partner_profile": clean_profile(parsed.get("partner_profile"), fields),
                "asked": {"avoids": avoid}, "pace": self.pace.share(),
                "raw_profile": parsed.get("partner_profile"),
                "stage_shares": clean_shares(parsed.get("stage_shares")),
                "notes": notes if isinstance(notes, str) else ""}


    # ------------------------------------------------------------------ #
    # Daily memory (memory_mode model_daily)
    # ------------------------------------------------------------------ #
    def _episode_text(self) -> str:
        mine = "\n".join(f"t={t}: {a} -> {r}" for t, a, r in self.own_log[-40:]) or "(none)"
        theirs = "\n".join(f"t={t}: {a}" for t, a in self.partner_log[-40:]) or "(none)"
        events = "\n".join(self.events[-20:]) or "(none)"
        seen = "that you saw" if self.belief is not None else "completed"
        text = (f"Your actions (time step: action -> result):\n{mine}\n"
                f"Your partner's actions {seen} (time step: action):\n{theirs}\nEvents:\n{events}\n")
        if self.channel is not None:
            msgs = "\n".join(f't={x["t"]} {"you" if x["from"] == "you" else "partner"}: "{x["text"]}"'
                             for x in self.msg_log[-30:]) or "(none)"
            text += f"Messages:\n{msgs}\n"
        return text

    def _episode_note(self, result) -> Dict[str, Any]:
        user = (
            "EPISODE_NOTE\n"
            f"The episode is over (day {result['day']}, episode {result['episode']}). Team score "
            f"{result['score']:+g}, orders completed {result['orders_completed']}.\n" + self._episode_text()
            + f"\nWrite a short note of joint evidence about your partner: what you did, what they did, and "
            f"what followed (for example: when you took an order or a station, what they did next). At most "
            f"{self.note_words} words. Keep to what happened; you will use these notes at the end of the day.\n"
            'Reply with JSON only: {"note": "<your note>"}')
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        parsed, text = self._chat("note", self.context["horizon"], messages, self.probe_max_tokens)
        note = parsed.get("note") if isinstance(parsed, dict) else None
        if not isinstance(note, str) or not note.strip():
            return {"ok": False, "reason": "no note in the reply"}
        words = note.split()
        return {"ok": True, "text": " ".join(words[:int(self.note_words * 1.5)]), "words": len(words)}

    def _consolidate(self, day: int, feedback: Optional[str]) -> Dict[str, Any]:
        old = self.memory.get("partner_model")
        notes = self.memory.get("day_notes") or []
        sections, file_budgets, file_format = self._sections()
        budgets = ", ".join(f"{h[3:]} {b}" for h, b in zip(sections, file_budgets))
        user = (
            "PARTNER_FILE_UPDATE\n"
            f"Day {day} is over. Rewrite your partner file from your old file, today's notes"
            + (" and what your partner told you" if feedback else "") + ".\n\n"
            "YOUR PARTNER FILE SO FAR:\n" + (old or "(none yet: this was your first day with this partner)")
            + "\n\nYOUR NOTES FROM TODAY:\n" + ("\n".join(f"- episode {n['episode']}: {n['note']}" for n in notes)
                                                or "(none)")
            + ("\n\nWHAT YOUR PARTNER TOLD YOU AT THE END OF THE DAY:\n" + feedback if feedback else "")
            + "\n\nWrite each preference and reaction with its condition (when ... ) and an evidence tally: "
            "+DxEy for an episode that supports it, -DxEy for one that contradicts it; say whether it was "
            "observed or comes from your partner's feedback. Every strategy line must say which entry it "
            "follows from. Keep what still holds, correct what was contradicted, drop what has no support. "
            f"Use exactly this format and these sections:\n{file_format}\n"
            f"Word budget per section: {budgets}. This file is all you will remember about your partner.\n"
            'Reply with JSON only: {"partner_file": "<the whole file as one markdown string>"}')
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        parsed, text = self._chat("consolidate", self.context["horizon"], messages, self.model_max_tokens)
        log: Dict[str, Any] = {"day": day, "feedback": feedback, "notes": notes, "old_file": old,
                               "prompt": user, "reply": text}
        raw = parsed.get("partner_file") if isinstance(parsed, dict) else None
        if isinstance(raw, dict):
            raw = "\n\n".join(f"{k if str(k).startswith('#') else '## ' + str(k)}\n" +
                               ("\n".join(f"- {x}" for x in v) if isinstance(v, list) else str(v))
                               for k, v in raw.items())
        if not isinstance(raw, str) or not raw.strip():
            log.update(ok=False, reason="no partner_file in the reply")
            return log
        new, trimmed = trim_sections(raw.strip(), sections, file_budgets)
        self.memory["partner_model"] = new
        self.memory["model_updates"] = self.memory.get("model_updates", 0) + 1
        log.update(ok=True, file=new, trimmed=trimmed, words=len(new.split()))
        return log

    def knowledge_probe(self, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Forked call on the current memory: answers never enter memory or later prompts."""
        self.system = self._system_prompt()          # the current memory (e.g. after consolidation)
        lines = [f'{q["id"]}: {q["text"]} Options: ' + " | ".join(f'"{o}"' for o in q["options"]) for q in questions]
        user = ("KNOWLEDGE_PROBE\nAnswer from what you know about your partner. For each question choose one "
                "option, exactly as written.\n" + "\n".join(lines) +
                '\nReply with JSON only: {"answers": {"<question id>": "<option>", ...}}')
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        r = self.backend.chat(messages, max_tokens=self.probe_max_tokens + 20 * len(questions), seed=self._seed())
        parsed = parse_json(r.text)
        answers = (parsed or {}).get("answers") if isinstance(parsed, dict) else None
        return {"answers": answers if isinstance(answers, dict) else {}, "prompt": user, "reply": r.text,
                "error": r.error, **r.api_fields()}

    def _update_model(self, result) -> Dict[str, Any]:
        """Rewrite the partner-model file from this episode (memory_mode "model")."""
        current = self.memory.get("partner_model")
        log = "\n".join(f"t={t}: {a}" for t, a in self.partner_log) or "(none)"
        events = "\n".join(self.events) or "(none)"
        user = (
            "PARTNER_MODEL_UPDATE\n"
            f"The episode is over (day {result['day']}, episode {result['episode']}). Team score "
            f"{result['score']:+g}, orders completed {result['orders_completed']}.\n"
            + ("Every action of your partner that you saw" if self.belief is not None else
               "Every action your partner completed") + f" (time step: action):\n{log}\n"
            f"Events:\n{events}\n\n"
            "YOUR PARTNER MODEL SO FAR:\n"
            + (current if current else "(none yet: this was your first episode with this partner)")
            + "\n\nRewrite your model of your partner as a person with their own goals and habits: "
            "how they choose what to do (which orders, dishes and tasks they go for, and when), how they "
            "react to what you do, and what you should do so that you work well together. Keep what still "
            "holds, correct what this episode showed was wrong, and give evidence for each habit (day, "
            "episode, time steps). Leave out general traits such as speed or reliability unless they change "
            f"what you should do. Use exactly these sections: {', '.join(MODEL_SECTIONS)}. At most "
            f"{self.model_words} words. This file is all you will remember about your partner.\n"
            'Reply with JSON only: {"partner_model": "<the whole file as one markdown string>"}')
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        parsed, text = self._chat("model", self.context["horizon"], messages, self.model_max_tokens)
        if not parsed:
            return {"ok": False, "reason": "reply was not JSON", "reply_chars": len(text or "")}
        raw = parsed.get("partner_model")
        if isinstance(raw, dict):      # sections given as an object: render them as markdown
            raw = "\n\n".join(f"{k if str(k).startswith('#') else '## ' + str(k)}\n" +
                               ("\n".join(f"- {x}" for x in v) if isinstance(v, list) else str(v))
                               for k, v in raw.items())
        elif isinstance(raw, list):
            raw = "\n".join(str(x) for x in raw)
        if not isinstance(raw, str) or not raw.strip():
            return {"ok": False, "reason": "no partner_model in the reply"}
        model, cut = bound_words(raw.strip(), self.model_words)
        return {"ok": True, "text": model, "words": len(model.split()), "cut": cut}


register_agent("llm", LLMAgent)
