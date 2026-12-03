# Plan v5: repeated collaboration with messaging (Collab-Overcooked + PARTNR-Dialog)

Project: self-evolving collaborative agent (ICML 2027).
Repos: `Collab-Overcooked` (branch `claude/lucid-babbage-96q0zi`, research code in `src/coop`) and
`wshf253/partnr-planner`.
For SJ and Claude Code. Builds on `STYLE_PARTNER_PLAN_v4.md` (partner cards, twin, scripted egos,
V0–V2), `CONTEXT_PARTNER_PLAN_v3.md` §8 (day protocol, conditions, held-out dishes) and
`PARTNR_LABRUN_PLAN.md` (PARTNR infrastructure).

This plan lifts the exclusion of messages during an episode (v3 §13, v4 §11). Where it disagrees
with those files, this file holds.

## 0. Problem

An ego collaborates with the same partner over several days, with a message channel during
episodes. Partner knowledge accumulates in structured partner memory across days.

Claims to show:

1. Over days, the ego reaches equal or higher task performance with fewer messages and fewer
   steps.
2. The reduction is partner-specific: the ego's communication moves toward what is useful with
   this partner. Examples: it stops querying a partner that announces its plans; it stops sending
   requests to a partner that does not act on them.
3. Partner knowledge transfers to tasks not seen during the days, with the same partner.

Message count is never reported alone; it is always paired with performance (§5).

## 1. Positioning

| Work | Setting | In-episode messages | Same partner across days | Persistent partner memory | Unseen-task test |
|---|---|---|---|---|---|
| LLawCo (PARTNR-Dialog) | Co-acting; PARTNR, TDW-MAT | Yes (Talk action) | No | No; laws induced offline, partner-agnostic; "self-evolve" = rerunning SFT pipeline | No |
| PACT | Assistance; COOPERA protocol, Habitat 3.0 | Robot questions, daily ask budget, question cost in RL reward | Yes | Retrieved history; adapters updated per day | Not reported |
| FAMER (HA-Desire) | Assistance; VirtualHome; the user only talks | Yes | Yes (K episodes) | Yes | No |
| PAHF | Assistance (item choice and placement) | Pre-action questions, post-action feedback | Yes (phases) | Yes | Unclear |
| COOPERA | Assistance, multi-day | Day-end feedback only | Yes | Yes | — |
| MultiSessionCollab | Non-embodied problem solving | Yes | Yes | Yes | — |
| Observe, Share, or Predict? (2610.16895) | Co-acting; PARTNR | No | No | No | No |

Differences this work claims:

- **Messages are coordination actions, not only questions.** A request or a declaration changes
  what the partner does, and how the partner responds to messages is part of its persona. So the
  best communication policy itself differs by partner. In PACT, PAHF and FAMER the agent asks and
  the user answers.
- **Co-acting.** The partner acts and its behaviour is observable, so messages compete with
  observation as a source of partner knowledge, and a request can reveal a hidden trait on
  purpose (§3).
- **The latent is how the partner works** (collaboration style, plan adherence, communication
  style), not what the user wants (intent, desire, item preference).
- **Transfer to unseen tasks** with the same partner, with a familiar vs. unfamiliar contrast.
- **Frontier API egos with text memory**, no weight updates (LLawCo uses SFT; PACT uses PPO and
  adapters).

Observe, Share, or Predict? reports that explicit partner-action prediction lowered success and
that partner-mention frequency is not evidence of ToM. Claims about partner modelling here rest on
probe accuracy against the card and on the resulting change in behaviour (v3 §8 probe,
`API_PILOT_PLAN.md` Exp 2), not on mention counts.

## 2. Research questions

- **RQ1 (value):** Does partner knowledge substitute for communication? With knowledge of the
  card, how small a message budget reaches the performance of an ego without knowledge and with
  unlimited messages?
- **RQ2 (learning):** Across days, does the memory ego move toward the card's best-response
  communication policy, with equal or higher performance? Is this partner-specific (swap)?
- **RQ3 (sources):** Which partner knowledge comes from observation and which from messages?
  Does the ego query what it has already seen, or what is still unexposed? Does it use requests to
  reveal adherence deliberately?
- **RQ4 (transfer):** Same partner, unseen tasks; familiar vs. unfamiliar partner.

## 3. Partner (one schema for both environments)

| Axis | Values | Source |
|---|---|---|
| Collaboration style | `independent` / `collaborative` / `pipeline` | v4 §2.1 |
| Plan adherence | `rigid` / `flexible` | v4 §2.2, extended with `on_request` |
| Communication style | `reporter` / `responder` | New |

**`on_request`** (new context, both environments): the ego asks the partner, by message, to do a
job or to change its plan.

- `rigid`: acknowledges and keeps its plan; does the requested job only when its style would
  have chosen it next.
- `flexible`: switches to the requested job at once (`unless_ego_on_it` as in v3).

Adherence is one latent value, as in v4. So `on_urgent`, `on_blocked` and `on_request` predict
each other. A request is therefore a way for the ego to reveal adherence without waiting for rare
events. Whether the frontier ego uses it that way is part of RQ3.

**Communication style:**

- `reporter`: sends one message when it commits to a new order or subtask, and answers queries.
- `responder`: sends nothing unprompted, and answers queries.
- Both answer queries about their current and next job truthfully.
- Habit-level questions ("what do you do when an order becomes urgent?") are an open point (§11).
  The default is that they are outside the channel.

**Cards:**

- Pilot: 2 cards that differ on all three axes, for example `independent / rigid / responder` and
  `collaborative / flexible / reporter`. Expected best communication: with the first, queries pay
  and requests are wasted; with the second, queries are redundant and requests pay.
- Main: v4's 6 cards (style × adherence), with communication style assigned so that each style has
  both values. The `mixed` diagnostic card stays as in v4.

The partner's message policy is fixed across days. Its willingness to answer does not change by
day: if it did, a drop in messages could not be separated from ego learning (FAMER's proxy user
answers less as episodes go on).

## 4. Message channel (both environments)

- **Ego message** `{type, slot, text}`. Types:
  - `query_intent` (what are you doing or doing next);
  - `request` (do job X, take order Y);
  - `declare` (I will do X);
  - `query_habit`, only if enabled (§11).
- **Partner message types:** `answer`, `report`, `ack`.
- **Cost:** sending occupies the sender's decision for `msg_cost` steps. Delivery is at the
  recipient's next decision. `msg_cost` is set in M0 so that `always_query` is not free.
- **Budget:** `B` messages per episode for the ego, with `B ∈ {0, 1, 3, ∞}`. Messages over the
  budget are rejected and logged. The partner has no budget.
- **Log** per message: step, sender, type, slot, text, and whether its content had already been
  exposed, by observation or an earlier message (oracle card + exposure log).
- **The twin** reads only structured types. **The LLM partner** gets the text, and the type for
  logging.

**Overcooked:** check what of Collab-Overcooked's native communication still exists in
`src/coop`, then add messaging as a macro with the cost above. Old configs must behave exactly as
before (mock equality check).

**PARTNR:** add a Talk action to the decentralized planner in the fork, following the PARTNR-Dialog
description: a tool-call action whose message goes into the other agent's event buffer and is
delivered at a later step.

- `merlresearch/llawco` (`LLawCo_partnr/`) contains PARTNR-Dialog evaluation code. LLawCo-specific
  code is AGPL-3.0-or-later.
- Default: implement Talk in the fork, read LLawCo's code only for message-format compatibility,
  and run LLawCo only as a baseline (open point).

## 5. Measures

**Performance (primary):**

- Overcooked: score minus reference with order timers (efficiency already counts through the
  timers), expired orders.
- PARTNR: success under a step budget, percent complete, steps.

**Communication:**

- ego messages per episode by type;
- partner messages;
- partner answers per episode (partner burden).

**Paired presentation:**

- **Budget curves:** held-out performance at `B ∈ {0, 1, ∞}` after days 1, 3 and 5. Target claim:
  on later days, the memory ego at small `B` matches or beats `tom_struct` at `B = ∞`.
- **Message-type rates per card over days**, against the rates of `best_response_comm(card)` from
  M0.
- **Redundant query rate:** queries whose answer was already exposed.
- **Unexposed query share:** queries about contexts not yet exposed.
- **Request efficacy:** share of requests the partner acted on. It shows whether the ego has
  learned the partner's adherence.

**Kept from v3 §8:** knowledge probe, proactive decisions, satisfaction, guard firings.

## 6. Ego conditions

| Condition | Partner knowledge across days | Purpose |
|---|---|---|
| `tom_struct` | None | Within-episode only; at `B = ∞`, "ask every time" |
| `generic_memory` | Free-form notes | Does structure matter (v3) |
| `memory_fb` | Structured partner memory with day-end feedback; messages enter consolidation; a communication section is added to the file | Main |
| `interview_once` | Before day 1, the partner describes how it works (backstory-based); no later updates | Does self-report replace experience |
| `laws_agnostic` | Partner-agnostic coordination principles induced from other partners' day-1 traces (LLawCo-style, prompt only, leave-one-partner-out) | LLawCo-type baseline |
| `oracle` | The card's `wants` lines plus its communication style | Upper bound |
| `swap_other` | Another partner's memory | Partner specificity |

**Transfer 2×2 on the final held-out set:**

- {own memory, no memory or `swap_other`} × {seen tasks, unseen tasks}.
- Unseen tasks: v3's held-back dishes (Overcooked) and a held-out task category (PARTNR).

## 7. Experiments

**M0: value and crossover of communication (Overcooked, twin, scripted egos, CPU).** v4 V0
extended.

- Scripted egos: v4's egos plus fixed communication policies (`silent`, `always_query`,
  `always_request`) and `best_response_comm(card)` (best-response actions plus the message policy
  that suits the card).
- With `B = 0`, this reproduces v4 V0; if v4 V0 has not run yet, it runs here.
- Report per card:
  - `Δ_comm = best_response_comm − best fixed communication policy`;
  - which fixed policy is best;
  - knowledge without messages (`best_response`, `silent`) against messages without knowledge
    (`steady` + `always_query`);
  - the oracle budget curve.
- Pass:
  - the best fixed communication policy differs between the two pilot cards;
  - `Δ_comm > 0` with the interval excluding 0 on both pilot cards;
  - `always_query` without knowledge stays below `best_response_comm`.

**M1: LLM partner message fidelity (local models).** v4 V2 extended.

- `reporter` reports at commitments; `responder` sends nothing unprompted.
- Answers to `query_intent` match the partner's next job.
- Responses to `request` match adherence.
- Habit answers are accurate against the card (only if enabled).

**M2: frontier pilot (Overcooked).**

- 2 pilot cards; conditions `tom_struct`, `memory_fb`, `oracle`, `interview_once`.
- v3 §8 day shape; budget curves as in §5.
- Egos from `API_PILOT_PLAN.md` (Astra, Opus 5.5). Smoke test and projected cost first.

**M3: main (Overcooked).** 6 cards, all conditions, held-out dishes, transfer 2×2.

**P: PARTNR.**

- The same partner schema, mapped to rearrangement:
  - `independent` takes whole object chains or a room;
  - `collaborative` works on the objects or region the ego is on;
  - `pipeline` does one skill across objects (for example, all picks, then all places);
  - adherence through `on_request` (plus a PARTNR-native event, if one is found);
  - communication style unchanged.
- Run the pilot cards, then a reduced main run and the transfer 2×2 on a held-out task category.
  The conditions are `tom_struct`, `memory_fb`, `oracle` and `laws_agnostic`.

## 8. Order of work

The two tracks run in parallel. Method work sits on the Overcooked track.

| Step | Track | Work | Output |
|---|---|---|---|
| O1 | Overcooked | Message channel (§4): types, cost, budget, logs; twin message policy (`reporter` / `responder`, `on_request`); scripted communication egos; tests and the old-config equality check | Commits |
| O2 | Overcooked | M0 | Report; continue unless §9 says otherwise |
| O3 | Overcooked | LLM partner message prompts (frozen after SJ's review); M1 on Qwen | Report |
| O4 | Overcooked | Messages in `memory_fb` consolidation and a communication section; `interview_once`, `laws_agnostic`; detector for exposure and redundant queries; M2 | **Report, then stop** (SJ sets the scale of M3) |
| O5 | Overcooked | M3 | Main tables |
| P1 | PARTNR | `PARTNR_LABRUN_PLAN.md` W0–W5 with Talk added and communication on in `decentralized_coop` | **Smoke report, then stop** (resource settings, as in that plan) |
| P2 | PARTNR | Persona template for `agent_1`, `on_request`, days runner with persistent ego memory, episode sets per day with a held-out category, partner-action visibility (labrun §14) | Commits |
| P3 | PARTNR | Pilot, reduced main run, transfer 2×2 | Tables |

After each step: tests pass, `docs/coop-setting.md` and `RESEARCH_STATUS.md` (or the PARTNR repo's
`CLAUDE.md`) are updated, and the reply ends with the pull and `lab-run` commands, each in its own
`bash` block.

## 9. Decision rules

| Observation | Next step |
|---|---|
| M0: one fixed communication policy is best for every card | Messages carry partner-independent value only. Raise `msg_cost` or lower the view radius so that reports and queries matter; rerun M0. |
| M0: `always_query` without knowledge ≈ `best_response_comm` | Asking replaces knowledge. Raise `msg_cost`, or make answers cover only the current job, not the next. |
| M2: `interview_once` ≈ `memory_fb` | Self-report already gives the partner model. Disable habit-level answers or add the stated-vs-revealed layer; report the finding. |
| M2: messages fall and score falls | Under-communication. Check the unexposed query share; this is the stale-confidence failure PAHF reports. |
| M2: redundant query rate stays high under `memory_fb` | Knowing–doing gap in communication. A main finding, not a bug. |
| `swap_other` ≈ `memory_fb` | Not partner-specific; the claim reduces to generic coordination learning. |
| PARTNR: messages lower success relative to `B = 0` | Report it (a prior PARTNR dialogue study saw the same). Use budget curves, not `B = ∞` alone. |
| PARTNR: cards not distinguishable (classifier near chance) | Keep PARTNR as replication and transfer on fewer cards; main claims come from Overcooked. |

## 10. Out of scope

- weight updates (LLawCo's SFT, PACT's PPO and adapters);
- partners that change across days;
- the stated-vs-revealed layer (an extension, unless a §9 rule calls for it);
- more than two agents;
- ego–partner co-evolution;
- the human study.

## 11. Open points for SJ

1. Habit-level questions in an episode:
   - off, so that the channel covers the current task only (default);
   - on, with backstory-based answers.
2. Communication-style values, and how they are assigned to the 6 main cards.
3. `msg_cost` in Overcooked steps (set in M0).
4. Talk: implement in the fork (default) or port from LLawCo (AGPL-3.0-or-later).
5. The PARTNR held-out task category, and a PARTNR-native adherence event besides `on_request`.
6. Frontier ego: Astra, Opus 5.5, or both.
