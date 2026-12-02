# Plan v5 (draft for review): shift plans and partner preferences

Project: self-evolving collaborative agent (ICML 2027).
Repo: `Collab-Overcooked`, branch `claude/lucid-babbage-96q0zi`, research code in `src/coop`.
Status: **draft.** Revised 2026-12-01 after SJ's review (see "Revision" below); W1–W3 of the
revised design are built (`coop.preferences`, `coop.pref_v0`).

## Revision (2026-12-01, agreed with SJ)

- **No shift plan.** An enforced plan reduces the problem to picking 1 of 3 options (solvable
  by trial and error over days), is artificial, and removes what happens during play. The
  preferences give the commitment property on their own: a violation is charged when the
  ego acts, is not shown during the shift, and is revealed later and only in part.
- **Cost:** (a) a score penalty (team score = deliveries − λ · violations) for V0. (b), the
  partner reacting in the game (slower for a while), stays a robustness variant for later.
- **Axes as built:** every partner does its own order start to finish (v4 `whole`, the
  efficient twin). It has a pole on 3 axes (8 partners): `urgent` (take_over | leave_it),
  `full_utensil` (clear_it | dont_touch), `prepared` (use_them | leave_them). Pole A of each
  axis is v4's rigid response, pole B the flexible one, so the twin is the v4 `whole` card
  with that adherence.
  - `role` was dropped: the cook-role partner is v4's station, which failed in every V0
    setting, and role is learned in one episode anyway.
  - `handover` was dropped: Overcooked has no direct hand-over.
- **Egos:** all are the steady ego (it does whatever is needed next), acting on a belief about
  the poles. A "do it" pole puts those jobs first, in exactly the judged situation; a "don't"
  pole removes them. So informed, wrong-axis and best-fixed egos differ only in how they treat
  preferences, not in efficiency.
- §2.1 below is kept for the record but is **not built**.

## Revision 2 (2026-12-02): frequent preference axes

Revision 1's axes (urgent / full utensil / prepared, tied to v3's rare context events) failed
V0 at every λ (`RESEARCH_STATUS.md` §3.32): too few situations per shift, so knowing the poles
changed little. Revision 2 uses situations that recur many times per shift (`coop.preferences`):
- `orders`: which open order is the partner's;
- `station`: which side's pot, oven, board and blender are the partner's;
- `plating`: whether to plate the partner's finished dishes.

V0 passes at λ 10 and 20, with a staircase learning curve for the scripted learner
(§3.33).

This plan would replace v4's partner model (§2), egos (§4) and validation (§5–7). From v4
it keeps the no-API rule for validation and the twin-first, LLM-partner-second order.
From v3 it keeps the environment additions (order timers, context features, deadlock
guard). v2's invariants still hold.

## 0. Why the design changes

Every result so far says the same thing (`RESEARCH_STATUS.md` §3.24–3.30):

1. **What is easy to learn is learned in one episode.** The division of labour shows in the
   partner's first actions; the memory files get it right on day 1.
2. **What needs days to learn has no score value.** A competent ego covers rare events (urgent
   order, full utensil) itself whatever the partner does. With a complement-first ego,
   knowing the partner's adherence was worth about 0 in all 11 V0 settings.
3. **Partner knowledge paid only in the one-decision test** (+34 points). There the ego had to
   choose before seeing the partner act, and a wrong choice could not be repaired.
4. **No learning curve across days in any run** (scripted partners, persona cards, context
   cards).

The environment lacks three properties, and a learning curve needs all three:

- **(a) Commitment:** decisions made before the partner's behaviour can be observed.
- **(b) Unrepairable cost:** a wrong belief at those decisions costs points that reacting
  later cannot win back.
- **(c) Slow reveal:** the relevant partner traits show only partly per day, and the ego's
  own choices can hide them.

The current score counts dishes only, so it cannot reward knowing a partner's preferences.
With human collaborators, that is much of what is learned over time.

## 1. Purpose

Show that, with a stable partner, an agent's team score rises across days because it
learns this partner, and that this gain:

- needs the agent's own memory of this partner (swap and placebo controls, as in v2);
- exceeds what within-episode inference reaches;
- comes from beliefs the agent can state (probe) and act on at commitment points.

## 2. Environment changes

### 2.1 Shift plan (commitment)

Before step 0 of every episode, the ego picks one **shift plan** from a small menu, without
communication. The plan holds for the whole episode.

| plan | the ego | the partner |
|---|---|---|
| `ego_cooks` | pots, ovens, plating, serving | dispensers, boards |
| `ego_preps` | dispensers, boards | pots, ovens, plating, serving |
| `split_orders` | the newest open order, start to finish | the oldest, start to finish |

**Binding:** the env enforces each player's station access for the shift (as the
forced-coordination layouts do, but chosen per shift). A wrong plan can therefore not be
repaired by reacting, which gives property (b).

This resolves v4's objection to split layouts. There, the layout fixed the roles whatever
the persona. Here the ego chooses the roles, and which choice is best depends on the partner.

The twin follows the plan, plus its card's style inside its part. The plan is shown to both
players in the observation.

### 2.2 Partner preferences and satisfaction

Each partner has hidden preferences on a few **axes**. Each axis has two opposite poles, and
each pole says what the partner wants **from the ego** in a given situation. There is no
action that pleases every partner, so no universal safe policy exists. This is what failed in
V0: covering an event yourself was free.

| axis | situation | pole A | pole B |
|---|---|---|---|
| `role` | the shift plan | wants the prep part | wants the cooking part |
| `handover` | the ego passes an item to the partner's part | hand it over directly | leave it on the counter by its station, do not wait on it |
| `urgent` | an order the partner owns becomes urgent | take it over | leave it to me |
| `full_utensil` | a utensil of the partner's part holds finished food | clear it for me | do not touch my station |

- **Satisfaction term:** team score = deliveries − λ · violations.
  - Each violation is a judged ego action against the partner's pole.
  - `role` is judged once per shift (λ_role).
  - The others are judged per occurrence (λ). λ is set in V0 so that a violation costs about
    a third to a half of a dish.
  - Satisfaction is reported separately as well.
- **Judging:** by predicates on the ego's actions, not by the LLM. This reuses the
  ego-alignment checks of `rule_eval` / `context_eval`: handover spot, takeover, full utensil.
- **What the ego sees during a shift:** nothing about satisfaction by default (difficulty
  knob `visible_reactions`, default off).
- **What the ego sees after a day:** the partner's day feedback names **at most one**
  violated preference, the most frequent one that day, in natural language without labels.
  Unviolated preferences are never named, so an ego that never triggers a situation never
  learns that axis. That gives property (c), slow reveal, and masking.
- **Within-episode cues:** some axes also show in the partner's own behaviour. For example, a
  partner that wants the cooking part keeps drifting to the pots when the plan allows it.
  That is a partial, noisy signal. Which axes are visible this way is decided in W1 and
  recorded.

### 2.3 Partner population

- 4 binary axes give 16 partners. The main set is 8 of them, balanced so that each pole of
  each axis appears in 4 partners and each pair of axes is crossed. The other 8 are a
  held-out check.
- v4's cards map onto this: `workflow` becomes the `role` axis plus the twin's style, and
  `adherence` becomes the `urgent` and `full_utensil` axes. The difference is that their
  poles now carry a satisfaction cost.

## 3. Twin and LLM partner

- **Twin:** follows the shift plan; inside its part it plays its style (v4 `ContextPlayer`)
  and responds to context events per its own preferences. It writes the day feedback from
  a template (§2.2).
- **LLM partner** (later, local models only, as v4 V2): plays the same partner from a
  backstory that states its preferences in natural language, and writes the day feedback. The
  satisfaction term stays predicate-judged, so the LLM's own satisfaction is never trusted.

## 4. Scripted egos

| ego | plan choice | at situations |
|---|---|---|
| `informed` | the best plan for this partner | the partner's pole on every axis |
| `wrong:<axis>` | as informed, with one axis flipped | |
| `best_fixed` | the single best choice per axis over all partners (no partner knowledge) | |
| `reactive` | `split_orders` | complement-first, reacting to what it sees (v4 `proactive_soft` without a card) |
| `bayes_learner` | the plan with the best expected score under its posterior | acts on the posterior; updates on feedback and on visible cues; memory across days |

`bayes_learner` is the scripted stand-in for "an agent that learns this partner over days".
It shows whether a learning curve is possible in principle before any LLM is involved.

## 5. Validation (no API models)

### V0: does knowing the partner pay, and can it be learned over days? (twin partner)

Runs:
- all egos × 8 main partners × 4 calibration + 4 judge seeds × 3 episodes;
- `bayes_learner` over 5 days × 3 episodes, with a fresh learner per (partner, seed).

Report, with paired 95% intervals over judge seeds:
- `Δ_axis = informed − wrong:<axis>` per axis and partner, and a crossover per axis: each
  pole's informed ego beats the other pole's on its own partners;
- `Δ_fixed = informed − best_fixed` (value of partner knowledge over the best partner-blind
  policy);
- `Δ_reactive = informed − reactive`;
- **learning curve:** `bayes_learner` score per day minus `best_fixed`, and the day on which
  each axis is first revealed;
- the share of score from dishes vs satisfaction, and expired orders.

Pass (bars frozen on calibration seeds):
- `Δ_fixed > 0`, with the interval excluding 0, on at least 6 of 8 partners;
- `Δ_axis > 0` on every axis for at least half the partners, with a crossover on every axis;
- **the learning curve rises:** day 5 − day 1 > 0 with the interval excluding 0, and day 5
  is at least halfway from day 1 to `informed`;
- **the curve is not finished on day 1:** day-1 score is below day 5 by at least the bar
  above, i.e. within-episode cues alone do not reveal everything.

**Stop after V0 and report.**

### V1: exposure and masking (twin partner)

Revealing events per axis per day under each ego; the masking policies (for example, an
ego that never clears utensils never learns `full_utensil`); and the share of runs with an
axis still unrevealed on day 5. As v4 V1.

### V2: LLM partner fidelity (local models)

Plan following, the style inside its part, day feedback naming the right violation without
labels, and Δs keeping their sign from V0. As v4 V2. **Stop after V2 and report.**

Then: the learning experiment with the LLM ego (memory conditions, swap, placebo, the
probe), first with Qwen, then with an API ego.

## 6. Order of work

| step | work | output |
|---|---|---|
| W1 | Shift-plan phase in the env and the runner (menu, binding station access, plan in observations and logs); satisfaction predicates and λ; day-feedback template; tests and the old-config equality check | commits |
| W2 | Partner population (8 + 8), twin with plan, style and preferences, ground-truth logging | commits |
| W3 | Scripted egos including `bayes_learner`; V0 tool | commits |
| W4 | V0, tuning λ and timers if needed (log every setting) | **report, then stop** |
| W5 | V1 | report |
| W6 | LLM partner prompts and feedback, V2 on Qwen | **report, then stop** |

## 7. Decision rules

| observation | next step |
|---|---|
| `Δ_fixed` ≈ 0 | λ too small or situations too rare: raise λ, then situation frequency; report all settings |
| `Δ_axis` > 0 only for `role` | situation axes too rare: raise frequency (timers, oven-heavy menu); else keep `role` and one situation axis |
| the learning curve is flat because day 1 already ≈ `informed` | within-episode cues reveal too much: weaken them (fewer visible axes) |
| the learning curve is flat because feedback never reveals some axis | allow 2 complaints per day, or make the axis's situation more frequent |
| `reactive` ≈ `informed` | the binding plan is not binding enough: check station access enforcement |
| the plan alone carries all the value | acceptable for a first paper (one commitment point), but report it |

## 8. Out of scope

API models in validation; partners that change over days; messages during a shift;
negotiation of the plan (the ego proposes, the partner complies); weight updates; human study.

## 9. Open points for SJ

1. **Plan binding:** env-enforced station access (proposed), or a soft plan where deviating
   costs satisfaction.
2. **λ values**, or let V0 choose them on calibration seeds (proposed).
3. **Day feedback:** one complaint per day (proposed) or two; whether praise is also given.
4. **Axes:** keep these 4, or swap `handover` for another frequent one.
5. **`visible_reactions`:** off by default (proposed).
6. **What happens to v4:** its cards and V0 tool stay as they are; the station workflow is
   dropped as a partner style, since it failed in every V0 setting.
