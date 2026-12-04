# Research status: partner modelling (ToM) and memory in Collab-Overcooked

Last updated: 2026-11-12 (branch `claude/lucid-babbage-96q0zi`; probe rules changed 2026-11-12, see §5).
How to run everything: [`docs/coop-setting.md`](docs/coop-setting.md).

## 1. Question

Can an LLM agent learn about a **stable human partner by watching them**, over several days of
play, and use that to cooperate better? Specifically: do **ToM prompting** (describe the partner
before acting) and **memory across episodes** (reflect after each episode, keep the notes)
improve teamwork, and is the gain about **this partner** or just general skill?

## 2. Setting

- **Environment:** Collab-Overcooked's env (multi-step recipes: cut / cook / bake / stir; 30 tasks)
  with OvercookedV2-style changes: both agents have the **same abilities**, there are **no messages**,
  and orders arrive continuously.
- **Episodes and days:** one episode = 300 steps with a seeded stream of orders. Delivering an order
  gives +20; a wrong delivery costs −20. A run = the same partner for 5 days × 2 episodes. The agent's
  memory carries over across episodes and days.
- **Maps:**
  - `new_env`: the original split kitchen, where roles are forced (agent: pot, oven, serving; partner:
    dispenser, chopping board, blender, dishes);
  - `open_env`: an open kitchen with one of each station;
  - `open2_env`: an open kitchen with two of every utensil.
- **Partner:** a scripted simulated human, `coop.partner.SimulatedHuman`, with stable traits.
  - **Original types:** `steady`, `prep_first`, `serve_first`, `slow`, `sloppy` (slips), `flaky` (abandons).
  - **Added 2026-11-10:** `yielding`, `avoids_board`, `leaves_unfinished`. These replaced
    `sloppy`/`flaky` in the default lists; both are still defined.
  - **Order habits, added 2026-11-12** (`ORDER_PERSONAS`; only visible with several open orders):
    `oldest_first`, `newest_first`, `favourite_dish` (baked_carrot_soup), `repeats_dish`. Each
    commits to one open order until it is delivered. Every other type does whatever is needed
    next, oldest order first.
- **Agent:** Qwen3.8-27B via vLLM (temperature 0, thinking off). It uses Collab-Overcooked's actions,
  which an executor turns into moves. It sees only public information: the map, the recipes, the
  orders, utensils, counters, both players' positions and held items, and the actions the partner
  completed. It never sees the partner's type or true jobs.
- **Conditions:**

  | condition | what the agent does |
  |---|---|
  | `direct` | chooses actions only |
  | `tom` | describes the partner before each action |
  | `memory` | reflects after each episode; its notes are shown in later episodes |
  | `tom_memory` | both |
  | `tom_memory_swap` | gets the notes `tom_memory` built with a **different** partner |
  | `tom_memory_placebo` | gets neutral notes of the same length, with no profile |

- **Measures:**
  - score minus a scripted reference ego on **identical orders** (removes how hard a day's orders are);
  - paired differences with standard errors over **runs** (persona × seed);
  - a partner probe after each episode: trait labels plus prep/cook/serve shares, scored against
    the true persona (rules in `docs/coop-setting.md`, "Probe rules");
  - division of labour: each player's stage mix, and an overlap index (100 = same mix, 0 = fully split).

## 3. Results so far

All LLM numbers: Qwen3.8-27B, 300-step episodes, 5 days × 2 episodes, ego in slot 0.

### 3.1 Split map, before and after fixes (`days_llm`, `days_llm_v2`; 6 personas × 2 seeds)
- **Before the fixes:** the agent kept trying the partner's stations; 30–40% of `direct`'s replies were invalid.
  - **Fix 1:** a reaching/hand-over rule was added to the prompt; invalid replies fell 50–60%.
  - **Fix 2:** movement fixes.
- **v2, mean over days (score minus reference):** `direct` −29, `memory` −23, `tom` −25,
  `tom_memory` −10 (days 2–5: −6 to −10).
  - **tom_memory vs direct:** +19.0 ± 3.4 (episode-level SE).
- **The probe was flat:** preference was always "prep", because the map forces it. "Slow" and
  "abandons" were never detected.

### 3.2 Open maps, no controls (`days_llm_open`, `days_llm_open2`)
- **Effects vs `direct` are smaller:**
  - `open_env`: `tom` +6.5, `memory` −0.5, `tom_memory` +7.8;
  - `open2_env`: `tom_memory` +10.3.
- **No learning trend across days.**
- **Preference becomes observable:** `tom_memory` identified `serve_first` 1.00 (direct 0.45).

### 3.3 Memory controls, split map (`days_ctrl_split`; 6 original personas × 2 seeds, run-level SE)

| comparison | result |
|---|---|
| tom_memory − direct | +22.8 ± 6.4 |
| swap − tom_memory | **+0.5 ± 2.1** (no loss) |
| placebo − tom_memory | −8.7 ± 3.3 |

**Conclusion:** with fixed roles, the memory gain is **general skill**. Notes about any partner work.
The agent learns to wait for hand-overs: longer waits, ended by partner actions, fewer calls.

### 3.4 Memory controls, open kitchen (`days_ctrl_open`, then `days_ctrl_open_rep` with 4 seeds and the current code)

| comparison | first run (2 seeds) | replication (4 seeds) |
|---|---|---|
| tom_memory − direct | +13.2 ± 3.1 | **+12.0 ± 2.9** |
| swap − tom_memory | −7.3 ± 2.9 | **−5.6 ± 1.9** |
| placebo − tom_memory | −5.3 ± 3.5 | **−4.5 ± 2.2** |

- **About half of the gain needs notes about this partner.** Swap and placebo end at about the same
  level as `tom` alone.
- **The loss sits on the preference partners.** swap − tom_memory: `prep_first` −15, `serve_first` −11,
  others −1 to −3.
- **The probe agrees:** `serve_first`'s preference was recognised 0.85 with its own memory, vs
  0.25–0.40 otherwise.

### 3.5 Division of labour (open replication; the `serve_first` part did not replicate, see §3.9)
- **`serve_first`:** the overlap fell from 75 (`direct`) to **55** (`tom_memory`), −19.4 ± 3.5.
  - swap: +8.9 ± 2.3 vs `tom_memory`; placebo: +8.5 ± 2.1.
  - The partner's serving share rose from 36% to 57%, and the agent's serving fell from 21% to 15%.
  - **The agent hands serving over to a partner who prefers it**, and this is partner-specific.
    Probe, behaviour and score agree.
- **`prep_first`:** the overlap fell 7.0 ± 2.4, but the swap gives the same, so this part is not
  partner-specific. The agent still competes for prep work (28–31% vs the scripted reference's 17%).
- **No-preference partners:** no change, as expected. With memory the agent acts less (e.g. 72 → 49
  actions per episode with `steady`) and scores better.

### 3.6 Value of knowing the partner (`coop.voi`, scripted egos, no LLM)
- **Method:** best scripted ego for this partner minus best average ego. Chosen on seeds 0–7,
  re-measured on 8–15.
- **One order, full view:** at most +7.5 on all maps. A reactive "do what's needed" policy is near-optimal
  against every partner type.
- **Several open orders and/or a partial view:** almost all gains vanish on the new seeds. The one
  consistent case is `slow` on `open2_env` with 2 orders and radius 2: +22.5 on the selection seeds,
  +40 on the new seeds.
- **This is a lower bound.** No scripted policy predicts the partner, and every partner type above
  serves the oldest order first.
- **Order habits** (2 open orders, 8 + 8 seeds; `--ego-set`):
  - **Flexible egos** ("do whatever is needed next"): value about 0 against every habit.
  - **Egos that commit to one order** (closer to an LLM planning its own order): the right order
    depends on the partner. On `open2_env`, full view: `commit_newest` 180 with `newest_first` vs
    217.5 with `oldest_first`, and `commit_oldest` the reverse.
  - **Re-measured value of the commit set:** `open2_env` radius 2: `newest_first` +35,
    `oldest_first` +25; full view: `newest_first` +17.5; `open_env` about 0 (one utensil of each
    kind: both orders compete for it).
  - Preliminary (8 seeds); the 16-seed screen is the next run.

### 3.7 Partial view vs full view, order habits (`days_orders` vs `days_orders_full`, 2026-11-13)
Setting: `open2_env`, 2 open orders, `ORDER_PERSONAS` × 4 seeds (20 runs), 5 days × 2 episodes,
all six conditions. A = radius 2, B = full view; otherwise identical. `coop.compare`, SE over runs.

| contrast | partial (A) | full (B) | change A − B |
|---|---|---|---|
| tom − direct | +2.9 ± 3.5 | −1.8 ± 1.9 | +4.7 ± 4.0 |
| memory − direct | +2.7 ± 3.2 | −1.2 ± 1.9 | +3.9 ± 3.7 |
| **tom_memory − direct** | **+10.6 ± 3.6** | −0.8 ± 2.5 | **+11.4 ± 4.3** |
| tom_memory − tom | +7.7 ± 3.8 | +1.0 ± 2.4 | +6.7 ± 4.9 |
| swap − tom_memory | −5.8 ± 4.4 | +6.4 ± 3.0 | −12.2 ± 5.4 |
| placebo − tom_memory | −7.1 ± 4.3 | −1.4 ± 3.2 | −5.7 ± 5.7 |

- **Partial view makes tom_memory useful.** With a full view, ToM + memory does nothing here
  (−0.8). With a partial view it gains +10.6, and neither ToM nor memory alone does (+2.9, +2.7).
- **Partial view costs the LLM more than the scripted reference.** Score minus reference falls
  from −21 to −40 for `direct`, but only from −22 to −29 for `tom_memory`. tom_memory recovers
  about 11 of `direct`'s 18-point loss.
- **Partner-specific? Not established.**
  - With a partial view, swap and placebo both lose about 6–7 vs tom_memory; neither loss is
    significant alone.
  - The −12.2 change is half driven by swap doing *better* than tom_memory with a full view
    (+6.4 ± 3.0).
  - The largest gains and swap losses are on `steady` (no fixed habit; +22.5 ± 4.3 tom_memory −
    direct change) and `favourite_dish` (+19.5 ± 9.3). So the gain is not specific to order habits.
- **The probe never identifies the order habit:** `orders` accuracy 0.17–0.21 in every condition
  and both views. That is the level of one fixed answer right for one of the five partners.
- **Behaviour** (`coop.analyze` order-habit table; "ego newer" = share of the ego's deliveries that
  skipped an older open order; differences in percentage points, SE over 4 runs per partner):
  - **Partial view, tom_memory − direct, ego newer:** `oldest_first` +5±3, `favourite_dish` +10±4,
    `repeats_dish` +14±0 (all three usually work on the oldest order), but `newest_first` −2±3 and
    `steady` −1±5. The direction fits each partner's habit: take the newer order when the partner
    takes the older one.
  - **Partial view, swap − tom_memory:** the change reverses, towards the donor's habit. Notes about
    a `newest_first` partner give `favourite_dish` −10±6 and `repeats_dish` −10±4; notes about an
    `oldest_first` partner give `newest_first` +5±4. This is the clearest partner-specific signature
    so far, but small and based on few runs. Placebo is mixed (−6 to +4).
  - **Full view:** ToM alone makes the ego take newer orders with *every* partner, including
    `newest_first` (+8±2) and `steady` (+14±2). tom_memory is the same (+11 to +26), and swap
    matches it. That is a general strategy, not a response to the partner, and it does not raise
    the score.
  - **Favourite dish, full view only:** tom_memory leaves the carrot soup to `favourite_dish` (ego
    share 12% vs 19% for `direct`, −9±3). Swap (+9±2) and placebo (+15±6) undo it, so it is
    partner-specific, but the score does not improve. With a partial view there is no such effect
    (−3±12): the ego rarely sees the partner working on the soup.
  - **The score gain is not explained by order choice.** The largest partial-view score change is
    with `steady` (+22.5), where order choice does not change.
- **The probe never names a habit:** the answer to `orders` is "no fixed habit" for every partner, in
  every condition and both views. Behaviour adapts a little; the explicit report does not.
- **Open questions:**
  - Where does the partial-view gain come from? Check the decision stats and the division of labour
    of the two folders.
  - Does the ToM text track the partner's order? Score the `tom` "partner" sentences against the
    dish the partner was really working on (offline, from `partner_truth.json`).

### 3.9 Open kitchen, third run with the fixed probe (`days_probe_open`, 2026-11-13)
Same setting as `days_ctrl_open_rep`: `open_env`, 1 order, full view, 7 default personas × 4 seeds.
The code differs: the new probe has a pace line and new options, which also changes the reflection.

| comparison (run SE) | ctrl_open (2 seeds) | ctrl_open_rep | **probe_open** |
|---|---|---|---|
| tom_memory − direct | +13.2 ± 3.1 | +12.0 ± 2.9 | **+13.9 ± 2.0** |
| tom − direct | | | +8.4 ± 2.5 |
| memory − direct | | | −3.1 ± 2.2 |
| swap − tom_memory | −7.3 ± 2.9 | −5.6 ± 1.9 | **−4.6 ± 2.2** |
| placebo − tom_memory | −5.3 ± 3.5 | −4.5 ± 2.2 | **−4.6 ± 1.9** |

- **The score result replicates a third time.** ToM gives about +8. Memory adds about +5 on top,
  but only with the agent's own notes: swap and placebo fall back to the `tom` level.
- **Which partners show the swap loss changes between runs** (per persona SE 4–7):
  - this run: `slow` −14.5, `leaves_unfinished` −12.5, `prep_first` −11;
  - before: `prep_first` −15, `serve_first` −11.

  `prep_first` is the only partner with a swap loss in both runs.
- **The `serve_first` hand-over did not replicate as partner-specific.**
  - The overlap still falls (direct 74.7 → tom_memory 61.5), but `tom` alone does the same
    (62.6), and so do swap (59.6) and placebo (60.8).
  - Here the hand-over comes from ToM, not from memory about this partner.
  - `prep_first` now shows a small partner-specific split instead: overlap swap +3.3 ± 0.9 and
    placebo +4.7 ± 1.0 vs tom_memory. It showed none before.
  - So partner-specific division of labour is not robust across runs.
- **Probe with the new rules:**
  - **speed works:** `slow` is recognised 0.88–0.97 (pace line 0%), and the preference partners are
    now "normal" (`prep_first` 1.00, `serve_first` 0.88–1.00);
  - **avoids:** `avoids_board` is recognised 1.00, even by `direct`. But `serve_first` and `slow` are
    often said to avoid the board, and they may really not use it (scored against the trait, not
    behaviour);
  - **commitment** (`leaves_unfinished` 0.00–0.07) and **gives_way** (`yielding` 0.00) are never
    detected;
  - **prefers:** `prep_first` 0.95–1.00, `serve_first` 0.38 (direct) → 0.68 (memory, tom_memory).
    Partners with no preference are often called "cook";
  - **swapped notes carry over into the probe:** with notes from the `slow` partner, `serve_first`
    is called slow (speed 0.17). The answers lean on memory, not only on the episode.
- **How the gain arises (decision stats):**
  - **ToM makes the agent act less and wait more.** Wait share: `direct` 12–20%, `tom` 16–41%,
    `tom_memory` 15–47%. Agent actions with `steady`: 71 (`direct`) → 50 (`tom_memory`), close to
    the scripted reference (46).
  - **Fewer invalid replies:** `direct` 760, `tom` 807, `tom_memory` 491. With `tom_memory`, more
    waits end early because the partner acted (6 per episode with `steady` / `prep_first` /
    `yielding`, vs 0 for `direct`).
  - **The cost:** waits that ran their full length while finished food was ready rise from 6–9
    (`direct`) to 11–15 (`tom_memory`).
  - **Orders finish faster with tom_memory** (steps per order): baked_carrot_soup 50.6 → 46.0,
    stew 50.0 → 48.2. The scripted reference makes the stew in 38.8.
  - So much of the gain is the agent getting in its partner's way less. Only the part that needs
    the agent's own notes (about +5) is a candidate for partner modelling.
  - **`slow` barely completes any actions** (3–5 per episode, the reference too), so it is almost
    an absent partner on this map. `tom_memory` gains +15 with it and swap loses that (−14.5). The
    likely lesson in the notes is "do everything yourself".

### 3.38 Messages on the preference (learning) partners; one message = one step (2026-12-04)
SJ's two changes: a message costs exactly one action (`msg_cost` 1), and the channel moves onto
the preference partners of §3.33/§3.36, where Qwen showed partner-specific learning.

**Built** (`docs/coop-setting.md`, "Messages on the preference partners"):
- **Preference twin:** answers "what are you working on?" with its order, its next step and the
  utensil it uses. That reveals its orders and station poles, never plating. Communication
  style is `reporter` or `responder` (`balanced`: 4 of 8 partners each, two per pole);
  requests are `keeps` or `complies`.
- **LLM ego actions:** `ask_partner()`, `tell_partner(<dish>)`, `request_partner(<dish>)`, one
  step each.
- **LLM ego observation and memory:** a `Messages` block in the observation, messages in the
  episode notes, and a `## Communication` section in the daily file.
- **Runner:** a `messages:` block (budget per condition). Message counts go into each summary,
  `messages.jsonl` and the learning report.
- **Config:** `configs/coop/days_pref_comm.yaml`, with a `memory_fb_b0` silent control.
- **Format:** the messages are our own action-style macros, not the original benchmark's
  chef–assistant dialogue.
- **Old configs are unchanged** (mock equality check, including days_pref and pref_v0).

**PM0 (`coop.pref_comm`, scripted, responder partners, cost 1, radius 2, λ 10, 4 calibration +
4 judge seeds × 3 episodes; best_fixed = `you_oldest_home_right_plate_mine`):**
- **Asking pays where the blind belief is wrong.** On the 4 home_left partners, `fixed+ask` −
  `best_fixed` = +52 to +87 (interval > 0 on 3); on the 4 home_right partners it is −16 to +1.
  The mean is +27.
  - The asker learns the station side from the answers and cuts violations from 11–19 to 4–8
    per episode.
- **Knowing beats asking:** `informed − fixed+ask` > 0 on 6 of 8 partners (mean +55). Plating
  cannot be asked about, and asking costs steps.
- **An informed ego should stay silent:** `informed − informed+ask` = +16 on average (about 20
  messages per episode).
- **Checks:**
  - 2 of 3 pass.
  - "d_ask > 0 on 6 of 8" fails, because asking only helps where the blind belief is wrong.
    That is the partner-specific crossover the comm plan needs (ask when blind, stay silent
    when the partner is known), not a defect. The check is left as it was set.
- **Fix during the build:** the first version of the scripted asker also read the partner's
  order from every answer. That inference is biased: the partner leaves the ego's order to it,
  so its answer says nothing about its preference while the ego works on an order. It
  corrupted even the informed asker's beliefs (d_cost +31). It now reads the order only while
  it is itself on no order.
- **What this predicts for the LLM run:** a memory ego should ask on day 1 and ask less on
  later days, with equal or higher score. `memory_fb_b0` shows what memory reaches without the
  channel.

**M0 rerun at cost 1** (the §3.37 pilot cards, radius 2, 8 judge seeds; it also includes the
twin's new answer timing): **1 of 3 checks** (2 of 3 at cost 5).
- **Passes:** the best fixed policy still differs between the cards (always query vs always
  request).
- **Δ_comm** is +15.8 [−5.6, +37.3] on the responder card and −5.0 [−22.8, +12.8] on the
  reporter card.
- `best_response_comm − steady+always_query`: +25.0 [+1.8, +48.2] on the responder card and
  +10.8 [−8.4, +30.1] on the reporter card.
- **Why it drops:** at one step per message, always querying costs little (about 21 queries,
  about 16 of them redundant, about 20 steps), so the fixed policies come close to the suited
  one. This is the §9 rule "asking replaces knowledge" (its remedy, raising `msg_cost`, is set
  aside because one message = one action is SJ's choice).
- **On the preference partners** at the same cost, asking always still loses to asking when
  needed (PM0: `fixed+ask_always` ≤ `fixed+ask` on 6 of 8 partners). Knowing beats asking on
  6 of 8.

### 3.37 Plan v5 comm (Overcooked track), O1–O2: message channel built, M0 at 2 of 3 checks (2026-12-03)
Plan: `docs/COMM_PARTNER_PLAN_v5.md` (only its Overcooked steps here).
- **O1:** the channel, comm cards (style × adherence × communication, `on_request`), the twin's
  message policy and the scripted communication egos. Old configs are unchanged (mock
  equality check).
- **O2, M0:** 2 pilot cards, twin partner, 4 calibration + 8 judge seeds × 3 episodes.

Sweep of message cost 2 / 5 × view radius 1 / 2 (each run in `outputs/m0/`):
- **Best setting, cost 5 and radius 2: 2 of 3 checks.**
  - The best fixed policy differs between the cards: always query for
    `independent_rigid_responder`, always request for `collaborative_flexible_reporter`.
  - `best_response_comm` beats messages without knowledge (`steady+always_query`) on both
    cards (+38 [+24, +53], +43 [+34, +51]).
  - Δ_comm > 0 on the responder card (+46 [+28, +64]); on the reporter card it is only
    +9 [−5, +23].
- **Why the reporter card fails Δ_comm:** the policy that suits it (request) is itself one of
  the fixed policies. Δ_comm against the best fixed policy for that card is then about 0 by
  construction.
  - Against the best partner-blind policy (one fixed policy for both cards), the suited policy
    gains +17.5 and +8.3.
  - Requests to the flexible collaborative partner are worth little: a partner that joins the
    ego's order wastes little.
- **Radius 1:** lower scores, wider intervals; the best fixed policy differs between cards, but
  neither Δ_comm passes.
- **Queries pay with a silent partner when they are timely.** Always querying costs 20–40
  points; `best_response_comm` sends about 3 queries per episode, none redundant.

### 3.36 First Qwen learning result on preference partners (`days_pref`, 2026-12-03)
Qwen ego, the preference twin, 8 partners × 2 seeds, 5 days × 3 episodes, team score =
deliveries − 10 × violations.

**Interaction episodes, condition minus `tom_struct` (paired over 16 runs):**

| condition | day 1 | day 2 | day 3 | day 4 | day 5 | days 1–5 |
|---|---|---|---|---|---|---|
| memory_fb | +1 ± 7 | **+94 ± 10** | +67 ± 18 | +68 ± 17 | +97 ± 17 | **+66 ± 10** |
| oracle | +68 ± 17 | +95 ± 9 | +72 ± 18 | +66 ± 17 | +64 ± 23 | +73 ± 11 |
| swap_other | +6 ± 10 | −42 ± 16 | −13 ± 11 | −31 ± 16 | +10 ± 14 | **−14 ± 7** |

- **Partner-specific learning across days, for the first time in this project.**
  - `memory_fb` is equal to `tom_struct` on day 1 (no memory yet). From day 2 it is +94,
    at the oracle's level.
  - The opposite partner's memory makes things worse than no memory (−14), so
    `memory_fb` − `swap_other` is about +80.
  - Positive for 8 of 8 partners (+23 to +132).
- **The mechanism is one axis, learned from one complaint.**
  - Station violations fall from 6.3 to 1.2 per episode after the day-1 feedback, which
    named the station for most runs.
  - Order violations change little (4.2 → 3.7) and plating not at all (about 1.5). Even the
    oracle leaves orders (3.1) and plating (1.4) high.
  - So Qwen acts on "don't use pot0 …" (a named utensil), not on "take the newest order" or
    "plate my dishes", even when told up front. That is a knowing–doing gap, and why the
    curve is one step rather than a staircase.
- **Probe:** `memory_fb` 42% → 73–77% from day 2.
- **Held-out episodes** (frozen memory, the same episodes every day), condition minus
  `tom_struct`, days 1–5:
  - `memory_fb` +49.5 ± 10.7 (day 0 −23, day 1 +35, day 2 +58, day 3 +60, day 4 +53,
    day 5 +42);
  - `oracle` +65 ± 17;
  - `swap_other` −61.4 ± 12.0, and `swap_other` − `memory_fb` −110.9 ± 9.0, negative for all
    8 partners.
  - In the first run `swap_other` looked as good as `memory_fb` (+60). That was an artefact:
    its held-out episodes ran on its day-end file, which its own partner's feedback had
    already corrected. Rerun with `memory_source.eval: donor` (held-out and probe on the
    donor's file; `outputs/days_pref_swapeval`, interaction episodes copied unchanged).
  - With the donor's file, station violations are 10–12 per episode (`tom_struct` 6.4,
    `memory_fb` about 2).
- **Probe with the donor's file:** `swap_other` 2–8% correct, far below chance (33%). It
  confidently answers for the opposite partner: the files carry partner-specific knowledge,
  and the ego acts on it.
- **Day 0:** the memory conditions start 14–23 below `tom_struct` before any memory exists
  (the daily-memory prompt costs something), as in the earlier pilots.

### 3.35 Single agent vs collaborative agent (`coop.solo`, 2026-12-02)
The same episodes are played solo (an idle cook in the partner slot) and with a working
partner, without partner learning. Scripted steady ego, 16 seeds, `days_pref` kitchen and
timers:

| setting | return | success rate | delivered |
|---|---|---|---|
| solo | 78.8 ± 3.9 | 62.0% | 5.0 |
| with the steady partner | 168.8 ± 3.6 | 80.8% | 8.4 |
| with pref `you_oldest_home_right_hands_off` | 158.8 ± 8.7 | 78.4% | 8.1 |
| with pref `you_newest_home_left_plate_mine` | 111.2 ± 6.0 | 70.9% | 6.0 |

Collab − solo with the steady partner: +90 [+82, +98] return, +18.7 [+16.4, +21.0] points of
success. A partner roughly doubles the return. With the `plate_mine` twin the gain is smaller
(+32): it leaves its dishes to an ego that does not know it should plate them. The LLM ego
run is next (GPU).

### 3.34 Qwen learning experiment on preference partners: built, not yet run (2026-12-02)
`configs/coop/days_pref.yaml`:
- **Partner and score:** the preference twin as partner (8 personas × 2 seeds); team score =
  deliveries − 10 × violations.
- **Feedback and probe:** template day feedback naming one violated preference; knowledge
  probe with one question per axis.
- **Conditions:** `tom_struct`, `memory_fb`, `latest_fb`, `swap_other` (opposite partner's
  memory) and `oracle`.
- **What the ego knows:** that preferences exist and cost points, but not which. It never sees
  violations during a day.
- **Checks:** mock-backend test of the whole pipeline (scores, feedback into the day-end
  consolidation, probe, oracle prompt, no leakage into ego logs); old configs unchanged
  (mock equality check).

### 3.33 Plan v5 revision 2 (frequent preference axes): V0 passes at λ 10 and 20 (2026-12-02)
New axes, each recurring many times per shift, with opposite poles:
- `orders` (`you_newest` | `you_oldest`): which open order is the partner's;
- `station` (`home_left` | `home_right`): which pot, oven, board and blender are the partner's;
- `plating` (`plate_mine` | `hands_off`): whether the ego should plate the partner's finished
  dishes.

The partner is the `whole` twin acting on its poles. Egos are the steady ego acting on a
belief. The learner gets noisy cues (station side 0.85, order choice 0.7) and the day
feedback, which names one violation per day; plating is revealed only by feedback.
Run: slack 2.0, window 15, 4 + 4 seeds × 3 episodes, learner 5 days × 3 episodes
(`outputs/pref_v0_r2/s2.0`).
- **Situations per episode:** 10–12 loads, 30–40 steps on orders, about 4 partner dishes.
  A wrong belief costs 10–12 station violations, 5–7 order switches, 2–3 plating violations.
- **λ = 10: all 7 checks pass.**
  - Δ_fixed > 0 on 7 of 8 partners (+33 to +186).
  - Every axis has value with a crossover: orders +43 to +130, station +106 to +152,
    plating −15 to +38.
  - Learner by day: 49.5 → 87.9 → 97.0 → 101.2 → 104.3 (informed 104.7; best fixed 19.2).
    Day 5 − day 1 +54.8 [+36.6, +73.0]. The informed policy is played 26% → 44% → 66% → 86%
    → 86% of episodes.
- **λ = 20:** all pass (day 1 −12.7 → day 5 96.0). **λ = 5:** plating alone has too little
  value.
- **The curve is a staircase driven by the feedback.** Day-1 feedback names station or
  orders; from day 2 it is mostly plating. Station is largely learned from cues within day 1;
  plating only from feedback, on days 2–4.
- **A first run had a learner bug:** noisy order cues overwrote what the feedback had said, so
  the curve fell after day 2. Fixed: an axis the feedback named is no longer moved by cues.
  The fixed run is the one above.
- **Caveats:** the learner is scripted. The score includes a designed satisfaction penalty
  (design choice (a); in-game consequences (b) remain the robustness variant).

### 3.32 Plan v5 V0 (preferences, no shift plan): fails at every λ (2026-12-01)
Built: `coop.preferences` (8 partners, satisfaction judge, day feedback) and `coop.pref_v0`
(steady-based egos with right / wrong / fixed beliefs, reactive set, scripted Bayesian
learner). Run: slack 2.0, θ 25, window 20, λ 10 / 20 / 40, 4 + 4 seeds × 3 episodes; learner
5 days × 3 episodes (`outputs/pref_v0/s2.0_t25`). 0 of 7 checks at λ 10 and 40, 1 of 7 at λ 20.
- **Situations are rare:** about 0.5–1.5 per episode per axis (prepared items up to 5 with
  some partners). So violations are rare too: 0.4–1.9 per episode, even for wrong beliefs.
- **Knowing the poles does not lower violations:** the informed ego violates as much as the
  best fixed policy, or more (e.g. 1.92 vs 1.08). With a 2-cell view it often does not know
  which pot or item is the partner's, and its "do it" responses cost deliveries.
- **Δ_fixed ≤ 0 on 7 of 8 partners at every λ.** One partner-blind policy (take over urgent
  orders, never touch the partner's food or prepared items) is as good as any informed one.
- **Per axis, only `urgent` has value with one partner** (+42 [29, 54] at λ 10); `full_utensil`
  is positive for the "don't touch" partners and negative for the others.
- **The learner's curve does not rise** (day 5 − day 1 −12 ± 11 at λ 10). On day 1 it plays the
  best fixed policy; what it learns later moves it to cards that score worse.
- **Reading:** tying preferences to v3's rare context events repeats the v4 problem. With a
  few occurrences per episode, the satisfaction difference is smaller than the noise in
  deliveries. A preference axis needs a situation that recurs many times per shift, with a
  response the ego can carry out reliably. Next: proposal to SJ (frequent-situation axes,
  one complaint per day, so the curve is a staircase over days).

### 3.31 Direction (2026-12-01): plan v5 drafted, not approved
After the soft-ego V0 at slack 1.25 / expiry 40 (also 1 of 5 checks; expiries 4–6 per episode
make the intervals ±50–120), we agreed the environment, not the tuning, is the limit:
Overcooked as used here has no commitment points, no unrepairable cost and no slow reveal, so
partner knowledge either shows in one episode or is free to do without. Draft:
`docs/SHIFT_PREFERENCE_PLAN_v5.md`. It adds a binding pre-shift plan and hidden partner
preferences on opposite poles, scored as a satisfaction term and revealed only partly by day
feedback; V0 includes a scripted Bayesian learner to check that a learning curve is possible.
Waiting for SJ's review.

### 3.30 V0 with a "complement first, then anything useful" best response (`--soft`, 2026-11-26)
Informed egos use policy `proactive_soft`: they do the card's complement first, and do
anything useful when there is nothing of their own to do. Two settings (slack 1.5 / θ 15 and
slack 2.0 / θ 25); still only 1 of 5 checks.

| card | Δ_reactive strict → soft (1.5/15) | Δ_adherence strict → soft | soft, 2.0/25: Δ_reactive / Δ_adherence | BR vs steady pair, soft 1.5/15 |
|---|---|---|---|---|
| prep_rigid | −12 → +12 | **+72* → −5** | +2 / −7 | −78 (strict −102) |
| prep_flexible | −22 → +20 | −23 → −8 | +32 / +8 | −85 (−127) |
| whole_rigid | +52* → +38 | +12 → −13 | +30 / −7 | −27 (−13) |
| whole_flexible | −2 → +20 | −2 → +28 | +25 / +13 | −13 (−35) |
| station_rigid | −12 → −55− | +18 → +17 | −55− / +22 | −157 (−113) |
| station_flexible | −23− → −70− | −10 → −2 | −45 / +7 | −157 (−110) |

- **Δ_reactive:** the soft best response turns it positive on every prep and whole card (+2
  to +38, intervals still include 0 with 4 judge seeds), and the prep teams score better.
  The strict complement was the cause.
- **Δ_adherence collapses to about 0 everywhere,** prep_rigid included (+72 → −5). Once the
  ego fills gaps, a wrong adherence belief costs nothing: the events are cheap to cover
  either way. The earlier adherence value existed only because a strict ego left contexts
  uncovered.
- **The station workflow is a poor partner here:** the soft ego's own loading collides with
  the station cook (−157 vs a steady pair), and the wrong-workflow egos beat the station best
  response (Δ_workflow −48 to −90).
- **Reading (plan §10, first row):** only the workflow has value, and it shows in one
  episode. Next per the plan: raise event frequency or cost (tighter slack with a higher
  expiry penalty), with the soft egos. Station: redefine or keep as workflow-only.

### 3.29 Plan v4 W0–W3: two-axis partners built; V0 fails in all 8 settings tried (2026-11-25)
Plan: `docs/STYLE_PARTNER_PLAN_v4.md`.
- **W0:** v3 W1–W2 all existed: timers with expiry, context features, duplication check,
  context rules without fallbacks, deadlock guard, twin context rules, proactive and reactive egos.
- **W1:** `batch_style.yaml` (6 main cards + `mixed`), the loader expansion, the `station`
  workflow, `not_identifiable` pairs (station × on_blocked / on_prep_ready), and twin logging.
  Twin adherence is 98–100% on every card. The backstories are drafts.
- **W2:** `coop.voi --v0`.

**V0 setting:** twin partner, scripted egos, `open_ing2_env`, 3 pilot dishes, 2 open orders,
radius 2; calibration seeds 0–3, judge seeds 4–7, 3 episodes each.

Δ = best_response minus the named ego, judge seeds, mean (* = 95% interval above 0, − = below):

| card | Δ_reactive | Δ_adherence | Δ_workflow | BR vs steady pair |
|---|---|---|---|---|
| (slack 1.5, θ 15) prep_rigid | −12 | **+72*** | +38*, +142* | −102 |
| prep_flexible | −22 | −23 | +15, +83* | −127 |
| whole_rigid | **+52*** | +12 | +80*, +147* | −13 |
| whole_flexible | −2 | −2 | +67*, +113* | −35 |
| station_rigid | −12 | +18 | +78*, −8 | −113 |
| station_flexible | −23− | −10 | +85*, −5 | −110 |
| mixed | −32− | +12 | +17, +132* | −110 |

Same picture in all 8 settings (slack 1.0 / 1.25 / 1.5 / 2.0 / 2.5, θ 15 / 25, expiry 20 / 40;
every run is in `outputs/v0/v0_tuning_log.jsonl`). Only "guards rare" passes; the other four
checks fail everywhere.
- **Workflow knowledge is worth a lot:** +40 to +150 against a prep or whole belief. Station vs
  whole is about 0.
- **Adherence knowledge pays for `prep_rigid` in every setting** (+58 to +120*), and for
  `mixed` at slack 1.0 / 2.0 / 2.5. For flexible partners the informed ego is not better, and
  is often worse (prep_flexible −8 to −47): handling the events yourself costs little when the
  partner handles them too. No crossover within any workflow.
- **The reactive `steady` ego beats best_response on prep and station cards** (Δ_reactive −12
  to −68): those teams score 100–180 below a steady pair. **Likely cause:** our best_response
  is a strict complement. It never does the partner's part, even when it has nothing else to
  do, so a strict hand-off workflow wastes the ego's time. A "complement first, then anything
  useful" best response is the obvious next thing to test (W2 design, not tuning).
- Tighter timers raise expiries (up to 7 per episode at slack 1.0) without creating
  crossover; looser ones lower them, and the pattern stays.
- **Open points:** the station cook plates (`STATION_PLATES = True`); `mixed` stays `prep`
  (prep_rigid has the largest adherence value).

### 3.28 Decision test by pair; recipe-guard learning run (`decision_urgent`, `days_ctx_guard`, 2026-11-23)
**Decision test, first choice by pair** (first move on the urgent order: told `keeps` /
told `takes` / no description):
- `boiled_potato_slices` urgent / `baked_carrot_soup` other (22 runs per description):
  95% / 0% / 0%. Qwen follows the description fully (effect +95 points).
- `boiled_carrot_slices` urgent / `baked_potato_soup` other (54): 41% / 52% / 0%. It does not
  follow it (effect −11).
- With no description it always starts on the older order, in both pairs.

So the pooled +20 hides one pair where Qwen uses the description perfectly and one where it
does not. The start-by-start breakdown and the `examples` stage (Qwen's first replies) were
added to look for the cause.

**Dishes, held-out episodes added:** the ego delivers `boiled_carrot_slices` itself in 53% of
its orders (27 of 374 expired), the best ego share of any dish. The commonest ego mistake by
far is boiling a whole potato (`boiled_potato`, on no menu): 884 wrong deliveries.

**Recipe-guard run** (`days_ctx_guard`; `tom_struct`, `memory_fb`, `oracle`; 2 cards × 4 seeds):
- **Cooking competence improved:** held-out orders completed 93–100% (pilot 81–89%), orders
  expired 0.6–0.8 per episode (pilot 1.4–1.7), ego invalid replies 1.3–1.6 per episode.
- **Held-out score vs `tom_struct`:** `memory_fb` +6.8 ± 14.3 (A +27.5, B −14.0), `oracle`
  +13.8 ± 15.0. Neither is significant.
- **Interaction episodes:** `oracle` −16.8 ± 8.2 vs `tom_struct`, worst on days 3–5;
  `memory_fb` −3.5 ± 4.6.
- **The card's wants lines are not used:** held-out alignment `oracle` − `tom_struct` −0.3 ± 3.9
  (in the pilot +7.6).
- Probe 44–53% (chance 33%); urgent / blocked contexts are still rare (on_urgent keeps 12.7
  opportunities over 5 days).
- **Reading:** removing recipe mistakes makes the ego finish its orders, but in the full game
  Qwen does not act on the partner's card (no alignment gain even when told it). In the
  decision test it acts on it only at a clean decision at step 0, and only in one pair.
  The card A+ / B− split of memory repeats the pilot, where the swap control showed it is
  not partner-specific.

### 3.27 API backends built (W1–W4 of `docs/API_BACKEND_PLAN.md`, 2026-11-20); smoke tests next
Backend types `openai` and `anthropic` next to the local vLLM one, with a registry
(`configs/coop/api/backends.yaml`: `astra`, `opus`), a price table, retries, a concurrency
limit shared across processes, per-call cost, and a budget stop that resumes cleanly
(`--max-cost`). `--ego-backend NAME` on `coop.days` and `coop.decision`, and `--partner-backend`
on `coop.days`. Smoke test: `coop.check --api NAME`. Usage and deviations are in
`docs/coop-setting.md`, "API backends".
- **Tests:** 18 new ones against a local fake server, no network: payloads, response parsing,
  retries (429 with Retry-After, 503, 529, no retry on 400 or a spend cap), the cross-process
  limit, cost arithmetic, budget stop and resume of a `coop.days` folder, a `coop.decision`
  stage with an API ego, the smoke report, and a scan of every written file for the key.
- **Old configs are unchanged:** the mock equality check matched 3,037 output files, including
  a decision-stage run.
- **Stop point (plan W4):** the next step is SJ's smoke tests on `astra` and `opus`; W5 fixes
  what they show, then the first-choice pilot.

### 3.26 One-decision test: the partner description changes the right action, Qwen half-follows it (`decision_urgent`, 2026-11-19)
Fixed starts with an urgent and a long order, a scripted twin that `takes` or `keeps` on urgent
orders, and the Qwen ego told the correct, swapped or no partner description
(`docs/coop-setting.md`, "One-decision test"). Horizon 150, urgent limits 50–85.
- **Screen:** 38 of 64 starts switch the better choice with the partner (`keeps` → take the
  urgent order, `takes` → the other one). `boiled_carrot_slices` / `baked_potato_soup`
  switches in 27 of 32, `boiled_potato_slices` / `baked_carrot_soup` in 11 of 32.
- **First choice** (from the report's table; the first decision comes before the partner acts):
  - with no description Qwen never starts on the urgent order (0 of 76): it takes the older
    order first and ignores the timer;
  - told `keeps` (take the urgent order yourself): urgent first 57%; told `takes`: 37%;
  - so any description pushes it toward the urgent order (+47 points), but the content moves
    it only +20 points (ideal +100).
- **Score** (38 starts each): partner `keeps`, correct 48.9 vs swapped 30.5 vs none 14.7;
  urgent order on time 68% / 39% / 13%. Partner `takes`, correct 53.7 vs swapped 58.9 vs
  none 61.6: the description sometimes makes the ego duplicate the urgent order.
- **Knowing the partner pays where Qwen's default is wrong:** +34 points with the `keeps`
  partner. This is the first setting where partner knowledge clearly moves the score.
- **Finishing:** after a right first choice the ego delivered the chosen order 82% of the
  time, but 84% of those episodes had a recipe error later (2.6–6.1 per episode; the most
  with the correct `takes` description, whose wants line says "prepare the next order").
- **The `dishes` table first missed the held-out episodes**, where the two held-back dishes are
  ordered; fixed. In interaction episodes the ego delivered `boiled_carrot_slices` wrongly 118
  times (it is not on that menu), so the ego makes it readily.
- **Verdict:** the ego follows the description only partly → benchmark a stronger ego on the
  same starts. Cooking is good enough to finish the chosen order (82%).

### 3.25 Recipe guard for a test run (`days_ctx_guard`, built 2026-11-19, not yet run)
The pilot's feedback and files were dominated by the ego's recipe and delivery mistakes (§3.24).
To test whether partner knowledge pays once those are removed, `recipe_guard: true` makes the
executor refuse loads that fit no needed recipe, useless starts and wrong deliveries
(`docs/coop-setting.md`, "Recipe guard"). `configs/coop/days_ctx_guard.yaml` = `days_ctx` with the
guard on ego and partner. Old configs are unchanged (mock check, 2,259 files). Read first:
`oracle` − `tom_struct` (interaction episodes) and `memory_fb` − `tom_struct` (held-out).
This deviates from the v3 setting (a guarded executor is not part of the plan).

### 3.24 Learning pilot on context cards: no learning effect (`days_ctx_pilot`, 2026-11-19)
**Setting:** Qwen ego and Qwen partner; cards A and B; 4 seeds; 5 days × 3 episodes plus 2
held-out per day; slack 2.5, θ 25; no start guard. Held-out score, condition minus
`tom_struct`, days 1–5 (mean ± SE over 8 runs):

| condition | score | per card | alignment (points) |
|---|---|---|---|
| `generic_memory` | −0.8 ± 17.3 | A +27, B −29 | +1.5 ± 3.5 |
| `memory_fb` | +1.0 ± 14.8 | A +24, B −22 | +3.3 ± 1.7 |
| `swap_other` | +2.2 ± 14.5 | A +27, B −22 | +2.6 ± 2.6 |
| `oracle` | **−27.5 ± 20.4** | A −13, B −43 | +7.6 ± 3.5 (A +14) |

- **No learning curve.** No condition rises over the days.
- **Interaction episodes are flat too:** `memory_fb` − `tom_struct` −1.0 ± 6.8.
- **Noise floor:** on day 0, before any memory exists, the memory conditions differ from
  `tom_struct` by −5 to −10 ± 16–20. Effects below about 30 points are not detectable with
  8 runs.
- **Knowing the card costs points.** `oracle` − `memory_fb` −28.5 ± 11.1. The ego follows the
  wants lines a little (alignment +7.6, card A +14) and loses score doing so.
- **Not partner-specific.** `swap_other` ≈ `memory_fb` (score +1.2 ± 6.6, alignment −0.7).
  The A+ / B− split is the same in all three memory conditions, so it comes from having
  notes at all, not from the partner.
- **The files carry the partner's card, but the ego does not use them.**
  - Knowledge probe on exposed rules: `memory_fb` 44–56%, `generic_memory` 59–62% (chance
    33%).
  - `swap_other` falls from 49% to 16% by day 5: it answers for the other card, as its file
    says.
  - This is the plan §11 row "knowledge acquired but not used".
- **Transfer table** (held-out completion, seen / unseen dishes): unseen dishes are completed
  more often in every condition, including `tom_struct` (81 / 89). Dish difficulty, not
  transfer.
- **Expired orders:** 1.4–1.7 per episode (reference 0.6). Partner adherence on held-out
  episodes: 69–81%.

### 3.23 After re-scoring: competence first (2026-11-18)
**Gate 1 re-scored with the fixed checks:**
- **Pass:** A `clears` 94%, A `continues` 81%, B `whole` 72%, B `keeps` 89%.
- **Fail:** A `prep` 58% (it cooks), A `takes` 65%, B `switches` 51%, B `waits` 67% (n = 6).
- These episodes predate the default-context reminders.

**Qwen pairs under the timers** (`coop.deadlines --from-folder outputs/value_ctx`, `tom_struct`):

| dish | limit | completed | expired |
|---|---|---|---|
| stew | 86 | 37 | 117 (76%) |
| potato slices | 72 | 93 | 72 (44%) |
| carrot soup | 102 | 113 | 51 (31%) |

The timers are much too tight for LLM players.

**Ego side of Gate 3** (`why --side ego`, oracle):
- **Recipe mistakes.** It often starts a pot with only the stew's potato, which makes
  `boiled_potato` (a valid recipe on no open order).
- **It ignores the wants lines.** With card A it still fetches and cuts (default context 64%
  aligned); with card B it works on B's order (47%).

**Changes:**
- **Start guard** (`useful_starts_only`): built, but **off** in all configs (user, 2026-11-18):
  recipe mistakes are the model's own behaviour and part of what is measured.
- **Timers:** ctx configs use slack 2.5 and θ 25; `days_ctx` regimes 1.75 / 3.0 / 2.5.
- **Gate 3 gains `oracle_cued`:** the wants line of the context that holds is also shown at the
  decision.

**Old configs:** identical (mock check).

**Next (user):** skip further gates and run the learning pilot (`days_ctx.yaml`).

### 3.22 First LLM gates on the context cards (2026-11-18)
**Gate 1** (`gate1_ctx`). Qwen partner, steady ego.
- **Distinctness:** 100%.
- **Adherence mostly 50–70%.**
  - Real breaches: the prep partner A cooks (it puts slices into pots), and B keeps preparing
    when prepared items wait (`switches`).
  - Check problems: moving prepared items counted as cooking; "ego on the urgent order" judged
    from the full state; B plating its own batch counted as clearing.
- **Competence:** the neutral Qwen partner scores only 18 with the steady ego (the scripted
  neutral partner: 137).
- **Twin:** 89–100%.

**Gate 2** (`gate2_ctx`). Qwen partner, scripted egos.
- **Proactive − best reactive:** A +2 [−73, +76], B −28 [−119, +63]. Fail.
- **Proactive − mismatched:** A +77 [+24, +129], B +20 [−43, +83].

**Gate 3** (`value_ctx`). Qwen ego.
- **Score:** `oracle` − `tom_struct` +8.8 ± 9.6; `oracle_mismatched` − `tom_struct` −6.9 ± 11.1.
- **Alignment does not move with the oracle** (−0.6 ± 1.5): the ego does not act on the
  wants lines.
- **Timers:** Qwen pairs lose about 3.9 orders per episode to expiry and score about 115 below
  the scripted reference. The timers (from scripted-pair times) are too tight for LLM players.

**Changes (2026-11-18):**
- **Checks:**
  - a prep partner breaks its card only by cooking or serving;
  - the ego's position is judged as the partner's view shows it;
  - a cook's own batch is not "clearing";
  - the `whole` partner's own order is the order it states (LLM) or takes (twin).
- **Twin:** its own batch is no reason to wait. Twin adherence 99–100%.
- **LLM partner:** reminders in the default context at the decisions where the card is at
  stake.
- **Tools:**
  - `persona_check why --side ego` (what the oracle ego does at each context);
  - `coop.deadlines --from-folder` (per-dish completed, expired and steps for LLM players);
  - `coop.days --slack`.

### 3.21 Plan v3 LLM experiments built (W4, Gates 1–3, learning pilot), 2026-11-17
**User's decision:** go on to the LLM experiments despite Gate 0. Scripted egos re-plan every
step, so they never commit before observing. The LLM ego decides in macro actions.

**Built:**
- the LLM partner on the context cards (reminders, the deadlock guard as a one-off prompt line);
- the twin and `context_ego` egos in the runner, and `oracle: other`;
- the configs `persona_gate1(_twin)_ctx`, `persona_gate2_ctx`, `persona_value_ctx` (Gate 3)
  and `days_ctx` (regimes, held-back dishes, 9 conditions including `generic_memory`);
- the context probe questions, `persona_check gate0` for runner folders, and expired / guard /
  transfer tables in `coop.learning`.

**Checks:** old configs are identical (mock); every new config runs with mock backends.

**Deviations from the plan:**
- Gates 1–3 and the pilot can run without Gate 0 passing (user).
- The guard for the LLM partner is a prompt line, not a scripted step.
- The reference times are those of the 5-dish menu for all ctx configs.

### 3.20 Plan v3 W1–W3: timers, context rules, Gate 0 fails (2026-11-17)
**Design reference:** `docs/CONTEXT_PARTNER_PLAN_v3.md` (replaces v2's personas, gates and
pilot).

**Built:**
- **W1:** order timers with expiry; context features; reference times; the duplication check
  (a second last ingredient is accepted, and the batch is thrown away when started).
- **W2:** the four context rules (no fallbacks); cards A and B; the twin with the deadlock guard;
  the proactive, mismatched and reactive scripted egos; checks judged at the decision step in
  the chooser's own view.
- **Old configs:** identical (2,821 mock episode files).
- **Twin adherence:** 96–100% at radius 2.

**Gate 0** (twin partner, scripted egos, `open_ing2_env`, menu boiled_potato_slices /
baked_carrot_soup / sliced_carrot_and_potato_stew, 2 orders, calibration seeds 0–7, judge
seeds 8–15).

Base setting (slack 1.5, θ 15, penalty 20, radius 2), score per episode on the judge seeds:

| ego | card A | card B |
|---|---|---|
| proactive | 45.0 | 70.0 |
| mismatched | −52.5 | 42.5 |
| steady | 65.0 | 102.5 |
| always_take_urgent | 72.5 | 107.5 |
| never_take_urgent | 55.0 | 82.5 |
| wait_and_see 3 / 6 / 10 | 22.5 / −25.0 / −35.0 | 35.0 / 35.0 / 25.0 |

- **Proactive − best reactive:** A −20 [−62, +22], B −38 [−106, +31]. Fail.
- **Proactive − mismatched:** A +98 [+51, +144], B +28 [−34, +89].
- **Guard firings with the proactive ego:** ≤ 0.12 per episode.

**Tuning** (plan order: slack, θ, penalty, radius; all 48 settings in `outputs/gate0_sweep.json`):
- slack {1.0, 1.25, 1.5, 2.0} × θ {10, 15, 25} × expiry penalty {20, 40} × radius {2, 1}.
- **No setting passes.**
- **Proactive − best reactive**, mean over settings: **A −6** (20 of 48 above 0, every
  interval includes 0); **B −49** (all 48 below 0).
- **Proactive − mismatched**, mean: A +95, B +15.

**Each context rule alone** (`outputs/gate0_rules_base.json`, 16 seeds; proactive − steady):
- **The only clear value:** `default_work(whole)` +43 ± 13.
- **Everything else is near 0 or negative:** `prep` +1 ± 6, `takes` +6 ± 8,
  `takes(unless)` −13 ± 6, `keeps` 0 ± 7, `clears` −5 ± 9, `waits` +4 ± 10, `switches` −19 ± 13,
  `continues` −15 ± 11.

**Reading** (plan §11: Gate 0 fails after tuning, radius 1 tried → report before redesigning):
1. **The scripted egos never commit before observing (R2 does not hold for them).** They
   re-plan every step, and drop a job as soon as the state shows someone else doing it. So
   "wait and see" costs them nothing, and the reactive `steady` already works oldest order
   first, which is the urgent one: steady ≈ `always_take_urgent`. Macro latency exists only
   for LLM players.
2. **Card B is inconsistent with its own best response.** `whole` + `on_prep_ready(switches)`
   means B grabs the ego's prepared items for any order once they lie 5 steps. The proactive
   ego for B is told to keep preparing, so its own order loses its items. This is plan §11,
   "revise the mode definitions".
3. **What carries value is a wrong model, not missing knowledge.** Mismatched is far below
   proactive for card A (+95), as in v2.

Stopped here for a decision (plan W3: report, then stop). No redesign has been done.

### 3.19 Open kitchen with one dispenser per ingredient (`open_ing2_env`, 2026-11-17)
**User's direction:** keep the map open (a divided map makes knowing the partner meaningless,
because roles are fixed), with more ingredients and more recipes. Start with two ingredients,
one dispenser each.

**Built:**
- **Kitchen:** two of every utensil; a carrot dispenser on the left wall and a potato dispenser
  on the right.
- **Menu:** 8 dishes from carrot and potato, including two blender dishes and two
  two-ingredient dishes (`docs/coop-setting.md`).
- **Cards and configs:** `batch_ing2` cards and `*_ing2` configs.
- **Old layouts unchanged:** a mock check found every episode file of the old configs
  byte-identical.

**Scripted checks:**
- **A steady pair makes all 8 dishes.** 0 refused interactions; carrots are only taken on the
  left, potatoes only on the right. Score 205 (full view), 173 (radius 2).
- **Twin adherence:** 94–98% per card (full view), 90–96% (radius 2). `wants_supplies` still
  has only 1 opportunity in 8 episodes.
- **Twin Gate 2** (radius 2, `outputs/gate2_twin_ing2.json`):
  - aligned − generic score −13 ± 7 (seeds 0–7) / −9 ± 6 (seeds 8–15);
  - aligned − uninformed −22 ± 7 / −3 ± 6;
  - alignment +13 / +17.

  As before, scripted egos gain nothing from knowing the partner (§3.18). Only the LLM ego can
  answer whether this kitchen gives knowing the partner a value: `persona_value_ing2.yaml`.

### 3.18 Revised cards: "waits for its things" (batch2, 2026-11-17)
**User's choice:** the partner's habits should cost time when ignored, through waiting.
Radius 2 is kept.

**Built** (`docs/coop-setting.md`, "Optional parameters"):
- optional rule parameters;
- `own_station(when_taken=wait)`;
- patience 40 for `split_dish` and `serves(ego)`;
- `configs/coop/personas/batch2.yaml`: drops `handover_spot` and `wants_supplies`. batch1 is
  kept unchanged; its texts and labels render identically.
- **Twin on batch2:** 95–100% per card (full view), 93–97% (radius 2).

**Twin results:**
- **The waits do not create score headroom with scripted egos:**
  - aligned − generic −4 ± 8 / −9 ± 4, aligned − uninformed −6 ± 8 / −7 ± 6 (radius 2; batch1:
    −13 / −9);
  - radius 1: +5 ± 12 / −17 ± 13, inconclusive.
- **Single-rule screen:** the wait and patience variants change little (`outputs/rule_value_twin_v2.json`).
- **Reason:** the scripted egos react to what they see. They start any loaded batch and serve
  any ready food at once, so the long patience never comes into play. They rarely put work in
  the partner's station: the twin waited 0–11 steps per 300-step episode (p3 and p4 most).

**Reading.** Whether the waits matter depends on an ego that does not react like a script,
i.e. the LLM ego. That is the value check (`configs/coop/persona_value.yaml`: `oracle` vs
`tom_struct`, batch2), run together with Gate 1 on batch2. If `oracle` ≈ `tom_struct` there too,
the options left are stronger consequences (no fallback) or the setting.

### 3.17 Gate 2 with the Qwen partner: no score headroom; Gate 1 final (2026-11-17)
**Gate 1, re-scored with all check fixes:**
- **Passes (judge seeds ≥ 75%):** every rule the partner can follow. This includes
  `serves(self)` on p3 (82%), `split_dish` (90–100%) and `waits_for_commit` (93–100%).
- **Fails:** `handover_spot` (the action cannot choose a counter) and `wants_supplies` (3
  opportunities in 24 episodes). Both will be dropped.
- **Twin, re-scored from the old folder:** few `serves(self)` judgments ("100% of 1"). Scripted
  decision steps were not saved there, so the estimate is conservative. Online, the twin passes
  this rule at 100%.

**Gate 2 with the Qwen partner** (`gate2_llm`, scripted egos, 4 cards × 8 seeds × 3 episodes).
Paired score, aligned minus:

| | seeds 0–3 | seeds 4–7 | pooled | per card (pooled) |
|---|---|---|---|---|
| generic | −6 ± 6 | −33 ± 8 | **−20 ± 5** | p1 −15, p2 +6, p3 −48, p4 −23 |
| misaligned | +33 ± 12 | +25 ± 18 | **+29 ± 11** | p1 −8, p2 +98, p3 −31, p4 +58 |

- Alignment: aligned − generic +26 points, aligned − misaligned +31.
- **Same pattern as the twin (§3.15):** doing what the partner wants costs points against a
  reactive generic ego. Only a wrong belief is costly (p2: nobody serves; p4).
- With score primary, an ego that learns these cards perfectly would score below one that
  ignores them. Plan §14: change the rules before any learning run.

**Setting levers do not fix it** (twin, `voi --cards`, aligned − generic score, seeds 0–7):

| setting | aligned − generic |
|---|---|
| radius 1 | +4 ± 10 |
| radius 2 | −13 ± 6 |
| full view | −21 ± 6 |
| radius 2, 3 open orders | −7 ± 7 |
| radius 2, 1 open order | −8 ± 3 |

A smaller view helps a little (knowledge stands in for observation), but no setting gives a gain.

### 3.16 Gate 1 with Qwen3.8-27B as partner (`gate1_llm`, 2026-11-17)
Scripted steady ego, 4 cards + neutral, 4 seeds × 3 episodes, radius 2. The bar is 70% on judge
seeds 2–3.

- **Competence:** neutral 190 ± 10. Card minus neutral: p1 +2 ± 5, p2 −12 ± 2, p3 −8 ± 15,
  p4 −22 ± 14. The margin is not set yet (plan §15); 15% of neutral (28 points) would pass all four.
- **Distinctness:** 90% (chance 25%); p4 is misclassified in 4 of 12 episodes.
- **Infrastructure:** 0.9–4.1 invalid replies per episode (p1 highest); fallbacks ≤ 0.3.
- **Consistency:** no systematic fall over the three episodes. The one drop is p4
  `order_priority`: 100 / 93 / 68%.
- **Adherence passes** for:
  - `own_station` on all cards (86–100%);
  - `order_priority` (75–93%; better than the twin, whose radius-2 gap is known);
  - `solo_dish` (83%) and `serves(ego)` (100%);
  - `waits_for_commit` on p3 and p4 (80–83%);
  - `on_takeover` and `on_contention` (few opportunities: 3–10);
  - `split_dish` on p2, exactly at the bar (70%).
- **Fails, mechanism:** `handover_spot` (p1 13%, p3 0% of 4, p4 29%).
  `place_obj_on_counter()` takes no argument, so the executor uses the nearest free counter.
  Neither the LLM partner nor the LLM ego can choose the spot. The twin can, which is why it
  passes.
- **Fails, unmeasurable:** `wants_supplies` (p3: 1–2 opportunities; twin 0).
- **Fails, behaviour:**
  - `split_dish` on p4 (57%);
  - `serves(self)` on p3 (61%; the twin also only reaches 88%);
  - `waits_for_commit` on p2 (62%).

  The new `persona_check why` report shows which decisions break them.

**Diagnosis with `persona_check why`:** most behaviour failures were the checks, not the partner.
- **`waits_for_commit`:** judged the partner's first choice after any new order, including
  carrying on with its own order. Examples: taking its carrot slices off its board for the soup
  it was making, or adding chickpea to complete a stew batch it had decided on 16 steps before
  the order opened.
- **`split_dish`:** judged everything the partner did while the dish had prep work. Most
  "violations" were work on other orders, and starts of batches that were not a valid recipe.
  The top patterns contain no case of the partner starting or plating the split dish itself.
- **`serves(self)`:** judged the partner's choices while food was only cooking. A reminder was
  shown at the deciding step in only 3 of 32 cases, so there was almost never ready food.
- **`handover_spot`:** confirmed. The partner's stated goal says "put it on a right/left/center
  counter", and the executor puts it on the nearest one.

**Checks fixed (2026-11-17)** to judge only the decisions the rule texts cover (`docs/coop-setting.md`,
predicate table):
- `waits_for_commit`: only when the partner was free at the new order. Its reminder and the
  twin's waiting follow the same condition.
- `split_dish`: only the starting and plating of the dish; its reminder only fires when such
  a step is possible.
- `serves(self)`: only while finished food waits.

**New tool:** `persona_check rescore` re-judges saved episodes by replaying their actions
(check: replaying with the old checks reproduces all 132 mock episodes' judgments exactly).

**Effect on the twin:**
- Radius 2: cards 92–95% (the known `order_priority` view gap); full view 95–100% over 8 seeds.
- It now waits only when free, so it scores higher.
- Twin Gate 2 conclusion is unchanged: aligned − generic score −13 ± 6 / −9 ± 4, aligned −
  uninformed −10 ± 6 / −7 ± 4 (`outputs/gate2_twin_v2.json`).

Runs started before this change (all gate folders) play with the old reminders and must not be
resumed on the new code.

**Re-scored Gate 1** (`--rescored`, 60 of 60 episodes):
- **Now pass:**
  - `split_dish`: p2 100%, p4 90%;
  - `waits_for_commit`: p2 88%, p3 97%, p4 92% (judge seeds).
- **Still fail:**
  - `handover_spot` (mechanism);
  - `wants_supplies` (3 opportunities);
  - `serves(self)` on p3 (64%).
- **Cause of the `serves(self)` failure:** its examples were decided several steps before food was
  ready (a reminder was shown in only 3 of 28 cases), and the check looked at the kitchen when
  the action completed.
- **Fix:** checks about the situation a choice was made in now use the step it was decided:
  - an LLM player's macro decision (passed to the evaluator; from the partner log when re-scoring);
  - a scripted player's job choice.
- **Twin after this fix:** `serves(self)` 100% (full view) / 93% (radius 2); cards 95–100% / 92–95%.

Most `own_station` misses (p1 oven1, p4 board1) had the same cause: the partner's goal says its
own station still held finished food when it decided, and the station was empty by the time it
loaded. `own_station` now also uses the decision step. Twin: 100% (full view), 93–100% (radius 2).


Next: re-score `gate1_llm` and read the remaining failures, then revise the cards in a new card
file (the running Gate 2 uses batch1). The plan's order is wording, then `enforce`, then drop.
`handover_spot` and `wants_supplies` cannot be fixed by wording.

### 3.15 Score is the primary outcome; with the twin, the cards have no score headroom (2026-11-17)
**Decision (user, 2026-11-17):** score is the primary outcome, alignment secondary (plan §15).

**Gate folders** (`gate1_twin`, `gate1_llm`, `gate2_llm`, and `gate2_twin.json` from `voi --cards`) were started at commit 95db62c (code version
9d6b5c7aff20d1c5), before the multi-day work (6818ca92cc831a15). A mock-model run of all three gate
configs at both commits gave identical steps, prompts and summaries; the later commit only adds log
fields. Their results therefore hold for the current code. Resuming them needs `--allow-code-change`.
`coop.learning`, `persona_check gate2` and `voi --cards` print score first.

**Twin Gate 2** (`voi --cards`, open2_env, radius 2, 2 orders). It now includes an `uninformed`
ego: the aligned ego's machinery with no rule.

| aligned minus | score, seeds 0–7 | score, seeds 8–15 | alignment (points), 0–7 / 8–15 |
|---|---|---|---|
| generic (steady) | −19 ± 6 | −6 ± 4 | +24 / +22 |
| uninformed | −15 ± 7 | −4 ± 4 | +25 / +22 |
| misaligned | +49 ± 16 | +52 ± 13 | +31 / +28 |

- **The negative score is not an implementation artefact:** uninformed ≈ generic.
- **The misaligned gain comes from p2 and p4.** p2 is +160 / +108: nobody serves. p4 is +70 / +105.
- **For p1 and p3, the misaligned ego does as well as the aligned one or better.**

**Score value of one rule** (`voi --rules`, 16 seeds; the twin has only that rule):
- **Knowing a rule rarely matters.** Against the uninformed ego it is worth between −16 and
  +12 points, SE 2–7, out of about 230.
- **Accommodating costs the most for `serves(self)` (−16) and `on_contention(insists)` (−10).**
  The ego gives up serving or gives way.
- **The one large value is a wrong belief, not missing knowledge.** `serves(ego)` vs the opposite
  belief is +159, but vs no belief only +12: a reactive ego sees the plated dish and serves it.

**Reading.** With the twin, the habits are cheap to ignore: its fallbacks absorb conflicts, and
a reactive ego fills the gaps it sees. In score, knowing the partner pays only when it replaces a
wrong belief.

Two things the twin cannot show decide whether the current cards can produce a score gain:
- whether the LLM partner makes the habits costly to ignore (Gate 2 with the LLM partner);
- whether the LLM ego, which reacts less well than the scripted ego, gains from knowing them
  (`oracle` − `tom_struct`).

If both are about zero, the rules need consequences for being ignored before the learning runs
(plan §14, first row). For example:
- a station the partner waits for instead of switching;
- a dish it leaves unstarted for the ego;
- `serves(ego)` on more cards;
- tighter order deadlines, so anticipation pays.

### 3.14 Multi-day learning setup: built, not yet run (plan sections 6–11, 2026-11-17)
Built:
- day schedule and controlled order lists;
- held-out evaluation on frozen memory (days 0–5);
- daily partner file (`model_daily`) and `latest_feedback`;
- the partner's daily feedback;
- the knowledge probe and exposure;
- `oracle`, and the daily swap / swap-same / placebo controls;
- `coop.learning` (curves and contrasts).

Config: `configs/coop/days_persona.yaml` (8 conditions). Plan dates and stop points are not
binding (user, 2026-11-17); deviations are listed in `docs/coop-setting.md`.

### 3.13 LLM persona partner: built, gates not yet run (plan v2, work packages 1–2, 2026-11-17)
Built: rule library (10 rules), 4 pilot cards + neutral, predicates, rule-based twin, LLM persona
partner (intention state, reminders), runner integration, rule egos, gate tools, tests
(`docs/coop-setting.md`, "LLM persona partner"). Old configs are unchanged (mock check).

**Twin check** (scripted steady ego, open2_env, 2 orders):
- **Full view:** adherence ≥ 95% per card; single rules 85–100%.
- **Radius 2 (the gate setting):** lower for `order_priority` (57–90%), because the twin acts
  on its own view while the predicates use the full state.
- **Rare rules** (opportunities per 8 episodes): `on_contention` 1–7 (real loading races are
  rare), `wants_supplies` 0–1 (only the stew has two inputs), `handover_spot` 2–10 (nobody needs
  to hand over in an open kitchen). They may be unmeasurable and unlearnable with this menu
  and layout; the gate report must say so.
- **Distinctness:** 88% (chance 25%).

**Preliminary Gate 2 with the twin** (radius 2; seeds 0–3, then re-measured on 4–7):

| | seeds 0–3 | seeds 4–7 |
|---|---|---|
| aligned − generic, alignment | +21 ± 6 | +28 ± 5 |
| aligned − generic, score | −25 ± 12 | −14 ± 5 |
| aligned − misaligned, score | +38 ± 23 | +61 ± 21 |

- Doing what this partner wants costs points against the reactive generic ego, worst for p3,
  whose serving bottlenecks.
- A wrong partner model is very costly: p2 +150 to +170, where nobody serves.

This was the plan's open point §15. Decided 2026-11-17: score is primary, alignment secondary (§3.15).

### 3.12 Replication of §3.11 (`days_model_v2_rep`, run seeds 4–7, 2026-11-17)

| comparison (paired, SE over runs) | v2 (seeds 0–3) | **replication (4–7)** |
|---|---|---|
| tom_memory − direct | +6.1 ± 2.5 | +10.3 ± 3.3 |
| tom_struct − direct | +16.7 ± 3.4 | +13.8 ± 2.9 |
| tom_struct_model − direct | +23.5 ± 3.6 | +16.9 ± 3.7 |
| tom_struct − tom_memory | +10.6 ± 3.3 | +3.5 ± 2.5 |
| tom_struct_model − tom_memory | +17.4 ± 3.0 | +6.6 ± 3.6 |
| swap − tom_struct_model | about −9 | **+0.7 ± 3.2** |
| placebo − tom_struct_model | about −11 | **−2.4 ± 2.2** |

- **Replicates:** structured ToM helps (+14 to +17 vs direct), and adding the file helps a little more.
  The ordering direct < tom_memory < tom_struct ≤ tom_struct_model holds in both runs.
- **Does not replicate: the partner-specific memory effect.** In the replication, another partner's
  file does as well as the own file. The pooled estimate is about −4 (swap) and −7 (placebo), but
  the two runs disagree.
- **This fits what the files contain (§3.11):** a division-of-labour plan that is nearly the same
  for every partner, plus a station quirk every persona shares. With these scripted partners there
  is little partner-specific knowledge to gain.
- **One behavioural sign:** the own file leaves the carrot soup to `favourite_dish` (ego share 13%)
  and the swapped file does not (29%), +16 ± 3. In v2 this difference was absent (+1 ± 12).
- **Reads and probe:** the same as v2. The probe names no habit.
- **Conclusion for the paper:** structured ToM (reading the partner each step and carrying the
  read forward) is the robust gain. Partner-specific learning across days is not shown with the
  scripted partners. This motivates the LLM-simulated personas, which can differ in more ways than
  order choice.

### 3.11 Partner-model file fixed (`days_model_v2`, 2026-11-16)
Same setting and conditions as §3.10, with the file now written after every episode (100%, about
210 words), in its own call framed around the partner's choices. Mean ± SE over 20 runs.

| condition | vs direct | vs tom_memory |
|---|---|---|
| tom_memory (free ToM + notes) | +6.1 ± 2.5 | - |
| tom_model (free ToM + file) | +4.8 ± 3.1 | −1.3 ± 3.3 |
| tom_struct (structured ToM, no memory) | +16.7 ± 3.4 | +10.6 ± 3.3 |
| **tom_struct_model** (structured ToM + file) | **+23.5 ± 3.6** | **+17.4 ± 3.0** |
| tom_struct_model_swap (another partner's file) | +14.7 ± 3.8 | +8.6 ± 3.5 |
| tom_struct_model_placebo (neutral file) | +12.3 ± 2.4 | +6.2 ± 2.8 |

- **Structured ToM + the agent's own partner file is the best condition so far,** about 17 points
  per episode above tom_memory.
- **The file only helps together with structured ToM.** With free ToM it does nothing (tom_model
  ≈ tom_memory), and tom_model again has many repeated invalid actions (123 fallbacks).
- **The own file beats other files.** Swap and placebo fall back to about the tom_struct level or
  slightly below: about −9 and −11 vs tom_struct_model (from the vs-direct numbers; the paired SE is
  printed by `coop.analyze` from 2026-11-16). This is the clearest partner-specific memory effect so
  far, but from one run.
- **Not visible in the reads.**
  - Order accuracy is about the same with or without the file (68–80%) and does not rise over days.
  - The swapped file lowers it by about 3–5 points for every partner; placebo does not.
  - Next-action accuracy is 2–4 points higher with the own file.
  - So the file helps mostly through "what I should do with them", not by tracking the partner's
    order better.
- **The largest gain is again with `steady`** (+37.5 vs direct), which has no order habit. The gain
  is not specific to the habit partners.
- **First sign of the probe naming a habit:** `favourite_dish` is identified 0.25 with
  tom_struct_model, vs 0.00–0.05 for the conditions without a file. Placebo gets 0.12.
- **No learning curve over days** in the score: tom_struct_model −14.5 / −21 / −21 / −25.5 / −10
  vs the reference, episode SE about 7.
- **What the files say** (seed 0, days 1/3/5):
  - **Real models of the partner, revised over days.** For example, `steady` day 5: "highly flexible…
    contradicting previous assumptions of strict station loyalty".
  - **Mostly a division-of-labour convention:** "I handle the simple boiled dishes on pot1; they do
    the complex dishes on pot0; don't touch pot0 / chopping_board0". It is nearly the same for
    every partner. That explains why `steady` gains most, and why another partner's file still
    keeps much of the gain.
  - **"Station loyalty" is a quirk of the scripted partner,** not a persona trait. When several
    stations of a kind are free it always takes the first in map order (`_select_station`), so
    pot0 / chopping_board0 / oven0. The agent found a real regularity, but one every persona
    shares, so a swapped file is still right about it.
  - **Partner-specific content is partial:**
    - `favourite_dish`: "exclusively handles complex dishes (Baked Carrot Soup, Stew)". The soup
      is right; it over-generalises to "complex".
    - `newest_first`: the habit is never named, only station anchoring and dish types.
  - **Self-fulfilling:** "they do the complex dishes" partly follows from the agent's own decision
    to take every simple dish.
  - **Word-limit trimming dropped the last sections** (e.g. `favourite_dish` day 5 has an empty
    "What I should do with them"). `bound_words` keeps lines in order until the limit, so the
    advice at the end is the first thing lost. `coop.analyze` now reports the trimmed share.
    Fixing this changes play, so do it after the replication.
- **To check:** the paired controls (rerun `coop.analyze`) and the replication with new seeds.

### 3.10 Structured ToM and partner-model file (`days_model`, 2026-11-14)

**The file results here are not valid.** In most episodes the file was never written: the
reflection reply was strict JSON with markdown inside, and raw line breaks made it fail to parse.
`newest_first` seed 0 had no file on any day, and `favourite_dish` only from day 5. When a file was
written, the probe's trait list and pace line leaked into it ("Speed: very fast; 87%…"). That is
bookkeeping, not a model of the partner.

**Fixed 2026-11-14:**
- parsing allows raw line breaks;
- the file is rewritten in its own call, framed around the partner's goals, choices and reactions,
  without the probe's labels;
- `coop.analyze` reports how often the file was written.

Rerun in a new folder. The structured-ToM results (`tom_struct`) do not depend on the file and
stand.
Setting as `days_orders` (`open2_env`, 2 open orders, radius 2, `ORDER_PERSONAS` × 4 seeds,
20 runs). Mean ± SE over runs.

| condition | vs direct | vs tom_memory |
|---|---|---|
| tom_memory (free ToM + notes) | +7.2 ± 3.9 | - |
| tom_model (free ToM + file) | +8.4 ± 3.4 | +1.2 ± 4.0 |
| **tom_struct** (structured ToM, no memory) | **+13.0 ± 3.2** | +5.8 ± 3.7 |
| tom_struct_model (both) | +10.3 ± 2.6 | +3.1 ± 4.2 |
| tom_struct_model_swap | +6.4 ± 2.6 | −0.8 ± 3.4 |
| tom_struct_model_placebo | +6.5 ± 2.9 | −0.7 ± 4.3 |

- **Structured ToM is the best condition,** with no memory at all. The difference from
  tom_memory (+5.8 ± 3.7) is not significant.
- **The partner-model file does not help.**
  - The file ≈ the notes (tom_model − tom_memory +1.2).
  - Structured ToM with the file is no better than without it (10.3 vs 13.0).
  - The agent's own file beats swap / placebo files by about 4 (not significant).
- **File conditions get worse over days:** tom_struct_model −14.5 on day 1 → −41.5 on day 5,
  and swap / placebo also end around −42. Episode-level SE is about 8, but `direct` and
  `tom_struct` stay flat.
- **The own file brings repeated invalid actions:** tom_model 122 fallbacks and tom_struct_model
  55, mostly `put_obj_in_utensil(pot)` tried twice while the pot cannot take items. That compares
  with 8–18 fallbacks for the other conditions, including swap / placebo. The files probably hold
  rules that push the agent to the pot. Not yet inspected.
- **Reads** (structured ToM, about 3,000 per condition and persona):
  - **order accuracy 70–81%:**
    - `newest_first`: 74–80% vs 53–54% for "always the oldest order". This is the one case
      where the agent clearly tracks the partner.
    - Partners that usually work on the oldest order: 73–81%, *below* the oldest baseline
      (82–89%).
  - **next action:** exact 40–49%, verb 67–74%. The repeat baseline (0%) is too weak to judge this.
  - **No learning:** reads improve over days only as much as the baseline does, and the file
    (own, swap or placebo) does not change accuracy. Memory does not make the reads better.
- **Within-episode adaptation:** tom_struct leaves the carrot soup to `favourite_dish` (ego share
  11% vs 24% for direct, −14 ± 7; vs tom_memory −23 ± 5). The file variants show it too, so it
  comes from watching during the episode, not from memory.
- **The order-taking pattern of §3.7 did not replicate:** the swap now moves `oldest_first` and
  `newest_first` the opposite way.
- **The probe's `orders` field is still "no fixed habit"** for every habit partner.

### 3.8 How ToM and memory were implemented so far (important for reading §3)
- **`tom`:** one or two free sentences about the partner before each action. They are never shown
  again, so nothing builds up within an episode.
- **`memory`:** the last 5 end-of-episode reflections (fixed profile options + 80 words) as a list.
  Nothing is revised or merged, and evidence older than 5 episodes drops out.
- **Added 2026-11-13** (`tom_mode: structured`, `memory_mode: model`; config `days_llm_model.yaml`,
  not run yet):
  - a structured read each decision (`doing` / `order` / `next` / `habit`), carried to the next
    decision and scored offline against the partner's true order and next action;
  - one partner-model file the agent rewrites after every episode.
- **Placebo text fixed 2026-11-13:** one placebo sentence said orders open "one at a time". That is
  false with 2 open orders, so the placebo in `days_orders` / `days_orders_full` included one wrong
  rule. With several open orders it now says "Orders are listed oldest first, and a correct
  delivery opens a new one." One-order runs keep the original (true) sentence.
- **One-order runs are unchanged by the 2026-11-12/13 work.** Every prompt is word for word the
  same as at `15eaeea`, checked by playing the same config on both commits with the mock backend.
  So `days_probe_open` (started at `15eaeea`) can be finished with `--allow-code-change`.

## 4. Current conclusion

ToM + memory consistently improves an LLM's teamwork with a stable simulated human:
- **With order habits and two open orders** (§3.7), it helps only under a partial view:
  +11.4 ± 4.3 more than with a full view.
  - Under a partial view, the order the ego takes shifts with the partner's habit, and swapped
    notes shift it the donor's way (small effects).
  - The score gain is largest with `steady`, though, so its source is not yet known.
  - The probe never names an order habit.
  - **Structured ToM is the robust gain** (+14 to +17 vs direct in two runs). The agent's own
    partner file adds a little (tom_struct_model +17 to +24).
  - **Partner-specific memory is not established:** swap / placebo lost 9–11 in the first run and
    nothing in the replication (§3.12). The files mostly hold a generic division of labour.
- **When the map fixes the roles,** the gain is general skill.
- **When roles are free** (open kitchen, one order; replicated three times, §3.4 and §3.9):
  - ToM gives about +8, and the agent's own notes add about +5.
  - Swapped or neutral notes lose that extra part, so it needs notes about *this* partner.
  - *Which* behaviour carries it is not stable. The `serve_first` hand-over was partner-specific
    in one run (§3.5) but came from ToM alone in the next (§3.9).

## 5. Caveats

- **One model (Qwen3.8-27B).** Effects are a few points per episode. 2–4 seeds. Many comparisons:
  only the `serve_first` effects are large enough to survive correction for multiple comparisons.
- **Probe labels (fixed 2026-11-12; the runs in §3 used the old probe):**
  - **Old problems:** preference partners were called "slow" (waiting for preferred work looks
    like slowness); `avoids` asked about utensils no order needed (e.g. the blender); abandoning
    (`flaky`) was never detected.
  - **New rules:** `avoids` only over needed utensils both players reach, so it is not asked on
    `new_env`. `speed` comes with an observed pace line, and waiting is defined as a preference.
    `flaky`'s commitment is not scored, and commitment means visibly unfinished work.
  - **Old folders:** `coop.analyze` rescores them with the new `avoids`/`commitment` rules. Their
    speed answers are still the old ones (no pace line), so new speed accuracy is not comparable.
  - Speed accuracy now measures using an observed cue, not inferring pace unaided.

  For the runs in §3, quote the preference label and the stage shares, not the other fields.
- **Residual agent errors:**
  - lifting dish-served food by hand: about 51% of invalid replies on the split map;
  - full hands / starting with full hands: most invalid replies on open maps.
- **Not comparable across code versions.** Runs are made with different code versions, and
  `code_version.json` guards resumes, so compare only within one output folder. The movement fixes
  of 2026-11-10 changed open-map scripted results slightly. Runs before `9a05823` used 4 probe
  fields; later runs use 6.

## 6. Next steps (in order)

1. ~~Probe label fixes~~ (done 2026-11-12). The pace line and the new options change the
   reflection prompt, so memory conditions can behave differently: new runs need a new `--out`.
2. **Order-habit partners**: implemented 2026-11-12 (`ORDER_PERSONAS`, the probe's `orders` field, and the
   "order habits" table in `coop.analyze`). Still to run: the value screen with 16+ seeds, then
   `configs/coop/days_llm_orders.yaml` (`open2_env`, 2 open orders, radius 2, all controls).
3. **A second model**, to check generality.
0. **Design reference: `docs/CONTEXT_PARTNER_PLAN_v3.md`** (builds on `docs/PERSONA_PARTNER_PLAN_v2.md`).
   Built: the persona partner and gate tools (§3.13), and the multi-day learning setup (§3.14).
   Score is the primary outcome (§3.15). Gates 1 and 2 on batch1 are done (§3.16–3.17): the
   partner is usable, and there is no score headroom. Revised cards (batch2, §3.18). Then a
   new open kitchen with one dispenser per ingredient (`open_ing2_env`, §3.19). Next: Gate 1
   and the value check with the LLM ego on that kitchen (`persona_gate1_ing2.yaml`,
   `persona_value_ing2.yaml`), then the pilot with `days_persona_ing2.yaml`.
   **Superseded by plan v3** (`docs/CONTEXT_PARTNER_PLAN_v3.md`): W1–W3 are done and Gate 0 fails
   (§3.20). Next (user): the LLM experiments, built in §3.21: Gates 1–3, then the learning pilot.
4. **The real partner (decided 2026-11-13):** the scripted `SimulatedHuman` and its probe are a
   test harness for the pipeline, not the partner for the actual experiments. Don't refine the
   scripted personas or probe labels further. The experimental partner will be an LLM-simulated
   human, designed from papers that use LLMs as simulated humans or partners. Then partners that
   change over days, and human partners as a realism check.

## 7. Where things are

| what | where |
|---|---|
| setting, all commands | `docs/coop-setting.md` |
| env, orders, partial view | `src/coop/env.py`, `orders.py`, `view.py` |
| simulated human, partner types | `src/coop/partner.py` (`PERSONAS`, `DEFAULT_PERSONAS`) |
| LLM agent, prompts, probe | `src/coop/llm_agent.py`, `executor.py`, `kitchen.py`, `profile.py` |
| multi-day runner, controls | `src/coop/days.py`; configs in `configs/coop/` (`days_llm.yaml`) |
| analysis | `src/coop/analyze.py`; two folders: `src/coop/compare.py` |
| scripted screens | `src/coop/screen.py` (partner types), `src/coop/voi.py` (value of knowing) |
| serving script | `scripts/run_qwen38_days.sh` |
| order-habit LLM config | `configs/coop/days_llm_orders.yaml` |
| server output folders | `~/work/collab-overcooked/outputs/days_llm_v2`, `days_llm_open`, `days_llm_open2`, `days_ctrl_split`, `days_ctrl_open`, `days_ctrl_open_rep` |
