"""Comm plan v5 on the preference (learning) partners: one message = one step, the partner's
answers, the LLM ego's message actions, the days runner with messages, PM0."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lib" / "overcooked_ai")]

from coop import pref_comm  # noqa: E402
from coop.messages import MSG_COST, Channel, render  # noqa: E402
from coop.preferences import all_partners, comm_style, home_set, make_partner, partner_name, poles_of  # noqa: E402

MENU = pref_comm.MENU


def env_and_kitchen(seed=0):
    from coop.env import ContinuousOrderEnv
    from coop.kitchen import Kitchen
    s = pref_comm.settings()
    env = ContinuousOrderEnv(MENU, layout=s["layout"], horizon=s["horizon"], open_orders=2,
                             deadlines=s["deadlines"], order_mode="controlled")
    with contextlib.redirect_stdout(io.StringIO()):
        start = env.reset(seed)
    return env, Kitchen(env.mdp, 0, start)


class BasicsTests(unittest.TestCase):
    def test_one_message_is_one_step_and_texts(self):
        self.assertEqual(MSG_COST, 1)
        self.assertEqual(Channel().msg_cost, 1)
        self.assertIn("pot1", render("answer", {"order": "baked_carrot_soup", "utensil": "pot1",
                                                "job": {"kind": "bring", "item": "potato_slices",
                                                        "dest": "boiled_potato_slices"}}))
        self.assertEqual(render("ack", {"request": {"order": "x"}, "complied": False}), "Noted.")
        for p in ("station", "home_left", "plate_mine", "orders"):
            self.assertNotIn(p, render("report", {"order": "baked_carrot_soup"}))

    def test_balanced_styles(self):
        styles = [comm_style(p, "balanced") for p in all_partners()]
        self.assertEqual(styles.count("reporter"), 4)
        for axis, poles in (("orders", ("you_newest", "you_oldest")), ("station", ("home_left", "home_right")),
                            ("plating", ("plate_mine", "hands_off"))):
            for pole in poles:
                self.assertEqual(sum(s == "reporter" for p, s in zip(all_partners(), styles) if p[axis] == pole), 2)
        with self.assertRaises(ValueError):
            comm_style(all_partners()[0], "chatty")
        with self.assertRaises(ValueError):
            make_partner(all_partners()[0], MENU, communication="chatty")


class PartnerTests(unittest.TestCase):
    def test_answers_name_order_and_home_utensil(self):
        s = pref_comm.settings()
        p = poles_of("you_newest_home_right_hands_off")
        r = pref_comm.play(s, p, "informed+ask", p, 0)
        self.assertGreater(r["messages"]["partner"].get("answer", 0), 0)
        self.assertEqual(r["messages"]["partner"].get("report", 0), 0)       # a responder never reports
        # the blind asking ego learns the station side from the answers
        bf = poles_of("you_oldest_home_left_hands_off")
        r = pref_comm.play(s, p, "fixed+ask", bf, 0)
        silent = pref_comm.play(s, p, "best_fixed", bf, 0)
        self.assertEqual(r["final_belief"]["station"], "home_right")
        self.assertLess(r["violations"]["station"], silent["violations"]["station"])

    def test_answer_utensil_is_on_the_partners_side(self):
        env, k = env_and_kitchen()
        p = poles_of("you_newest_home_right_hands_off")
        tw = make_partner(p, MENU, communication="responder")
        ego = pref_comm.make_asking_ego(dict(p), MENU, "always", learn=False)
        ego.reset(env.mdp, 0, 0, view_radius=2)
        tw.reset(env.mdp, 1, 0, view_radius=2)
        ch = Channel(0, 1)
        ego.attach_channel(ch)
        tw.attach_channel(ch)
        while not env.done and env.t < 150:
            t, pre = env.t, env.state
            moves = [ego.act(pre, t), tw.act(pre, t)]
            with contextlib.redirect_stdout(io.StringIO()):
                env.step([m[0] for m in moves], [m[1] for m in moves])
        right, left = home_set(k, "home_right"), home_set(k, "home_left")
        answers = [m for m in ch.log if m.type == "answer" and m.slot.get("utensil") in right | left]
        self.assertTrue(answers)
        self.assertGreater(sum(m.slot["utensil"] in right for m in answers), sum(m.slot["utensil"] in left for m in answers))
        self.assertTrue(all(m.text for m in ch.log))

    def test_reporter_and_complies(self):
        s = dict(pref_comm.settings(), communication="reporter", on_request="complies")
        p = all_partners()[0]
        r = pref_comm.play(s, p, "informed", p, 0)
        self.assertGreater(r["messages"]["partner"].get("report", 0), 0)
        self.assertEqual(r["messages"]["ego_total"], 0)


class ScriptBackend:
    """Sends ask_partner() at its first decision, then the mock's choice."""

    def __init__(self, force=False):
        from coop.llm import MockBackend
        self.mock, self.n, self.force = MockBackend(), 0, force

    def chat(self, messages, max_tokens=None, seed=None, json_mode=None):
        from coop.llm import LLMResult
        self.n += 1
        last = messages[-1]["content"]
        if "VALID_ACTIONS" in last and ("ask_partner()" in last or self.force) and self.n == 1:
            return LLMResult(text='{"action": "ask_partner()"}')
        return self.mock.chat(messages, max_tokens, seed, json_mode)


class LLMEgoTests(unittest.TestCase):
    def run_ego(self, budget=None, channel=True, steps=40):
        from coop.llm_agent import LLMAgent
        env, k = env_and_kitchen()
        p = poles_of("you_newest_home_right_hands_off")
        tw = make_partner(p, MENU, communication="responder")
        ag = LLMAgent({"type": "mock"}, tom=False, probe=False)
        ag.backend = ScriptBackend(force=not channel)
        ctx = {"day": 1, "episode": 1, "episode_seed": 0, "layout": "open_ing2_env", "horizon": 300, "menu": MENU,
               "index": 0, "partner_index": 1, "wrong_delivery_penalty": 20, "open_orders": 2, "view_radius": 2}
        if channel:
            ctx["messages"] = {"msg_cost": 1, "budget": budget}
        ag.begin_episode(env.mdp, 0, ctx)
        tw.reset(env.mdp, 1, 0, view_radius=2)
        ch = Channel(0, 1, budget=budget)
        if channel:
            ag.attach_channel(ch)
            tw.attach_channel(ch)
        acts = []
        while env.t < steps:
            t, pre = env.t, env.state
            moves = [ag.act(pre, t), tw.act(pre, t)]
            acts.append(moves[0])
            with contextlib.redirect_stdout(io.StringIO()):
                _, r, _, info = env.step([m[0] for m in moves], [m[1] for m in moves])
            ag.observe(t, r, info)
        return ag, ch, acts

    def test_ask_partner_takes_one_step_and_gets_an_answer(self):
        from overcooked_ai_py.mdp.actions import Action
        ag, ch, acts = self.run_ego()
        self.assertEqual(ch.log[0].type, "query_intent")
        self.assertEqual(ch.log[0].t, 0)
        self.assertEqual(acts[0], (Action.STAY, None))
        self.assertEqual(ag.decisions[1]["t"], 1)                 # the next decision is one step later
        self.assertIn("ask_partner()", ag.calls[0]["user"])
        self.assertIn("ask_partner()", ag.system)
        self.assertNotIn("there are no messages", ag.system)
        got = [m for m in ag.msg_log if m["from"] == "partner"]
        self.assertTrue(got and got[0]["type"] == "answer")
        self.assertTrue(any("(new)" in c["user"] and "I'm working on" in c["user"] for c in ag.calls))
        self.assertIn("messages", ag.episode_log())

    def test_budget_and_no_channel(self):
        ag, ch, _ = self.run_ego(budget=0)
        self.assertEqual(ch.summary()["ego_total"], 0)
        self.assertNotIn("ask_partner()", ag.calls[0]["user"])
        self.assertNotIn("ask_partner()", ag.system)
        ag, ch, _ = self.run_ego(channel=False)
        self.assertIn("there are no messages", ag.system)
        self.assertNotIn("ask_partner()", ag.calls[0]["user"])
        self.assertIn("unknown action 'ask_partner'", ag.decisions[0]["attempts"][0]["error"])


class RunnerTests(unittest.TestCase):
    def test_days_pref_comm_mock_run_and_validation(self):
        from coop.days import load_config, run_all
        text = (ROOT / "configs/coop/days_pref_comm.yaml").read_text().replace("type: openai_compat", "type: mock")
        tmp = Path(tempfile.mkdtemp())
        (tmp / "c.yaml").write_text(text)
        p = "you_newest_home_left_hands_off"            # a reporter under "balanced"
        cfg = load_config(tmp / "c.yaml", run_seeds=[0], days=1, episodes_per_day=1, horizon=60, personas=[p],
                          conditions=["memory_fb", "memory_fb_b0", "oracle"], eval_episodes=1)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            res = run_all(cfg, tmp / "out", 1, log=lambda s: None)
        self.assertTrue(all(r["status"] == "ok" for r in res["runs"]), res["runs"])
        runs = tmp / "out" / "runs"
        s = json.loads((runs / f"memory_fb/{p}/seed0/day01/ep01/summary.json").read_text())
        self.assertEqual(s["messages"]["msg_cost"], 1)
        self.assertIsNone(s["messages"]["budget"])
        self.assertTrue((runs / f"memory_fb/{p}/seed0/day01/ep01/messages.jsonl").exists())
        b0 = json.loads((runs / f"memory_fb_b0/{p}/seed0/day01/ep01/summary.json").read_text())
        self.assertEqual(b0["messages"]["budget"], 0)
        truth = json.loads((runs / f"memory_fb/{p}/seed0/day01/ep01/partner_truth.json").read_text())
        self.assertEqual(truth["communication"]["communication"], "reporter")
        sp = json.loads((runs / f"oracle/{p}/seed0/day01/ep01/agent_log.json").read_text())["system_prompt"]
        self.assertIn("I tell you which order I take", sp)
        log = (runs / f"memory_fb/{p}/seed0/day01/ep01/agent_log.json").read_text()
        for word in ("reporter", "responder", "you_newest", "home_left", "hands_off"):
            self.assertNotIn(word, log)
        consol = list((runs / f"memory_fb/{p}/seed0").rglob("consolidation*.json")) + \
            list((runs / f"memory_fb/{p}/seed0").rglob("day_log*.json"))
        from coop.learning import format_report, report
        self.assertIn("== messages, held-out episodes", format_report(report(tmp / "out")))
        bad = text.replace("on_request: keeps", "on_request: maybe")
        (tmp / "bad.yaml").write_text(bad)
        with self.assertRaises(ValueError):
            load_config(tmp / "bad.yaml")
        bad = text.replace("messages: {budget: 0}", "messages: {communication: reporter}")
        (tmp / "bad.yaml").write_text(bad)
        with self.assertRaises(ValueError):
            load_config(tmp / "bad.yaml")
        del consol

    def test_communication_section_in_daily_file(self):
        from coop.llm_agent import COMM_SECTION, DAILY_SECTIONS, LLMAgent
        ag = LLMAgent({"type": "mock"}, tom=True, tom_mode="structured", memory=True, memory_mode="model_daily")
        ag.context = {"messages": {"msg_cost": 1, "budget": None}}
        self.assertEqual(ag._sections()[0], DAILY_SECTIONS + (COMM_SECTION,))
        ag.context = {}
        self.assertEqual(ag._sections()[0], DAILY_SECTIONS)


class PM0Tests(unittest.TestCase):
    def test_tiny_pm0(self):
        s = pref_comm.settings()
        s["horizon"] = 60
        rep = pref_comm.run([0], [1], episodes=1, s=s, best_fixed=partner_name(all_partners()[0]))
        self.assertEqual(len(rep["partners"]), 8)
        self.assertIn("PM0:", pref_comm.fmt(rep))


if __name__ == "__main__":
    unittest.main()
