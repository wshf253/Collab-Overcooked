"""Plan v5 (revision 2): partner preferences, the satisfaction judge, day feedback, the learner, V0."""
import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lib" / "overcooked_ai")]

from overcooked_ai_py.mdp.overcooked_mdp import ObjectState  # noqa: E402

from coop.env import ContinuousOrderEnv  # noqa: E402
from coop.kitchen import Kitchen  # noqa: E402
from coop.preferences import (AXES, SatisfactionJudge, all_partners, day_feedback, flip, home_set,  # noqa: E402
                              partner_name, poles_of)
from coop import pref_v0  # noqa: E402

MENU = ["boiled_potato_slices", "baked_carrot_soup", "sliced_carrot_and_potato_stew"]


def kitchen():
    env = ContinuousOrderEnv(MENU, layout="open_ing2_env", open_orders=2, order_mode="controlled")
    with contextlib.redirect_stdout(io.StringIO()):
        s0 = env.reset(0)
    return Kitchen(env.mdp, 0, s0), s0


class PartnerTests(unittest.TestCase):
    def test_partners_names_and_homes(self):
        ps = all_partners()
        self.assertEqual(len({partner_name(p) for p in ps}), 8)
        for p in ps:
            self.assertEqual(poles_of(partner_name(p)), p)
        self.assertEqual(flip(ps[0], ["station"])["station"], "home_right")
        k, _ = kitchen()
        left, right = home_set(k, "home_left"), home_set(k, "home_right")
        self.assertFalse(left & right)
        self.assertEqual(sorted(k.kind_of[u] for u in left), sorted(k.kind_of[u] for u in right))
        self.assertIn("pot0", left)
        self.assertIn("pot1", right)

    def test_day_feedback_names_one_violation(self):
        self.assertEqual(day_feedback([])["axis"], None)
        v = [{"axis": "orders", "pole": "you_newest"}, {"axis": "station", "pole": "home_left"},
             {"axis": "station", "pole": "home_left"}]
        fb = day_feedback(v)
        self.assertEqual((fb["axis"], fb["pole"]), ("station", "home_left"))
        for word in ("station", "home_left", "axis"):
            self.assertNotIn(word, fb["text"])


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.k, self.s0 = kitchen()

    def run_states(self, poles, states, window=15):
        j = SatisfactionJudge(self.k, poles, 0, 1, 2, window)
        j.observe(0, None, states[0])
        for t in range(1, len(states)):
            j.observe(t, states[t - 1], states[t])
        return j

    def load(self, prev, who, u, item="potato_slices"):
        s = prev.deepcopy()
        pos = self.k.utensils[u]
        s.objects[pos] = ObjectState("soup", "semi-finished", pos, ([item], 1, 0))
        s.ml_actions = [None, None]
        s.ml_actions[who] = f"put_obj_in_utensil({u})"
        s.players[who].held_object = None
        return s

    def test_station_counts_loads_into_the_partners_utensils(self):
        poles = {"orders": "you_newest", "station": "home_left", "plating": "hands_off"}
        s1 = self.s0.deepcopy()
        s1.players[0].held_object = ObjectState("potato_slices", "ingredient", s1.players[0].position)
        s2 = self.load(s1, 0, "pot0")
        self.assertEqual(self.run_states(poles, [self.s0, s1, s2]).summary()["by_axis"]["station"], 1)
        s2 = self.load(s1, 0, "pot1")
        self.assertEqual(self.run_states(poles, [self.s0, s1, s2]).summary()["by_axis"]["station"], 0)

    def plating_states(self):
        """the partner loads pot1; it finishes; then (optionally) the ego takes the food out."""
        s1 = self.load(self.s0, 1, "pot1")
        s2 = s1.deepcopy()
        pos = self.k.utensils["pot1"]
        s2.objects[pos] = ObjectState("soup", "finished", pos, ("boiled_potato_slices", 1, 30))
        s2.ml_actions = [None, None]
        s3 = s2.deepcopy()
        del s3.objects[pos]
        s3.ml_actions = ["pickup(boiled_potato_slices, pot1)", None]
        return [self.s0, s1, s2, s3], [self.s0, s1, s2] + [s2.deepcopy() for _ in range(20)]

    def test_plating_poles(self):
        taken, left = self.plating_states()
        hands_off = {"orders": "you_newest", "station": "home_left", "plating": "hands_off"}
        plate_mine = dict(hands_off, plating="plate_mine")
        self.assertEqual(self.run_states(hands_off, taken).summary()["by_axis"]["plating"], 1)
        self.assertEqual(self.run_states(plate_mine, taken).summary()["by_axis"]["plating"], 0)
        self.assertEqual(self.run_states(plate_mine, left).summary()["by_axis"]["plating"], 1)
        self.assertEqual(self.run_states(hands_off, left).summary()["by_axis"]["plating"], 0)


class LearnerTests(unittest.TestCase):
    def test_learner_uses_feedback_and_cues(self):
        names = [partner_name(p) for p in all_partners()]
        value = {(e, p): (10.0 if e == p else 0.0) for e in names for p in names}
        ln = pref_v0.Learner(value)
        target = all_partners()[5]
        for a in AXES:
            ln.feedback({"axis": a, "pole": target[a]})
        self.assertEqual(ln.choose(), partner_name(target))
        ln2 = pref_v0.Learner(value)
        for _ in range(5):
            ln2.cue("station", "home_right")
        self.assertGreater(ln2.p_b["station"], 0.9)
        ln2.cue("plating", "hands_off")             # no cue for plating
        self.assertEqual(ln2.p_b["plating"], 0.5)


class V0Tests(unittest.TestCase):
    def test_tiny_v0(self):
        s = pref_v0.settings()
        s["horizon"] = 60
        rep = pref_v0.run(Path("/nonexistent"), [0], [1], episodes=1, days=1, lams=(10,), s=s)
        r = rep["by_lam"]["10"]
        self.assertEqual(len(r["partners"]), 8)
        self.assertIn("learner", r)
        self.assertIn("V0 at lam 10", pref_v0.fmt(rep))


class RunnerTests(unittest.TestCase):
    def test_days_pref_mock_run(self):
        import json
        import tempfile
        from coop.days import load_config, run_all
        text = (ROOT / "configs/coop/days_pref.yaml").read_text().replace("type: openai_compat", "type: mock")
        tmp = Path(tempfile.mkdtemp())
        (tmp / "c.yaml").write_text(text)
        p = "you_newest_home_left_plate_mine"
        cfg = load_config(tmp / "c.yaml", run_seeds=[0], days=1, episodes_per_day=1, horizon=60, personas=[p],
                          conditions=["tom_struct", "memory_fb", "oracle"], eval_episodes=1)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            res = run_all(cfg, tmp / "out", 1, log=lambda s: None)
        self.assertTrue(all(r["status"] == "ok" for r in res["runs"]), res["runs"])
        runs = tmp / "out" / "runs"
        s = json.loads((runs / f"memory_fb/{p}/seed0/day01/ep01/summary.json").read_text())
        self.assertEqual(s["score"], s["deliveries_score"] - 10 * s["satisfaction"]["violations"])
        self.assertTrue((runs / f"memory_fb/{p}/seed0/day01/feedback.json").exists())
        self.assertFalse((runs / f"tom_struct/{p}/seed0/day01/feedback.json").exists())
        probe = json.loads((runs / f"memory_fb/{p}/seed0/day01/knowledge_probe.json").read_text())
        self.assertEqual(len(probe["rows"]), 3)
        sp = json.loads((runs / f"oracle/{p}/seed0/day01/ep01/agent_log.json").read_text())["system_prompt"]
        self.assertIn("the oldest open order is mine", sp)
        for cond in ("tom_struct", "memory_fb"):
            log = (runs / f"{cond}/{p}/seed0/day01/ep01/agent_log.json").read_text()
            self.assertIn("the team loses 10 points", log)
            for word in ("you_newest", "home_left", "plate_mine", "satisfaction", "violation"):
                self.assertNotIn(word, log)
        truth = json.loads((runs / f"memory_fb/{p}/seed0/day01/ep01/partner_truth.json").read_text())
        self.assertEqual(truth["poles"], poles_of(p))


if __name__ == "__main__":
    unittest.main()
