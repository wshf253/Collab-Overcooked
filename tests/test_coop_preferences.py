"""Plan v5: partner preferences, the satisfaction judge, day feedback, the learner and V0."""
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
from coop.preferences import (AXES, SatisfactionJudge, all_partners, day_feedback, flip, partner_card,  # noqa: E402
                              partner_name)
from coop import pref_v0  # noqa: E402

MENU = ["boiled_potato_slices", "baked_carrot_soup", "sliced_carrot_and_potato_stew"]


class PartnerTests(unittest.TestCase):
    def test_eight_partners_and_their_cards(self):
        ps = all_partners()
        self.assertEqual(len({partner_name(p) for p in ps}), 8)
        p = {"urgent": "take_over", "full_utensil": "dont_touch", "prepared": "use_them"}
        card = partner_card(p)
        self.assertEqual([r.label() for r in card.rules],
                         ["default_work(mode=whole)", "on_urgent(mode=keeps)", "on_blocked(mode=clears)",
                          "on_prep_ready(mode=continues)"])
        self.assertEqual(card.latent["poles"], p)
        self.assertEqual(flip(p, ["urgent"])["urgent"], "leave_it")
        self.assertEqual(pref_v0._poles_of(partner_name(p)), p)

    def test_day_feedback_names_one_violation(self):
        self.assertEqual(day_feedback([])["axis"], None)
        v = [{"axis": "urgent", "pole": "leave_it"}, {"axis": "prepared", "pole": "use_them"},
             {"axis": "prepared", "pole": "use_them"}]
        fb = day_feedback(v)
        self.assertEqual((fb["axis"], fb["pole"]), ("prepared", "use_them"))
        for word in ("prepared", "use_them", "axis"):
            self.assertNotIn(word, fb["text"])


class JudgeTests(unittest.TestCase):
    def setUp(self):
        env = ContinuousOrderEnv(MENU, layout="open_ing2_env", open_orders=2, order_mode="controlled")
        with contextlib.redirect_stdout(io.StringIO()):
            self.s0 = env.reset(0)
        self.k = Kitchen(env.mdp, 0, self.s0)
        self.pot = self.k.utensils["pot0"]

    def states(self):
        """partner loads pot0; it finishes; the ego takes the food out."""
        s1 = self.s0.deepcopy()
        s1.objects[self.pot] = ObjectState("soup", "semi-finished", self.pot, (["potato_slices"], 1, 0))
        s1.ml_actions = [None, "put_obj_in_utensil(pot0)"]
        s2 = s1.deepcopy()
        s2.objects[self.pot] = ObjectState("soup", "finished", self.pot, ("boiled_potato_slices", 1, 30))
        s2.ml_actions = [None, None]
        s3 = s2.deepcopy()
        del s3.objects[self.pot]
        s3.ml_actions = ["pickup(boiled_potato_slices, pot0)", None]
        return [self.s0, s1, s2, s3]

    def run_judge(self, pole):
        poles = {"urgent": "leave_it", "full_utensil": pole, "prepared": "leave_them"}
        j = SatisfactionJudge(self.k, poles, 0, 1, 2, 25)
        ss = self.states()
        j.observe(0, None, ss[0])
        for t in range(1, len(ss)):
            j.observe(t, ss[t - 1], ss[t])
        return j

    def test_dont_touch_counts_a_take_out(self):
        j = self.run_judge("dont_touch")
        self.assertEqual(j.summary()["by_axis"]["full_utensil"], 1)
        self.assertEqual(j.violations[0]["pole"], "dont_touch")

    def test_clear_it_does_not_count_a_take_out(self):
        self.assertEqual(self.run_judge("clear_it").summary()["violations"], 0)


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
        ln2.cue("urgent")
        self.assertGreater(ln2.p_b["urgent"], 0.9)


class V0Tests(unittest.TestCase):
    def test_tiny_v0(self):
        s = pref_v0.settings()
        s["horizon"] = 60
        rep = pref_v0.run(Path("/nonexistent"), [0], [1], episodes=1, days=1, lams=(10,), s=s)
        r = rep["by_lam"]["10"]
        self.assertEqual(len(r["partners"]), 8)
        self.assertIn("learner", r)
        self.assertIn("V0 at lam 10", pref_v0.fmt(rep))


if __name__ == "__main__":
    unittest.main()
