"""Plan v5 comm: the message channel, the twin's message policy, scripted comm egos, M0."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lib" / "overcooked_ai")]

from coop.context_partner import ContextPlayer  # noqa: E402
from coop.messages import Channel  # noqa: E402
from coop.persona_check import play_rule_episode  # noqa: E402
from coop.rules import expand_style, load_cards, load_library  # noqa: E402

CARDS = ROOT / "configs/coop/personas/batch_comm.yaml"
MENU = ["boiled_potato_slices", "baked_carrot_soup", "sliced_carrot_and_potato_stew"]
REF = {"boiled_potato_slices": 48, "baked_carrot_soup": 68, "sliced_carrot_and_potato_stew": 57.5}
DL = {"slack": 2.0, "reference": REF, "urgent_steps": 25}


def episode(card, comm, seed=0, budget=None, msg_cost=2):
    tw = ContextPlayer(card.rules, MENU, "partner", "card", name=card.name, near_cooking=True, latent=card.latent)
    ego = ContextPlayer([], MENU, "ego", "steady", name="ego", comm=comm)
    ch = Channel(0, 1, msg_cost=msg_cost, budget=budget)
    r = play_rule_episode(MENU, "open_ing2_env", 300, seed, card.rules, ego, 2, 2, deadlines=DL, order_mode="controlled",
                          partner_player=tw, channel=ch)
    return r, ch


class ChannelTests(unittest.TestCase):
    def test_budget_delivery_types(self):
        ch = Channel(0, 1, msg_cost=3, budget=1)
        self.assertTrue(ch.send(5, 0, "query_intent"))
        self.assertFalse(ch.send(6, 0, "request", {"order": "x"}))          # over budget: rejected, logged
        self.assertFalse(ch.send(6, 0, "query_habit"))                       # habit questions are off
        self.assertEqual(len(ch.rejected), 2)
        self.assertTrue(ch.send(7, 1, "answer", {"order": "x"}))             # the partner has no budget
        with self.assertRaises(ValueError):
            ch.send(8, 1, "query_intent")
        got = ch.receive(1, 9)
        self.assertEqual([m.type for m in got], ["query_intent"])
        self.assertEqual(got[0].delivered_t, 9)
        self.assertEqual(ch.receive(1, 10), [])
        self.assertEqual(ch.summary()["ego_total"], 1)


class CardTests(unittest.TestCase):
    def test_comm_cards_expand(self):
        cards = load_cards(CARDS)
        a, b = cards["independent_rigid_responder"], cards["collaborative_flexible_reporter"]
        self.assertEqual([r.label() for r in a.rules][:2], ["default_work(mode=whole)", "on_request(mode=keeps)"])
        self.assertEqual(a.latent["style"], "independent")
        self.assertEqual(a.latent["communication"], "responder")
        self.assertEqual(b.rules[1].label(), "on_request(mode=complies)")
        with self.assertRaises(ValueError):
            expand_style("x", {"workflow": "whole", "adherence": "rigid", "communication": "chatty"}, load_library())
        # v4 cards without a communication style get no on_request rule
        v4 = load_cards(ROOT / "configs/coop/personas/batch_style.yaml")["prep_rigid"]
        self.assertNotIn("on_request", [r.id for r in v4.rules])


class PolicyTests(unittest.TestCase):
    def test_reporter_responder_and_requests(self):
        cards = load_cards(CARDS)
        rigid_responder = cards["independent_rigid_responder"]
        flexible_reporter = cards["collaborative_flexible_reporter"]
        r, ch = episode(rigid_responder, None)
        self.assertEqual(r["messages"]["partner_total"], 0)                 # a responder says nothing unasked
        r, ch = episode(flexible_reporter, None)
        self.assertGreater(r["messages"]["partner"].get("report", 0), 0)    # a reporter announces its orders
        r, ch = episode(rigid_responder, {"query": "always"})
        self.assertGreater(r["messages"]["partner"].get("answer", 0), 0)
        self.assertGreater(r["messages"]["redundant_queries"], 0)
        r, _ = episode(flexible_reporter, {"request": True})
        self.assertTrue(r["requests"] and all(x["complied"] for x in r["requests"]))
        r, _ = episode(rigid_responder, {"request": True})
        self.assertTrue(r["requests"] and not any(x["complied"] for x in r["requests"]))
        r, ch = episode(rigid_responder, {"query": "always"}, budget=2)
        self.assertEqual(r["messages"]["ego_total"], 2)
        self.assertGreater(r["messages"]["rejected"], 0)

    def test_sending_costs_steps(self):
        card = load_cards(CARDS)["independent_rigid_responder"]
        r0, _ = episode(card, {"query": "always"}, msg_cost=1)
        r9, _ = episode(card, {"query": "always"}, msg_cost=9)
        self.assertLessEqual(r9["messages"]["ego_total"], r0["messages"]["ego_total"])


class M0Tests(unittest.TestCase):
    def test_m0_tool(self):
        from coop import m0
        s = {"layout": "open_ing2_env", "menu": MENU, "horizon": 60, "open_orders": 2, "view_radius": 2,
             "msg_cost": 2, "deadlines": dict(DL, expiry_penalty=20)}
        rep = m0.run(CARDS, [0], [1], 1, s)
        self.assertEqual(len(rep["cards"]), 2)
        self.assertIn("d_comm", rep["cards"]["independent_rigid_responder"])
        self.assertIn("M0:", m0.fmt(rep))


if __name__ == "__main__":
    unittest.main()
