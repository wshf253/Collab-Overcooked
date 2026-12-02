"""coop.solo: single agent vs collaborative agent (no partner learning)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "lib" / "overcooked_ai")]

from coop import solo  # noqa: E402


def cfg():
    c = solo.load(ROOT / "configs/coop/solo/solo_vs_collab.yaml")
    c.update(horizon=80, seeds={"scripted": [0, 1], "llm": [0]})
    c["agent"] = dict(c["agent"], backend=dict(c["agent"]["backend"], type="mock"))
    return c


class SoloTests(unittest.TestCase):
    def test_scripted_and_llm_paired_report(self):
        out = Path(tempfile.mkdtemp())
        res = solo.run(cfg(), out, ["scripted", "llm"])
        settings = {r["setting"] for r in res}
        self.assertIn("solo", settings)
        self.assertIn("collab:steady", settings)
        r = next(x for x in res if x["setting"] == "solo" and x["ego"] == "scripted")
        self.assertEqual(r["delivered_by_ego"], r["delivered"])          # nobody else delivers
        self.assertTrue(0 <= r["success_rate"] <= 1)
        sp = json.loads((out / "episodes/llm/solo/seed0/agent_log.json").read_text())["system_prompt"]
        self.assertIn("you work alone", sp)
        sp = json.loads((out / "episodes/llm/collab_steady/seed0/agent_log.json").read_text())["system_prompt"]
        self.assertNotIn("you work alone", sp)
        text = solo.report(out)
        self.assertIn("collab:steady - solo (paired", text)
        self.assertIn("== ego: llm ==", text)
        self.assertEqual(len(solo.run(cfg(), out, ["scripted"])), len([x for x in res if x["ego"] == "scripted"]))


if __name__ == "__main__":
    unittest.main()
