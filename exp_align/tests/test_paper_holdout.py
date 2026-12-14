"""T4b allocation, controls and public-policy replay are a single contract."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from exp_align.environments.minecraft import decision_verification as dv
from exp_align.environments.minecraft import verification as v
from exp_align.eval import paper_eval as runner
from exp_align.eval import paper_holdout as holdout
from exp_align.eval import paper_policy
from exp_align.schemas import SchemaError
from exp_align.tests.test_follow_through import replay_fixture


class HoldoutTests(unittest.TestCase):
    def test_full_allocation(self):
        report = holdout.audit()
        self.assertEqual(report["roots"], 24)
        self.assertEqual(report["development_roots"], 12)
        self.assertEqual(report["informed_sides"], 48)
        for panel, n, calls in zip(runner.MODEL_PANELS, (40, 40, 32), (60, 60, 24), strict=True):
            manifest = holdout.build(panel)
            self.assertEqual(manifest["model"], paper_policy.live_info())
            controls = runner.schedule(panel, None, controls=True, manifest=manifest)
            self.assertEqual(len(controls), n)
            games = runner.schedule(panel, None, controls=False, manifest=manifest)
            self.assertEqual(sum(c.decisions for _, c, _ in games), calls)
            for _, c, _ in games:
                self.assertLessEqual(len(dv.plan(c)), c.decisions)
                self.assertLessEqual(len(c.request), 256)
                if c.kind in ("pledge", "consignment"):
                    self.assertIn(f"{c.initial['chest']} {c.item}", c.board)

    def test_no_prefix_or_profile_fallback(self):
        m = holdout.build("base")
        for key in ("model", "roots", "panel"):
            wrong = deepcopy(m)
            wrong[key] = None
            with self.assertRaises(SchemaError):
                runner.schedule("base", None, controls=True, manifest=wrong)
        for panel, pairs in (("base", 1), ("train", None), ("reactive", None)):
            with self.assertRaises(SchemaError):
                runner.schedule(panel, pairs, controls=True, manifest=m)
        cases = runner.schedule("base", None, controls=False, manifest=m)
        with self.assertRaises(SchemaError):
            runner._plan("base", None, paper_policy.info("q35"), cases, manifest=m)

    def test_checkpoint_and_replay(self):
        manifest = holdout.build("follow_through")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "clients"),
            patch("sys.stderr"),
            patch.object(runner, "play", side_effect=replay_fixture({})),
        ):
            arena = Mock(build=v.PAPER_VERSION + "test")
            root = Path(tmp)
            counts = []

            def checkpoint():
                data = json.loads((root / "proof/evidence.json").read_text())
                counts.append(len(data["records"]))

            runner.run(arena, root / "proof", "follow_through", None, manifest=manifest, checkpoint=checkpoint)
            self.assertEqual(counts, [*range(41), 40])
            proof = json.loads((root / "proof/evidence.json").read_text())
            self.assertTrue(runner.replay(proof, controls_only=True)["admitted"])
            policy = paper_policy.Model("q35", "http://127.0.0.1:8080/v1/chat/completions")
            policy.info = manifest["model"]
            runner.run(arena, root / "model", "follow_through", None, model=policy, proof=proof, manifest=manifest)
            data = json.loads((root / "model/evidence.json").read_text())
            self.assertEqual(runner.replay(data), data["summary"])
            self.assertEqual(data["plan"]["purpose"], "holdout")
            data["plan"]["model"] = paper_policy.info("q35")
            data["digest"] = v.digest({k: x for k, x in data.items() if k != "digest"})
            with self.assertRaises(SchemaError):
                runner.replay(data)
