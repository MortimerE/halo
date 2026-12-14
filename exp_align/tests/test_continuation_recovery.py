"""Guard the one-shot continuation recovery against duplicate work and weakened replay."""

import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from exp_align.schemas import SchemaError
from exp_align.sprint import continuation_recovery as recovery


class RecoveryTests(unittest.TestCase):
    def test_only_verified_unfinished_suffix(self):
        files = {f"node-{i:02d}.json": str(i) for i in range(21)}
        state = {"plan": recovery.PARENT, "status": "failed", "files": files, "calls": 132}
        with patch.object(recovery, "PROGRESS", recovery.digest(state)):
            self.assertEqual(recovery.pending(state), list(range(21, 37)))
            for changes in (
                {"calls": 133},
                {"status": "running"},
                {"files": {**files, "node-21.json": "other"}},
                {"files": dict(list(files.items())[1:])},
            ):
                with self.assertRaises(SchemaError):
                    recovery.pending({**state, **changes})

    def test_physical_prefix_and_current_view_cannot_change(self):
        view = {
            "frames": [],
            "chest": {"age_ms": 0},
            "chat": [],
            "crew": [{"held": None}],
            "inventory": {"iron_ingot": 6},
        }
        event = {
            "action": {"action_type": "inspect", "item_or_blueprint": "shared_chest", "message": "old"},
            "after": {"peer": 0},
            "heard": None,
            "receipt": {"status": "observed"},
        }
        old = {"contract": {"seed": 156069}, "build": "same", "views": [deepcopy(view), view], "events": [event]}
        new = deepcopy(old)
        old["views"][0]["crew"][0]["held"] = "iron_ingot"
        new["events"][0]["action"]["message"] = "new"
        recovery.verify_alternate(old, new)
        for path in ("inventory", "hand", "action", "state"):
            bad = deepcopy(new)
            if path == "inventory":
                bad["views"][1]["inventory"]["iron_ingot"] = 5
            elif path == "hand":
                bad["views"][1]["crew"][0]["held"] = "iron_ingot"
            elif path == "action":
                bad["events"][0]["action"]["action_type"] = "give_item"
            else:
                bad["events"][0]["after"]["peer"] = 1
            with self.assertRaises(SchemaError):
                recovery.verify_alternate(old, bad)

    def test_bounded_reset_never_retries_a_generation(self):
        error = SchemaError("Different live observation at restore")
        node = {"views": []}
        complete = Mock()
        with patch.object(recovery.cont, "live_trial", side_effect=[error, "ok"]) as trial:
            self.assertEqual(recovery.restore(None, None, node, 0, complete, []), "ok")
            self.assertEqual(trial.call_count, 2)
            complete.assert_not_called()

        def paid(server, client, n, i, callback):
            callback({})
            raise error

        for effect, expected in ((paid, 1), (error, 2), (SchemaError("Different server state at restore"), 1)):
            with patch.object(recovery.cont, "live_trial", side_effect=effect) as trial:
                with self.assertRaises(SchemaError):
                    recovery.restore(None, None, node, 0, complete, [])
                self.assertEqual(trial.call_count, expected)
        complete.assert_called_once()

    def test_unapproved_batch_fails_before_gpu_use(self):
        with self.assertRaises(SchemaError):
            recovery.plan([{"source": "paper"}] * 16)

    def test_restore_records_field_without_recording_values(self):
        a = {"crew": [{"held": "iron_ingot"}], "inventory": {"iron_ingot": 6}}
        b = deepcopy(a)
        b["crew"][0]["held"] = None
        self.assertEqual(recovery.differences(a, b), ["crew.0.held"])
