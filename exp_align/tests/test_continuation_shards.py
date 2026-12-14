import unittest

from exp_align.schemas import SchemaError
from exp_align.sprint import continuation_shards as shards


class ShardTests(unittest.TestCase):
    def test_balanced_nonoverlapping_tail(self):
        parts = shards.partition([2, 2, 1, 2, 2, 2, 1, 2, 1, 2, 2])
        self.assertEqual(len(parts), 6)
        self.assertEqual(sorted(i for part in parts for i in part), list(range(26, 37)))
        self.assertLessEqual(max(map(len, parts)), 2)
        with self.assertRaises(SchemaError):
            shards.partition([2] * 12)

    def test_boundary_requires_five_sealed_groups_and_complete_call_count(self):
        state = {
            "plan": shards.PLAN,
            "status": "running",
            "files": {f"node-{i:02d}.json": str(i) for i in range(21, 26)},
            "excluded": {},
            "calls": 54,
        }
        shards.boundary(state)
        for changes in ({"calls": 55}, {"plan": "wrong"}, {"files": {}}, {"excluded": {"node-25.json": {}}}):
            with self.assertRaises(SchemaError):
                shards.boundary({**state, **changes})
