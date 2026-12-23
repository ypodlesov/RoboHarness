import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from soma_control_flow import KeyStepRetryState, TaskDecomposeState
from soma_memory import MemoryBank


class EvalStateTests(unittest.TestCase):
    def test_chain_advances_on_its_predicate_before_full_success(self):
        goals = {"milk_1": "Put milk in basket", "cream_cheese_1": "Put cream cheese in basket"}
        chain = TaskDecomposeState()
        self.assertFalse(chain.update_from_control_flags({"subtasks": ["Pick up milk"]}, goals))
        plan = {"subtasks": [{"goal": key, "desc": desc} for key, desc in goals.items()]}
        self.assertTrue(chain.update_from_control_flags(plan, goals))
        self.assertFalse(chain.maybe_advance({"subtask_cream_cheese_1": [1.0]}))
        self.assertFalse(chain.maybe_advance({"subtask_milk_1": [1.0]}))
        self.assertTrue(chain.maybe_advance({"subtask_milk_1": [1.0]}))
        self.assertEqual(chain.current.goal, "cream_cheese_1")
        with self.assertLogs(level="INFO") as log:
            self.assertTrue(chain.maybe_advance({"subtask_cream_cheese_1": [1.0]}, timed_out=True))
        self.assertIn("Subtask cream_cheese_1 succeeded", log.output[0])

    def test_retry_does_not_rearm_from_repeated_plan(self):
        state = KeyStepRetryState()
        flags = {"key_steps": {"start": 1, "end": 2, "timeout_grace": 1}}
        state.update_from_control_flags(flags)
        self.assertFalse(state.should_trigger(step=2, success_any=False))
        self.assertTrue(state.should_trigger(step=3, success_any=False))
        state.mark_triggered()
        state.update_from_control_flags(flags)
        self.assertFalse(state.should_trigger(step=4, success_any=False))

    def test_memory_reopens_after_concurrent_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryBank(directory, dimension=3)
            vector = np.ones(3, dtype=np.float32)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i: memory.add_experience(vector, str(i), False, "video", "frame"), range(12)))
            reopened = MemoryBank(directory, dimension=3)
            self.assertEqual(len(reopened.retrieve(vector, partition="failure", top_k=20)), 12)


if __name__ == "__main__":
    unittest.main()
