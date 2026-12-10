# License Apache 2.0
"""The guide end to end with a scripted agent: no language model, no tokens.

The scripted patch grows the hidden layer by one unit, relu(1000 * (y - 1)), wired to
"right": it adds the rule, keeps every other label, and replays exactly on network B.
"""

import asyncio
import json
import unittest
from unittest.mock import patch

try:
    from examples.weight_space_programming import run
except ImportError:  # the `neural` extra (keras, jax) is optional
    run = None

REFERENCE = """
def patch(network):
    import copy
    net = copy.deepcopy(network)
    dense = [l for l in net["architecture"]["config"]["layers"] if l["class_name"] == "Dense"]
    hidden, out = dense[0], dense[-1]
    hidden["config"]["units"] += 1
    out["build_config"]["input_shape"][-1] += 1
    w = net["weights"]
    kernels = [p for p in w if p.endswith("/kernel")]
    biases = [p for p in w if p.endswith("/bias")]
    w[kernels[0]] = [row + [v] for row, v in zip(w[kernels[0]], [0.0, 1000.0])]
    w[biases[0]] = w[biases[0]] + [-1000.0]
    w[kernels[-1]] = w[kernels[-1]] + [[-1000.0, 1000.0]]
    return net
"""


def agent_turn(code):
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "run_python_code", "arguments": json.dumps({"code": code})},
    }
    return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}


@unittest.skipIf(run is None, "requires the `neural` extra (keras, jax)")
class GuideTest(unittest.TestCase):
    def test_scripted_patch_adds_the_rule_and_replays_on_b(self):
        code = f"print(evaluate(patch={REFERENCE!r}))\nsubmit(result={{'patch': {REFERENCE!r}}})"
        with patch("litellm.acompletion", side_effect=[agent_turn(code)]):
            result = asyncio.run(run.main("ollama/mistral", 5, 4, 0, None))
        self.assertTrue(result["session"]["accepted"], result["session"].get("reason"))
        self.assertEqual(result["A after fit"], {"band": 1.0, "kept": 1.0})
        self.assertEqual(result["B replay"], {"band": 1.0, "kept": 1.0})
        self.assertLess(result["A before"]["band"], 0.9)


if __name__ == "__main__":
    unittest.main()
