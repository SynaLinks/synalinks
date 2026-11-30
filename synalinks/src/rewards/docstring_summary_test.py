# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import inspect

import synalinks
from synalinks.src import testing


class DocstringSummaryTest(testing.TestCase):
    def test_reward_and_metric_summaries_are_one_full_line(self):
        """The summary line is the user-facing description: one complete line."""
        for namespace in (synalinks.rewards, synalinks.metrics):
            for name, obj in vars(namespace).items():
                if not (inspect.isclass(obj) or inspect.isfunction(obj)):
                    continue
                lines = inspect.getdoc(obj).split("\n")
                with self.subTest(name=f"{namespace.__name__}.{name}"):
                    self.assertTrue(lines[0].endswith("."), lines[0])
                    self.assertFalse("".join(lines[1:2]).strip(), lines[1:2])
