# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)
"""Online tests: each built-in benchmark streams a few real rows from the Hub.

The other tests mock ``load_dataset``, so a dataset the Hub renamed or moved
(``gsm8k`` is now ``openai/gsm8k``) or a row the templates no longer fit only
shows up here.
"""

import importlib

from synalinks.src import testing
from synalinks.src.datasets.built_in.benchmarks_test import _BENCHMARKS


class BenchmarksOnlineTest(testing.TestCase):
    def test_every_benchmark_streams_rows_from_the_hub(self):
        for name in _BENCHMARKS:
            with self.subTest(benchmark=name):
                mod = importlib.import_module(f"synalinks.src.datasets.built_in.{name}")
                batches = list(mod.iterable_dataset(batch_size=1, limit=2))
                self.assertEqual(len(batches), 2)
                for x, y in batches:
                    self.assertIsInstance(x[0], mod.get_input_data_model())
                    self.assertIsInstance(y[0], mod.get_output_data_model())
