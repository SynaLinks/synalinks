# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import subprocess
import sys

from synalinks.src import testing

# A process that imports synalinks, seeds it, and opens one OpenTelemetry span: the ids
# MLflow and any OTLP exporter give its trace.
_SEEDED_SPAN = """
import synalinks
from opentelemetry.sdk.trace import TracerProvider

synalinks.set_seed(123)
context = TracerProvider().get_tracer("t").start_span("s").get_span_context()
print(context.trace_id, context.span_id)
"""


class ConfigTest(testing.TestCase):
    def test_observability_turns_off_for_what_is_built_after(self):
        from synalinks.src.backend import config
        from synalinks.src.hooks.hook_list import HookList
        from synalinks.src.hooks.monitor import Monitor

        uri, name = config._MLFLOW_TRACKING_URI, config._MLFLOW_EXPERIMENT_NAME
        try:
            config.enable_observability(
                tracking_uri="sqlite:///x.db", experiment_name="e"
            )
            config.disable_observability()
            self.assertFalse(config.is_observability_enabled())
            hooks = HookList(hooks=[])
            self.assertFalse(any(isinstance(h, Monitor) for h in hooks.hooks))
            # Where it would trace stays as set.
            self.assertEqual(config._MLFLOW_TRACKING_URI, "sqlite:///x.db")
        finally:
            config.disable_observability()
            config._MLFLOW_TRACKING_URI, config._MLFLOW_EXPERIMENT_NAME = uri, name

    def test_seeded_processes_never_share_trace_ids(self):
        """OpenTelemetry draws ids from the process-wide `random`: seeding it replays
        them."""
        ids = [
            subprocess.run(
                [sys.executable, "-c", _SEEDED_SPAN],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()[-2:]
            for _ in range(2)
        ]
        self.assertNotEqual(ids[0][0], ids[1][0])
        self.assertNotEqual(ids[0][1], ids[1][1])
