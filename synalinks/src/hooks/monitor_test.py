# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import os
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from mlflow.entities import SpanType

from synalinks.src import testing
from synalinks.src.backend import ChatMessage
from synalinks.src.backend import ChatMessages
from synalinks.src.backend import ChatRole
from synalinks.src.backend import DataModel
from synalinks.src.backend import EmbeddingRequest
from synalinks.src.backend import Field
from synalinks.src.hooks import monitor as monitor_module
from synalinks.src.hooks.monitor import _GLOBAL_SPANS_REGISTRY
from synalinks.src.hooks.monitor import MLFLOW_TRACE_SESSION_KEY
from synalinks.src.hooks.monitor import MLFLOW_TRACE_USER_KEY
from synalinks.src.hooks.monitor import Monitor
from synalinks.src.hooks.monitor import call_span
from synalinks.src.hooks.monitor import current_trace_context
from synalinks.src.hooks.monitor import experiment_id_of
from synalinks.src.hooks.monitor import root_trace_ids_since
from synalinks.src.hooks.monitor import root_trace_mark
from synalinks.src.hooks.monitor import set_call_output
from synalinks.src.hooks.monitor import trace_context
from synalinks.src.modules import Input
from synalinks.src.modules.decision_models import DecisionModel
from synalinks.src.modules.embedding_models import EmbeddingModel
from synalinks.src.modules.language_models import LanguageModel
from synalinks.src.modules.module import current_call_id
from synalinks.src.testing.test_utils import mock_decision_model


def _new_monitor(module):
    """Build a Monitor without running its real `__init__` (avoids MLflow setup)."""
    monitor = Monitor.__new__(Monitor)
    monitor.set_module(module)
    return monitor


def _span_type(module):
    """Span type `on_call_begin` opens for a call of `module`."""
    monitor = _new_monitor(module)
    monitor.call_start_times = {}
    monitor._setup_done = True
    with patch("synalinks.src.hooks.monitor.mlflow") as mock_mlflow:
        monitor.on_call_begin("span-type-call", parent_call_id="span-type-parent")
    _GLOBAL_SPANS_REGISTRY.pop("span-type-call", None)
    return mock_mlflow.start_span_no_context.call_args.kwargs["span_type"]


class MonitorSpanTypeTest(testing.TestCase):
    def test_language_model_maps_to_chat_model(self):
        module = LanguageModel(model="ollama/mistral")
        self.assertEqual(_span_type(module), SpanType.CHAT_MODEL)

    def test_decision_model_maps_to_chat_model(self):
        module = DecisionModel(model="typesafe/jev-latest")
        self.assertEqual(_span_type(module), SpanType.CHAT_MODEL)

    def test_embedding_model_maps_to_embedding(self):
        module = EmbeddingModel(model="ollama/all-minilm")
        self.assertEqual(_span_type(module), SpanType.EMBEDDING)

    def test_orchestrator_modules_map_to_chain(self):
        """`Generator` / `ChainOfThought` / `SelfCritique` are
        orchestrators that wrap an LM call: the actual `CHAT_MODEL`
        span is emitted by the inner `LanguageModel`, so these wrappers
        belong to `SpanType.CHAIN` (MLflow convention)."""
        for class_name in ("Generator", "ChainOfThought", "SelfCritique"):
            fake_module = type(class_name, (), {"name": "x", "description": ""})()
            self.assertEqual(_span_type(fake_module), SpanType.CHAIN)


class MonitorEndToEndTest(testing.TestCase):
    """Exercise the full hook pipeline on LM/EM with a real `Monitor`
    instance, mocking out `litellm` and MLflow's tracing surface so we
    don't actually start a tracking server."""

    def _make_monitor(self):
        monitor = Monitor.__new__(Monitor)
        monitor.tracking_uri = None
        monitor.experiment_name = "test"
        monitor.call_start_times = {}
        monitor._spans = {}
        import logging

        monitor.logger = logging.getLogger("monitor_test")
        monitor._setup_done = True  # skip resolving the experiment
        return monitor

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.aembedding")
    async def test_embedding_model_call_traces_without_crashing(
        self, mock_embedding, mock_mlflow
    ):
        mock_embedding.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
        fake_span = AsyncMock()
        fake_span.set_attributes = lambda *a, **kw: None
        fake_span.set_inputs = lambda *a, **kw: None
        fake_span.set_outputs = lambda *a, **kw: None
        fake_span.set_status = lambda *a, **kw: None
        fake_span.end = lambda: None
        mock_mlflow.start_span_no_context.return_value = fake_span

        monitor = self._make_monitor()
        em = EmbeddingModel(model="ollama/all-minilm", hooks=[monitor])

        result = await em(EmbeddingRequest(texts=["hello world"]))

        self.assertEqual(result.get_json(), {"embeddings": [[0.1, 0.2]]})
        # Begin + end → span created exactly once.
        self.assertEqual(mock_mlflow.start_span_no_context.call_count, 1)
        span_type = mock_mlflow.start_span_no_context.call_args.kwargs["span_type"]
        self.assertEqual(span_type, SpanType.EMBEDDING)

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_language_model_call_traces_without_crashing(
        self, mock_completion, mock_mlflow
    ):
        mock_completion.return_value = {"choices": [{"message": {"content": "Hi there"}}]}
        fake_span = AsyncMock()
        fake_span.set_attributes = lambda *a, **kw: None
        fake_span.set_inputs = lambda *a, **kw: None
        fake_span.set_outputs = lambda *a, **kw: None
        fake_span.set_status = lambda *a, **kw: None
        fake_span.end = lambda: None
        mock_mlflow.start_span_no_context.return_value = fake_span

        monitor = self._make_monitor()
        lm = LanguageModel(model="ollama/mistral", hooks=[monitor])
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Hello")]
        )

        result = await lm(messages)

        self.assertEqual(
            result.get_json(),
            ChatMessage(role=ChatRole.ASSISTANT, content="Hi there").get_json(),
        )
        self.assertEqual(mock_mlflow.start_span_no_context.call_count, 1)
        span_type = mock_mlflow.start_span_no_context.call_args.kwargs["span_type"]
        self.assertEqual(span_type, SpanType.CHAT_MODEL)

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_monitor_forwards_trace_context_to_span(
        self, mock_completion, mock_mlflow
    ):
        mock_completion.return_value = {"choices": [{"message": {"content": "Hi"}}]}
        fake_span = AsyncMock()
        fake_span.set_attributes = lambda *a, **kw: None
        fake_span.set_inputs = lambda *a, **kw: None
        fake_span.set_outputs = lambda *a, **kw: None
        fake_span.set_status = lambda *a, **kw: None
        fake_span.end = lambda: None
        mock_mlflow.start_span_no_context.return_value = fake_span

        monitor = self._make_monitor()
        lm = LanguageModel(model="ollama/mistral", hooks=[monitor])
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Hello")]
        )

        await lm(messages)
        kwargs = mock_mlflow.start_span_no_context.call_args.kwargs
        self.assertIsNone(kwargs["metadata"])
        self.assertEqual(
            kwargs["tags"],
            {"synalinks.program": "language_model", "synalinks.phase": "inference"},
        )

        with trace_context(
            user_id="user-123", session_id="session-123", tags={"env": "test"}
        ):
            await lm(messages)
        kwargs = mock_mlflow.start_span_no_context.call_args.kwargs
        self.assertEqual(
            kwargs["metadata"],
            {
                MLFLOW_TRACE_USER_KEY: "user-123",
                MLFLOW_TRACE_SESSION_KEY: "session-123",
            },
        )
        self.assertEqual(
            kwargs["tags"],
            {
                "env": "test",
                "synalinks.program": "language_model",
                "synalinks.phase": "inference",
            },
        )


class MonitorExperimentTest(testing.TestCase):
    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_spans_start_in_the_hook_experiment_not_the_active_one(
        self, mock_completion, mock_mlflow
    ):
        """MLflow's active experiment is process-wide: a trace must start in
        the experiment this hook resolved, whatever another thread set since."""
        mock_completion.return_value = {"choices": [{"message": {"content": "Hi"}}]}
        fake_span = AsyncMock()
        fake_span.set_attributes = lambda *a, **kw: None
        fake_span.set_inputs = lambda *a, **kw: None
        fake_span.set_outputs = lambda *a, **kw: None
        fake_span.set_status = lambda *a, **kw: None
        fake_span.end = lambda: None
        mock_mlflow.start_span_no_context.return_value = fake_span
        lookup = mock_mlflow.MlflowClient.return_value.get_experiment_by_name
        lookup.return_value.experiment_id = "exp-mine"

        monitor = Monitor(experiment_name="mine")
        lm = LanguageModel(model="ollama/mistral", hooks=[monitor])
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Hello")]
        )
        await lm(messages)
        mock_mlflow.set_experiment("theirs")
        await lm(messages)

        for call in mock_mlflow.start_span_no_context.call_args_list:
            self.assertEqual(call.kwargs["experiment_id"], "exp-mine")

    @patch("synalinks.src.hooks.monitor.mlflow")
    def test_a_child_span_starts_in_its_parent_trace(self, mock_mlflow):
        """Only a trace's root names the experiment. MLflow fails to start a
        child span that names one (`'_Span' object has no attribute '_span'`),
        which lost every span under a program's root, its model calls too."""
        root_span = AsyncMock()
        root_span.set_attributes = lambda *a, **kw: None
        root_span.set_inputs = lambda *a, **kw: None
        root_span.end = lambda: None
        mock_mlflow.start_span_no_context.return_value = root_span
        lookup = mock_mlflow.MlflowClient.return_value.get_experiment_by_name
        lookup.return_value.experiment_id = "exp-mine"

        monitor = Monitor(experiment_name="mine")
        monitor.set_module(LanguageModel(model="ollama/mistral"))
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Hello")]
        )
        monitor.on_call_begin("root-call", inputs=(messages,))
        monitor.on_call_begin(
            "child-call", parent_call_id="root-call", inputs=(messages,)
        )

        root, child = mock_mlflow.start_span_no_context.call_args_list
        self.assertEqual(root.kwargs["experiment_id"], "exp-mine")
        self.assertIs(child.kwargs["parent_span"], root_span)
        self.assertIsNone(child.kwargs["experiment_id"])


class MonitorTracerProviderTest(testing.TestCase):
    def test_setup_leaves_the_tracer_provider_alone(self):
        """`mlflow.set_experiment` resets MLflow's tracer provider, which ends
        the export of every span still open: with MLflow's OTLP dual export,
        the copy of a trace lost the program's root and every module span
        started before a model's first call. Resolving the experiment, new or
        existing, must leave the provider alone."""
        import tempfile

        import mlflow
        from mlflow.tracing.provider import provider

        previous_uri = mlflow.get_tracking_uri()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            uri = "sqlite:///" + os.path.join(tmp, "mlflow.db").replace("\\", "/")
            try:
                mlflow.set_tracking_uri(uri)
                warmup = mlflow.MlflowClient().create_experiment("warmup")
                # The provider is now initialized: a reset would run.
                mlflow.start_span_no_context("warmup", experiment_id=warmup).end()
                with patch.object(provider, "reset") as reset:
                    first = Monitor(tracking_uri=uri, experiment_name="mine")
                    first._setup_mlflow()
                    second = Monitor(tracking_uri=uri, experiment_name="mine")
                    second._setup_mlflow()
                reset.assert_not_called()
                mine = mlflow.MlflowClient().get_experiment_by_name("mine")
                self.assertEqual(first._experiment_id, mine.experiment_id)
                self.assertEqual(second._experiment_id, mine.experiment_id)
            finally:
                mlflow.set_tracking_uri(previous_uri)
                # Nothing traced later exports to the deleted store.
                mlflow.tracing.provider.reset()


class ExperimentIdOfTest(testing.TestCase):
    def _client(self, found=None, create_error=None):
        client = MagicMock()
        client.get_experiment_by_name.return_value = found
        client.create_experiment.return_value = "exp-new"
        client.create_experiment.side_effect = create_error
        return client

    def test_an_existing_experiment_is_used(self):
        found = MagicMock(experiment_id="exp-1", lifecycle_stage="active")
        client = self._client(found=found)
        self.assertEqual(experiment_id_of(client, "mine"), "exp-1")
        client.create_experiment.assert_not_called()

    def test_a_missing_experiment_is_created(self):
        self.assertEqual(experiment_id_of(self._client(), "mine"), "exp-new")

    def test_a_deleted_experiment_is_refused(self):
        import mlflow

        found = MagicMock(experiment_id="exp-1", lifecycle_stage="deleted")
        with self.assertRaises(mlflow.exceptions.MlflowException):
            experiment_id_of(self._client(found=found), "mine")

    def test_a_failed_creation_says_why(self):
        """Only a creation that lost a race to another thread finds the
        experiment afterwards; any other failure is MLflow's to report."""
        import mlflow

        refused = mlflow.exceptions.MlflowException("permission denied")
        client = self._client(create_error=refused)
        with self.assertRaises(mlflow.exceptions.MlflowException) as raised:
            experiment_id_of(client, "mine")
        self.assertIs(raised.exception, refused)


class TraceContextTest(testing.TestCase):
    def test_no_context_by_default(self):
        self.assertIsNone(current_trace_context())

    def test_user_and_session_map_to_mlflow_reserved_keys(self):
        with trace_context(user_id="user-123", session_id="session-123"):
            ctx = current_trace_context()
        self.assertEqual(
            ctx["metadata"],
            {
                MLFLOW_TRACE_USER_KEY: "user-123",
                MLFLOW_TRACE_SESSION_KEY: "session-123",
            },
        )
        self.assertEqual(ctx["tags"], {})
        self.assertIsNone(current_trace_context())

    def test_nested_contexts_merge_innermost_wins(self):
        with trace_context(user_id="user-1", tags={"env": "prod"}):
            with trace_context(session_id="s-2", metadata={"turn": 3}):
                ctx = current_trace_context()
                self.assertEqual(
                    ctx["metadata"],
                    {
                        MLFLOW_TRACE_USER_KEY: "user-1",
                        MLFLOW_TRACE_SESSION_KEY: "s-2",
                        "turn": "3",
                    },
                )
                self.assertEqual(ctx["tags"], {"env": "prod"})
            self.assertEqual(
                current_trace_context()["metadata"], {MLFLOW_TRACE_USER_KEY: "user-1"}
            )
        self.assertIsNone(current_trace_context())

    async def test_concurrent_tasks_see_their_own_context(self):
        import asyncio

        async def handle(user):
            with trace_context(user_id=user):
                await asyncio.sleep(0)
                return current_trace_context()["metadata"][MLFLOW_TRACE_USER_KEY]

        users = await asyncio.gather(handle("a"), handle("b"))
        self.assertEqual(list(users), ["a", "b"])


class RootTraceRegistryTest(testing.TestCase):
    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_root_traces_recorded_in_call_order(self, mock_completion, mock_mlflow):
        mock_completion.return_value = {"choices": [{"message": {"content": "Hi"}}]}
        spans = []

        def make_span(**kwargs):
            span = AsyncMock()
            span.trace_id = f"tr-{len(spans)}"
            span.set_attributes = lambda *a, **kw: None
            span.set_inputs = lambda *a, **kw: None
            span.set_outputs = lambda *a, **kw: None
            span.set_status = lambda *a, **kw: None
            span.end = lambda: None
            spans.append(span)
            return span

        mock_mlflow.start_span_no_context.side_effect = make_span
        monitor = MonitorEndToEndTest._make_monitor(self)
        lm = LanguageModel(model="ollama/mistral", hooks=[monitor])
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Hello")]
        )

        before = root_trace_mark()
        await lm(messages)
        mark = root_trace_mark()
        import asyncio

        await asyncio.gather(lm(messages), lm(messages), lm(messages))

        self.assertEqual(root_trace_ids_since(mark), ["tr-1", "tr-2", "tr-3"])
        self.assertEqual(len(root_trace_ids_since(before)), 4)
        self.assertEqual(root_trace_ids_since(root_trace_mark()), [])


class _RecordingSpan:
    """Fake live span that records what the hook sets on it."""

    def __init__(self):
        self.attributes = {}
        self.inputs = None
        self.outputs = None
        self.status = None
        self.trace_id = "tr-1"

    def set_attributes(self, attributes):
        self.attributes.update(attributes)

    def set_inputs(self, inputs):
        self.inputs = inputs

    def set_outputs(self, outputs):
        self.outputs = outputs

    def set_status(self, status):
        self.status = status

    def add_event(self, event):
        pass

    def end(self):
        pass


class _LinkedSpan(_RecordingSpan):
    """A recording span with the ids MLflow gives a live span: its parent's span id."""

    count = 0

    def __init__(self, parent_span=None, **kwargs):
        super().__init__()
        _LinkedSpan.count += 1
        self.name = kwargs.get("name")
        self.span_id = f"sp-{_LinkedSpan.count}"
        self.parent_id = parent_span.span_id if parent_span else None


class CallOutputTest(testing.TestCase):
    def _make_monitor(self):
        monitor = Monitor.__new__(Monitor)
        monitor.tracking_uri = None
        monitor.experiment_name = "test"
        monitor.call_start_times = {}
        monitor._setup_done = True
        return monitor

    def _modules(self, enclosing, seen):
        from synalinks.src.backend import DataModel
        from synalinks.src.modules import Module

        class Inner(Module):
            async def call(self, inputs, training=False):
                seen["call_id"] = current_call_id()
                seen["span"] = call_span()
                seen["set"] = set_call_output({"summary": "short"}, enclosing=enclosing)
                return inputs

        class Sibling(Module):
            async def call(self, inputs, training=False):
                return inputs

        class Outer(Module):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.inner = Inner(
                    name="inner", hooks=[CallOutputTest._make_monitor(self)]
                )
                self.sibling = Sibling(
                    name="sibling", hooks=[CallOutputTest._make_monitor(self)]
                )

            async def call(self, inputs, training=False):
                await self.sibling(inputs)
                return await self.inner(inputs)

        class Query(DataModel):
            query: str

        return Outer(name="outer", hooks=[self._make_monitor()]), Query(
            query="the whole trajectory"
        )

    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_a_call_traces_the_output_it_sets_and_so_do_the_calls_around_it(
        self, mock_mlflow
    ):
        spans = []
        mock_mlflow.start_span_no_context.side_effect = lambda **kwargs: (
            spans.append(_LinkedSpan(**kwargs)) or spans[-1]
        )
        seen = {}
        outer, query = self._modules(enclosing=True, seen=seen)
        self.assertIsNone(current_call_id())
        self.assertIsNone(call_span())
        await outer(query)
        by_name = {s.name: s for s in spans}
        inner = next(s for s in spans if s is seen["span"])
        self.assertEqual(inner.outputs, {"summary": "short"})
        self.assertEqual(by_name["Outer:outer"].outputs, {"summary": "short"})
        # A sibling that ended before is not around the call: its own output stands.
        self.assertEqual(
            by_name["Sibling:sibling"].outputs,
            {"data": [{"query": "the whole trajectory"}]},
        )
        self.assertEqual(len(seen["set"]), 2)
        self.assertEqual(seen["set"][0], seen["call_id"])
        self.assertEqual(monitor_module._CALL_OUTPUTS, {})

    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_a_call_alone_traces_the_output_it_sets(self, mock_mlflow):
        spans = []
        mock_mlflow.start_span_no_context.side_effect = lambda **kwargs: (
            spans.append(_LinkedSpan(**kwargs)) or spans[-1]
        )
        seen = {}
        outer, query = self._modules(enclosing=False, seen=seen)
        await outer(query)
        by_name = {s.name: s for s in spans}
        self.assertEqual(seen["span"].outputs, {"summary": "short"})
        self.assertEqual(
            by_name["Outer:outer"].outputs, {"data": [{"query": "the whole trajectory"}]}
        )
        self.assertEqual(seen["set"], [seen["call_id"]])

    @patch("synalinks.src.hooks.monitor.mlflow")
    def test_a_call_that_set_its_output_is_not_serialized(self, mock_mlflow):
        from synalinks.src.modules import Module

        class Unserializable:
            def get_schema(self):
                raise AssertionError("serialized")

            def get_json(self):
                raise AssertionError("serialized")

        class Whole(Module):
            async def call(self, inputs, training=False):
                return inputs

        monitor = self._make_monitor()
        monitor.set_module(Whole(name="whole"))
        span = _LinkedSpan(name="whole")
        monitor_module._GLOBAL_SPANS_REGISTRY["whole-call"] = span
        monitor.call_start_times["whole-call"] = 0.0
        self.assertEqual(
            set_call_output({"summary": "short"}, call_id="whole-call"), ["whole-call"]
        )
        monitor.on_call_end("whole-call", outputs=Unserializable())
        self.assertEqual(span.outputs, {"summary": "short"})
        self.assertEqual(span.status, "OK")

    def test_a_call_no_monitor_traces_sets_nothing(self):
        self.assertEqual(set_call_output({"summary": "x"}, call_id="untraced"), [])
        self.assertEqual(monitor_module._CALL_OUTPUTS, {})


class MonitorStandardAttributesTest(testing.TestCase):
    def _make_monitor(self):
        monitor = Monitor.__new__(Monitor)
        monitor.tracking_uri = None
        monitor.experiment_name = "test"
        monitor.call_start_times = {}
        monitor._setup_done = True
        return monitor

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_language_model_span_carries_usage_cost_model_and_chat(
        self, mock_completion, mock_mlflow
    ):
        from litellm.types.utils import Choices
        from litellm.types.utils import Message
        from litellm.types.utils import ModelResponse
        from litellm.types.utils import Usage

        response = ModelResponse(
            choices=[Choices(message=Message(content="Hi there"), finish_reason="stop")],
            usage=Usage(prompt_tokens=12, completion_tokens=3, total_tokens=15),
        )
        response._hidden_params = {"response_cost": 0.0021}
        mock_completion.return_value = response
        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span

        lm = LanguageModel(model="openai/gpt-4o-mini", hooks=[self._make_monitor()])
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Hello")]
        )
        await lm(messages)

        self.assertEqual(span.attributes["mlflow.llm.model"], "openai/gpt-4o-mini")
        self.assertEqual(span.attributes["mlflow.llm.provider"], "openai")
        self.assertEqual(span.attributes["mlflow.message.format"], "openai")
        self.assertEqual(
            span.attributes["mlflow.chat.tokenUsage"],
            {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        )
        self.assertEqual(span.attributes["mlflow.llm.cost"], {"total_cost": 0.0021})
        self.assertEqual(span.inputs["messages"], [{"role": "user", "content": "Hello"}])
        self.assertIn("data", span.inputs)
        choice = span.outputs["choices"][0]
        self.assertEqual(choice["message"]["content"], "Hi there")
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["finish_reason"], "stop")
        tags = mock_mlflow.start_span_no_context.call_args.kwargs["tags"]
        self.assertEqual(tags["synalinks.phase"], "inference")

    @patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-key"})
    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_decision_model_span_like_language_model(self, mock_mlflow):
        class Billing(DataModel):
            is_billing: bool = Field(description="Is the ticket about billing?")

        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span
        dm = DecisionModel(model="typesafe/jev-latest", hooks=[self._make_monitor()])
        mock_decision_model(dm, {"is_billing": {"type": "noul", "noul": 0.9}})
        messages = ChatMessages(
            messages=[ChatMessage(role=ChatRole.USER, content="Charged twice.")]
        )

        await dm(messages, schema=Billing.get_schema())

        self.assertEqual(
            mock_mlflow.start_span_no_context.call_args.kwargs["span_type"],
            SpanType.CHAT_MODEL,
        )
        self.assertEqual(span.attributes["mlflow.llm.model"], "typesafe/jev-latest")
        self.assertEqual(span.attributes["mlflow.llm.provider"], "typesafe")
        self.assertEqual(span.attributes["mlflow.message.format"], "openai")
        self.assertEqual(
            span.attributes["mlflow.chat.tokenUsage"],
            {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
        )
        self.assertAlmostEqual(
            span.attributes["mlflow.llm.cost"]["total_cost"], 100 * 0.042e-6
        )
        self.assertEqual(
            span.inputs["messages"], [{"role": "user", "content": "Charged twice."}]
        )
        choice = span.outputs["choices"][0]
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], '{"is_billing": true}')
        # The raw answers keep the probabilities the output values leave out.
        self.assertEqual(
            span.outputs["answers"], {"is_billing": {"type": "noul", "noul": 0.9}}
        )
        # A real call logs JSON data only, not the target schema.
        self.assertNotIn("kwargs", span.inputs)
        self.assertEqual(
            span.attributes["synalinks.response_model"], "typesafe/jev-1.13.0"
        )
        self.assertTrue(span.attributes["synalinks.success"])

    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_schema_is_logged_only_for_symbolic_calls(self, mock_mlflow):
        class Billing(DataModel):
            is_billing: bool = Field(description="Is the ticket about billing?")

        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span
        dm = DecisionModel(model="typesafe/jev-latest", hooks=[self._make_monitor()])

        await dm(Input(data_model=ChatMessages), schema=Billing.get_schema())

        self.assertTrue(span.attributes["synalinks.is_symbolic"])
        self.assertEqual(span.inputs["kwargs"]["schema"], Billing.get_schema())
        self.assertEqual(span.inputs["data"], [ChatMessages.get_schema()])

    @patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-key"})
    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_decision_model_failure_and_fallback_spans(self, mock_mlflow):
        class Billing(DataModel):
            is_billing: bool = Field(description="Is the ticket about billing?")

        spans = []

        def start_span(**kwargs):
            spans.append(_RecordingSpan())
            return spans[-1]

        mock_mlflow.start_span_no_context.side_effect = start_span
        messages = ChatMessages(messages=[ChatMessage(role=ChatRole.USER, content="x")])

        # Every attempt fails: the call returns `None`, and its span says so.
        dm = DecisionModel(
            model="typesafe/jev-latest", retry=1, hooks=[self._make_monitor()]
        )
        mock_decision_model(dm, 503)
        with self.assertWarns(UserWarning):
            self.assertIsNone(await dm(messages, schema=Billing.get_schema()))
        self.assertEqual(spans[0].status, "ERROR")
        self.assertFalse(spans[0].attributes["synalinks.success"])
        self.assertIn(
            "ServiceUnavailableError", spans[0].attributes["synalinks.exception"]
        )

        # A fallback answers: its usage is on its own span, not on the
        # failed primary's too.
        spans.clear()
        fallback = DecisionModel(
            model="typesafe/jev-1.13.0", hooks=[self._make_monitor()]
        )
        mock_decision_model(fallback, {"is_billing": {"type": "noul", "noul": 0.9}})
        dm = DecisionModel(
            model="typesafe/jev-latest",
            retry=1,
            fallback=fallback,
            hooks=[self._make_monitor()],
        )
        mock_decision_model(dm, 503)
        with self.assertWarns(UserWarning):
            result = await dm(messages, schema=Billing.get_schema())
        self.assertEqual(result.get_json(), {"is_billing": True})
        primary, secondary = spans
        self.assertEqual(primary.status, "ERROR")
        self.assertTrue(primary.attributes["synalinks.fallback"])
        self.assertNotIn("mlflow.chat.tokenUsage", primary.attributes)
        self.assertEqual(secondary.status, "OK")
        self.assertEqual(
            secondary.attributes["mlflow.chat.tokenUsage"]["total_tokens"], 110
        )

    @patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-key"})
    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_decision_model_cache_hit_span(self, mock_mlflow):
        class Billing(DataModel):
            is_billing: bool = Field(description="Is the ticket about billing?")

        spans = []

        def start_span(**kwargs):
            spans.append(_RecordingSpan())
            return spans[-1]

        mock_mlflow.start_span_no_context.side_effect = start_span
        dm = DecisionModel(
            model="typesafe/jev-latest",
            cache_dir=self.get_temp_dir(),
            hooks=[self._make_monitor()],
        )
        mock_decision_model(dm, {"is_billing": {"type": "noul", "noul": 0.9}})
        messages = ChatMessages(messages=[ChatMessage(role=ChatRole.USER, content="x")])

        await dm(messages, schema=Billing.get_schema())
        await dm(messages, schema=Billing.get_schema())

        self.assertEqual(dm.cumulated_cache_hits, 1)
        self.assertEqual(len(spans), 2)
        self.assertIn("mlflow.chat.tokenUsage", spans[0].attributes)
        self.assertTrue(spans[1].attributes["synalinks.cache_hit"])
        self.assertNotIn("mlflow.chat.tokenUsage", spans[1].attributes)

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_language_model_failure_and_fallback_spans(
        self, mock_completion, mock_mlflow
    ):
        from litellm.types.utils import Choices
        from litellm.types.utils import Message
        from litellm.types.utils import ModelResponse
        from litellm.types.utils import Usage

        spans = []

        def start_span(**kwargs):
            spans.append(_RecordingSpan())
            return spans[-1]

        mock_mlflow.start_span_no_context.side_effect = start_span
        messages = ChatMessages(messages=[ChatMessage(role=ChatRole.USER, content="x")])

        # Every attempt fails: the call returns `None`, and its span says so.
        mock_completion.side_effect = ValueError("provider down")
        lm = LanguageModel(model="ollama/mistral", retry=1, hooks=[self._make_monitor()])
        with self.assertWarns(UserWarning):
            self.assertIsNone(await lm(messages))
        self.assertEqual(spans[0].status, "ERROR")
        self.assertFalse(spans[0].attributes["synalinks.success"])
        self.assertIn("provider down", spans[0].attributes["synalinks.exception"])

        # A fallback answers: its usage is on its own span, not on the
        # failed primary's too.
        spans.clear()

        async def completion(*args, **kwargs):
            if kwargs["model"].endswith("mistral"):
                raise ValueError("provider down")
            return ModelResponse(
                choices=[Choices(message=Message(content="ok"))],
                usage=Usage(prompt_tokens=5, completion_tokens=1, total_tokens=6),
            )

        mock_completion.side_effect = completion
        fallback = LanguageModel(model="ollama/qwen3", hooks=[self._make_monitor()])
        lm = LanguageModel(
            model="ollama/mistral",
            retry=1,
            fallback=fallback,
            hooks=[self._make_monitor()],
        )
        with self.assertWarns(UserWarning):
            result = await lm(messages)
        self.assertEqual(result.get("content"), "ok")
        primary, secondary = spans
        self.assertEqual(primary.status, "ERROR")
        self.assertTrue(primary.attributes["synalinks.fallback"])
        self.assertNotIn("mlflow.chat.tokenUsage", primary.attributes)
        self.assertEqual(secondary.status, "OK")
        self.assertEqual(
            secondary.attributes["mlflow.chat.tokenUsage"]["total_tokens"], 6
        )

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_usage_without_cost_sets_no_cost_attribute(
        self, mock_completion, mock_mlflow
    ):
        from litellm.types.utils import Choices
        from litellm.types.utils import Message
        from litellm.types.utils import ModelResponse
        from litellm.types.utils import Usage

        mock_completion.return_value = ModelResponse(
            choices=[Choices(message=Message(content="ok"))],
            usage=Usage(prompt_tokens=5, completion_tokens=1, total_tokens=6),
        )
        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span
        lm = LanguageModel(model="ollama/mistral", hooks=[self._make_monitor()])
        await lm(ChatMessages(messages=[ChatMessage(role=ChatRole.USER, content="x")]))
        self.assertIn("mlflow.chat.tokenUsage", span.attributes)
        self.assertNotIn("mlflow.llm.cost", span.attributes)

    @patch("synalinks.src.hooks.monitor.mlflow")
    @patch("litellm.acompletion")
    async def test_collecting_another_monitor_keeps_live_spans(
        self, mock_completion, mock_mlflow
    ):
        # Every monitor shares the span registry. A stale monitor (say, from an
        # earlier program) garbage-collected while another's call is in flight
        # must end only its own spans, not wipe the live call's.
        import gc

        from litellm.types.utils import Choices
        from litellm.types.utils import Message
        from litellm.types.utils import ModelResponse
        from litellm.types.utils import Usage

        from synalinks.src.hooks import monitor as monitor_module

        stale = self._make_monitor()
        stale_span = _RecordingSpan()
        stale_span.ended = False
        stale_span.end = lambda *args, **kwargs: setattr(stale_span, "ended", True)
        stale.call_start_times["stale-call"] = 0.0
        monitor_module._GLOBAL_SPANS_REGISTRY["stale-call"] = stale_span

        async def completion(*args, **kwargs):
            nonlocal stale
            stale = None
            gc.collect()  # the stale monitor is collected mid-call
            return ModelResponse(
                choices=[Choices(message=Message(content="ok"))],
                usage=Usage(prompt_tokens=5, completion_tokens=1, total_tokens=6),
            )

        mock_completion.side_effect = completion
        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span
        lm = LanguageModel(model="ollama/mistral", hooks=[self._make_monitor()])
        await lm(ChatMessages(messages=[ChatMessage(role=ChatRole.USER, content="x")]))
        self.assertIn("mlflow.chat.tokenUsage", span.attributes)
        # ...while the stale monitor's own unfinished span was ended.
        self.assertTrue(stale_span.ended)
        self.assertNotIn("stale-call", monitor_module._GLOBAL_SPANS_REGISTRY)

    @patch("synalinks.src.hooks.monitor.mlflow")
    async def test_module_with_registered_prompt_links_it_on_span(self, mock_mlflow):
        from synalinks.src.backend import DataModel
        from synalinks.src.modules import Module

        class Query(DataModel):
            query: str

        class Echo(Module):
            async def call(self, inputs, training=False):
                return inputs

        from mlflow.entities.model_registry import PromptVersion

        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span
        module = Echo(name="echo", hooks=[self._make_monitor()])
        module._mlflow_prompt_version = PromptVersion(
            name="prog.echo", version=3, template="hello {{ inputs }}"
        )
        with patch("mlflow.tracing.trace_manager.InMemoryTraceManager") as manager:
            await module(Query(query="q"))
        self.assertEqual(
            span.attributes["mlflow.linkedPrompts"],
            '[{"name": "prog.echo", "version": "3"}]',
        )
        manager.get_instance.return_value.register_prompt.assert_called_once()
        self.assertNotIn("mlflow.llm.model", span.attributes)
        self.assertNotIn("mlflow.chat.tokenUsage", span.attributes)

        # A version restored by `Program.load()` is a plain record: the span
        # attribute is still set, the trace-level registration skipped.
        span = _RecordingSpan()
        mock_mlflow.start_span_no_context.return_value = span
        module._mlflow_prompt_version = type(
            "PV", (), {"name": "prog.echo", "version": 4, "uri": "prompts:/prog.echo/4"}
        )()
        with patch("mlflow.tracing.trace_manager.InMemoryTraceManager") as manager:
            await module(Query(query="q"))
        self.assertEqual(
            span.attributes["mlflow.linkedPrompts"],
            '[{"name": "prog.echo", "version": "4"}]',
        )
        manager.get_instance.return_value.register_prompt.assert_not_called()
