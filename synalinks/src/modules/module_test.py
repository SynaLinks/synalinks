# Modified from: keras/src/layers/layer_test.py
# Original authors: François Chollet et al. (Keras Team)
# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import asyncio

from synalinks.src import backend
from synalinks.src import modules
from synalinks.src import programs
from synalinks.src import testing
from synalinks.src.saving import object_registration
from synalinks.src.saving import serialization_lib


class ModuleTest(testing.TestCase):
    async def test_compute_output_spec(self):
        class Query(backend.DataModel):
            query: str

        # Case: single output
        class TestModule(modules.Module):
            async def call(self, x):
                assert False  # Should never be called.

            async def compute_output_spec(self, inputs):
                return backend.SymbolicDataModel(data_model=inputs)

        module = TestModule()
        self.assertEqual(
            (await module(backend.SymbolicDataModel(data_model=Query))).get_schema(),
            backend.standardize_schema(Query.get_schema()),
        )

        # Case: tuple output
        class TestModule(modules.Module):
            async def call(self, x):
                assert False  # Should never be called.

            async def compute_output_spec(self, inputs):
                return (
                    backend.SymbolicDataModel(data_model=inputs),
                    backend.SymbolicDataModel(data_model=inputs),
                )

        module = TestModule()
        out = await module(backend.SymbolicDataModel(data_model=Query))
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        self.assertEqual(
            out[0].get_schema(), backend.standardize_schema(Query.get_schema())
        )
        self.assertEqual(
            out[1].get_schema(), backend.standardize_schema(Query.get_schema())
        )

        # Case: list output
        class TestModule(modules.Module):
            async def call(self, x):
                assert False  # Should never be called.

            async def compute_output_spec(self, inputs):
                return [
                    backend.SymbolicDataModel(data_model=inputs),
                    backend.SymbolicDataModel(data_model=inputs),
                ]

        module = TestModule()
        out = await module(backend.SymbolicDataModel(data_model=Query))

        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 2)
        self.assertEqual(
            out[0].get_schema(), backend.standardize_schema(Query.get_schema())
        )
        self.assertEqual(
            out[1].get_schema(), backend.standardize_schema(Query.get_schema())
        )

        # Case: dict output
        class TestModule(modules.Module):
            async def call(self, x):
                assert False  # Should never be called.

            async def compute_output_spec(self, inputs):
                return {
                    "1": backend.SymbolicDataModel(data_model=inputs),
                    "2": backend.SymbolicDataModel(data_model=inputs),
                }

        module = TestModule()
        out = await module(backend.SymbolicDataModel(data_model=Query))

        self.assertIsInstance(out, dict)
        self.assertEqual(len(out), 2)
        self.assertEqual(
            out["1"].get_schema(), backend.standardize_schema(Query.get_schema())
        )
        self.assertEqual(
            out["2"].get_schema(), backend.standardize_schema(Query.get_schema())
        )

    async def test_concurrent_calls_have_isolated_call_context(self):
        # Regression test for GH#63: the per-call `CallContext` used to live in
        # `threading.local` global state. An asyncio event loop runs many
        # coroutines on one thread, so two modules awaited concurrently
        # (`asyncio.gather`) shared (and corrupted) a single context between
        # `await` points: `call_id`/`parent_call_id` were overwritten and the
        # first call to return detached the other's still-running context.
        # The context now lives in a `contextvars.ContextVar`, so each
        # concurrent call keeps a private, stable context for its lifetime.

        class Query(backend.DataModel):
            x: int

        class CtxProbe(modules.Module):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.observed = {}

            async def call(self, inputs, training=False):
                ctx_before = self._get_call_context()
                id_before = ctx_before.call_id if ctx_before else None
                # Yield to the sibling coroutine so a shared context would be
                # clobbered here.
                await asyncio.sleep(0.02)
                ctx_after = self._get_call_context()
                id_after = ctx_after.call_id if ctx_after else None
                self.observed = {
                    "same_ctx_object": ctx_before is ctx_after,
                    "call_id_stable": id_before == id_after,
                    "training_seen": training,
                }
                return inputs

            async def compute_output_spec(self, inputs, training=False):
                return inputs

        a = CtxProbe(name="a")
        b = CtxProbe(name="b")
        await asyncio.gather(
            a(Query(x=1).to_json_data_model(), training=True),
            b(Query(x=2).to_json_data_model(), training=False),
        )

        for probe in (a, b):
            self.assertTrue(probe.observed["same_ctx_object"])
            self.assertTrue(probe.observed["call_id_stable"])
        # `training` is captured per-call and must not leak between siblings.
        self.assertTrue(a.observed["training_seen"])
        self.assertFalse(b.observed["training_seen"])

    async def test_auto_build_traces_on_symbolic_inputs_for_eager_calls(self):
        """Auto-build must not run the real forward pass on concrete inputs.

        An eager call on a module with unbuilt sub-modules triggers a trace
        of `call()` to discover the output schema. That trace has to happen
        on *symbolic* inputs; otherwise a module like `Generator` would issue
        a real LM request just to build itself, then another for the actual
        call.
        """

        class Query(backend.DataModel):
            query: str

        class Inner(modules.Module):
            async def call(self, inputs):
                return inputs

            async def compute_output_spec(self, inputs):
                return inputs

        class Outer(modules.Module):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.inner = Inner()
                self.concrete_calls = 0
                self.symbolic_calls = 0

            async def call(self, inputs):
                if backend.is_symbolic_data_model(inputs):
                    self.symbolic_calls += 1
                else:
                    self.concrete_calls += 1
                return await self.inner(inputs)

        outer = Outer()
        self.assertFalse(outer.built)
        result = await outer(Query(query="a").to_json_data_model())
        self.assertTrue(outer.built)
        self.assertTrue(outer.inner.built)
        self.assertEqual(result.get("query"), "a")
        # One symbolic trace for the build, one concrete run for the call.
        self.assertEqual(outer.symbolic_calls, 1)
        self.assertEqual(outer.concrete_calls, 1)

        # Subsequent eager calls don't re-trace.
        await outer(Query(query="b").to_json_data_model())
        self.assertEqual(outer.symbolic_calls, 1)
        self.assertEqual(outer.concrete_calls, 2)

    async def test_custom_build_receives_a_single_input(self):
        """A custom `build` is called with the data model of a one-input call."""

        class Query(backend.DataModel):
            query: str

        class Recorder(modules.Module):
            async def build(self, inputs):
                self.fields = tuple(inputs.get_schema()["properties"])

            async def call(self, inputs):
                return inputs

            async def compute_output_spec(self, inputs):
                return inputs

        recorder = Recorder()
        await recorder(modules.Input(data_model=Query))
        self.assertTrue(recorder.built)
        self.assertEqual(recorder.fields, ("query",))

        # A one-element list is still unwrapped to its data model.
        recorder = Recorder()
        await recorder([modules.Input(data_model=Query)])
        self.assertEqual(recorder.fields, ("query",))

    async def test_custom_build_receives_a_one_key_dict_whole(self):
        """A custom `build` is called with a one-key dict, not its key `0`."""

        class Query(backend.DataModel):
            query: str

        class Recorder(modules.Module):
            async def build(self, inputs):
                self.keys = tuple(inputs)

            async def call(self, inputs):
                return inputs

            async def compute_output_spec(self, inputs):
                return inputs

        recorder = Recorder()
        await recorder({"q": modules.Input(data_model=Query)})
        self.assertEqual(recorder.keys, ("q",))

    async def test_build_config_round_trips_the_input_schema(self):
        """A program rebuilds a custom module with the schema it was built with."""

        class Query(backend.DataModel):
            query: str

        @object_registration.register_synalinks_serializable()
        class SchemaKeeper(modules.Module):
            async def build(self, inputs):
                self.schema = inputs.get_schema()

            async def call(self, inputs):
                return inputs

            async def compute_output_spec(self, inputs):
                return backend.SymbolicDataModel(data_model=inputs)

        inputs = modules.Input(data_model=Query)
        outputs = await SchemaKeeper(name="keeper")(inputs)
        program = programs.Program(inputs=inputs, outputs=outputs)
        keeper = program.get_module("keeper")

        restored = programs.Program.from_config(program.get_config())
        restored_keeper = restored.get_module("keeper")
        self.assertTrue(restored_keeper.built)
        self.assertEqual(restored_keeper.schema, keeper.schema)

    async def test_build_config_round_trips_every_build_argument(self):
        """A module built with several arguments is rebuilt with all their schemas."""

        class Query(backend.DataModel):
            query: str

        class Answer(backend.DataModel):
            answer: str

        @object_registration.register_synalinks_serializable()
        class Pair(modules.Module):
            async def build(self, first, second):
                self.schemas = (first.get_schema(), second.get_schema())

        pair = Pair()
        await pair.build(
            backend.SymbolicDataModel(data_model=Query),
            backend.SymbolicDataModel(data_model=Answer),
        )

        config = serialization_lib.serialize_synalinks_object(pair)
        restored = serialization_lib.deserialize_synalinks_object(config)
        self.assertTrue(restored.built)
        self.assertEqual(restored.schemas, pair.schemas)

    async def _hook_parents(self, gather):
        # A parent awaiting two children, one after the other or concurrently:
        # each child's hooks must name the parent's call as their parent.
        from synalinks.src.hooks.hook import Hook

        class Query(backend.DataModel):
            x: int

        class Recording(Hook):
            def __init__(self, seen):
                super().__init__()
                self.seen = seen

            def on_call_begin(self, call_id, parent_call_id=None, **kwargs):
                self.seen.append(("begin", self.module.name, call_id, parent_call_id))

            def on_call_end(self, call_id, parent_call_id=None, **kwargs):
                self.seen.append(("end", self.module.name, call_id, parent_call_id))

        class Child(modules.Module):
            async def call(self, inputs, training=False):
                await asyncio.sleep(0)
                return inputs

            async def compute_output_spec(self, inputs, training=False):
                return inputs

        class Parent(modules.Module):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.a = Child(name="a")
                self.b = Child(name="b")

            async def call(self, inputs, training=False):
                if gather:
                    await asyncio.gather(self.a(inputs), self.b(inputs))
                else:
                    await self.a(inputs)
                    await self.b(inputs)
                return inputs

            async def compute_output_spec(self, inputs, training=False):
                return inputs

        seen = []
        parent = Parent(name="parent")
        for module in (parent, parent.a, parent.b):
            hook = Recording(seen)
            hook.set_module(module)
            module.add_hook(hook)
        await parent(Query(x=1).to_json_data_model())

        ids = {name: call_id for _, name, call_id, _ in seen}
        parents = {(event, name): parent_id for event, name, _, parent_id in seen}
        self.assertIsNone(parents[("begin", "parent")])
        for name in ("a", "b"):
            self.assertEqual(parents[("begin", name)], ids["parent"])
            self.assertEqual(parents[("end", name)], ids["parent"])

    async def test_sequential_children_share_their_parent(self):
        await self._hook_parents(gather=False)

    async def test_concurrent_children_share_their_parent(self):
        await self._hook_parents(gather=True)

    async def _parent_after_a_failure(self, failing_hook):
        # A call that fails before it runs (a hook's begin, or a bad positional
        # argument) must not leave its id behind for the next call in the task.
        from synalinks.src.hooks.hook import Hook

        class Query(backend.DataModel):
            x: int

        class Echo(modules.Module):
            async def call(self, inputs, training=False):
                return inputs

            async def compute_output_spec(self, inputs, training=False):
                return inputs

        class Recording(Hook):
            def __init__(self, seen, fail):
                super().__init__()
                self.seen, self.fail = seen, fail

            def on_call_begin(self, call_id, parent_call_id=None, **kwargs):
                self.seen.append(("begin", parent_call_id))
                if self.fail:
                    raise RuntimeError("broken hook")

            def on_call_end(self, call_id, parent_call_id=None, **kwargs):
                self.seen.append(("end", kwargs.get("exception")))

        seen = []
        broken = Echo(name="broken")
        hook = Recording(seen, fail=failing_hook)
        hook.set_module(broken)
        broken.add_hook(hook)
        with self.assertRaises(Exception):
            if failing_hook:
                await broken(Query(x=1).to_json_data_model())
            else:
                await broken("not a data model")
        if not failing_hook:
            self.assertEqual(seen[-1][0], "end")
            self.assertIsNotNone(seen[-1][1])

        seen.clear()
        after = Echo(name="after")
        hook = Recording(seen, fail=False)
        hook.set_module(after)
        after.add_hook(hook)
        await after(Query(x=1).to_json_data_model())
        self.assertEqual(seen[0], ("begin", None))

    async def test_a_hook_failing_at_begin_leaves_no_parent_behind(self):
        await self._parent_after_a_failure(failing_hook=True)

    async def test_a_call_failing_before_it_runs_ends_its_hooks(self):
        await self._parent_after_a_failure(failing_hook=False)

    async def test_a_functional_programs_second_node_reports_the_program(self):
        from synalinks.src.hooks.hook import Hook
        from synalinks.src.modules.core.identity import Identity
        from synalinks.src.modules.core.input_module import Input
        from synalinks.src.programs.program import Program

        class Query(backend.DataModel):
            x: int

        class Recording(Hook):
            def __init__(self, seen):
                super().__init__()
                self.seen = seen

            def on_call_begin(self, call_id, parent_call_id=None, **kwargs):
                self.seen.append((self.module.name, call_id, parent_call_id))

        x0 = Input(data_model=Query)
        x1 = await Identity(name="first")(x0)
        x2 = await Identity(name="second")(x1)
        program = Program(inputs=x0, outputs=x2, name="two_steps")
        seen = []
        for module in {id(m): m for m in program._flatten_modules()}.values():
            hook = Recording(seen)
            hook.set_module(module)
            module.add_hook(hook)
        await program(Query(x=1).to_json_data_model())

        names = {call_id: name for name, call_id, _ in seen}
        parents = {name: names.get(parent) for name, _, parent in seen}
        self.assertEqual(parents["first"], "two_steps")
        self.assertEqual(parents["second"], "two_steps")


class _Resource:
    """A sandbox or a database connection, as far as `close` is concerned."""

    def __init__(self, fails=False):
        self.closed = 0
        self.fails = fails

    async def aclose(self):
        self.closed += 1
        if self.fails:
            raise RuntimeError("cannot close")


class _Holder(modules.Module):
    """Holds a resource it was handed and one it built, and a child doing the same."""

    def __init__(self, given=None, child=None, **kwargs):
        super().__init__(**kwargs)
        self.given = self._own(given, given=given)
        self.made = self._own(_Resource())
        self.child = child

    async def call(self, inputs, training=False):
        return inputs


class ModuleCloseTest(testing.TestCase):
    async def test_close_releases_what_the_module_built_not_what_it_was_given(self):
        given = _Resource()
        holder = _Holder(given=given)
        await holder.close()
        self.assertEqual((holder.made.closed, given.closed), (1, 0))

    async def test_close_reaches_submodules_and_is_idempotent(self):
        child = _Holder()
        parent = _Holder(child=child)
        await parent.close()
        await parent.close()
        # Released once, however many times the module is closed.
        self.assertEqual((parent.made.closed, child.made.closed), (1, 1))

    async def test_a_resource_that_fails_to_close_warns_and_the_rest_still_close(self):
        holder = _Holder(child=_Holder())
        holder._own(_Resource(fails=True))
        with self.assertWarnsRegex(UserWarning, "cannot close"):
            await holder.close()
        self.assertEqual((holder.made.closed, holder.child.made.closed), (1, 1))

    async def test_close_reaches_a_submodule_built_where_tracking_is_off(self):
        # As a metric's clone is built inside `compile`: its submodules are not tracked.
        from synalinks.src.utils import tracking

        with tracking.DotNotTrackScope():
            parent = _Holder(child=_Holder())
        self.assertEqual(parent._modules, [])
        await parent.close()
        self.assertEqual(parent.child.made.closed, 1)

    async def test_a_module_held_twice_or_in_a_cycle_is_closed_once(self):
        child = _Holder()
        parent = _Holder(child=child)
        parent.again = [child]
        child.back = parent  # a cycle
        await parent.close()
        self.assertEqual((parent.made.closed, child.made.closed), (1, 1))

    def test_auto_config_records_constructor_args(self):
        class Prefixer(modules.Module):
            def __init__(self, prefix="> ", name=None, description=None, trainable=True):
                super().__init__(name=name, description=description, trainable=trainable)
                self.prefix = prefix

        class Holder(modules.Module):
            def __init__(self, obj=None, name=None):
                super().__init__(name=name)
                self.obj = obj

        self.assertEqual(Prefixer(prefix="# ", name="p").get_config()["prefix"], "# ")
        with self.assertRaises(NotImplementedError):
            Holder(obj=object()).get_config()
