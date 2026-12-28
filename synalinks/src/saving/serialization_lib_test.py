# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

from synalinks.src import testing
from synalinks.src.saving import serialization_lib


class SafeModeTest(testing.TestCase):
    def test_safe_mode_refuses_non_synalinks_modules(self):
        config = {
            "module": "subprocess",
            "class_name": "function",
            "config": "getoutput",
            "registered_name": "getoutput",
        }
        with self.assertRaisesRegex(TypeError, "safe_mode"):
            serialization_lib.deserialize_synalinks_object(config)
        fn = serialization_lib.deserialize_synalinks_object(config, safe_mode=False)
        self.assertEqual(fn.__name__, "getoutput")

    def test_safe_mode_refuses_non_modeling_apis(self):
        for module, name in [
            ("synalinks.utils", "get_file"),
            ("synalinks.config", "enable_unsafe_deserialization"),
            ("synalinks", "config.set_api_base"),
            ("builtins", "deserialize"),
        ]:
            config = {
                "module": module,
                "class_name": "function",
                "config": name,
                "registered_name": name,
            }
            with self.assertRaisesRegex(ValueError, "not a modeling"):
                serialization_lib.deserialize_synalinks_object(config)

    def test_safe_mode_refuses_internal_functions(self):
        config = {
            "module": "synalinks.src.utils.file_utils",
            "class_name": "function",
            "config": "get_file",
            "registered_name": "get_file",
        }
        with self.assertRaisesRegex(ValueError, "SynalinksSaveable"):
            serialization_lib.deserialize_synalinks_object(config)
        fn = serialization_lib.deserialize_synalinks_object(config, safe_mode=False)
        self.assertEqual(fn.__name__, "get_file")

    def test_safe_mode_resolves_modeling_functions(self):
        config = {
            "module": "synalinks.rewards",
            "class_name": "function",
            "config": "exact_match",
            "registered_name": "exact_match",
        }
        fn = serialization_lib.deserialize_synalinks_object(config)
        self.assertEqual(fn.__name__, "exact_match")
