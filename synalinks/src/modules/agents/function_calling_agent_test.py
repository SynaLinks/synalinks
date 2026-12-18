# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import json
import os
import tempfile
import warnings
from unittest.mock import patch

from synalinks.src import testing
from synalinks.src.backend import ChatMessage
from synalinks.src.backend import ChatMessages
from synalinks.src.backend import DataModel
from synalinks.src.backend import Field
from synalinks.src.backend import is_chat_messages
from synalinks.src.backend.common.op_scope import op_scope
from synalinks.src.modules.agents.function_calling_agent import FunctionCallingAgent
from synalinks.src.modules.core.input_module import Input
from synalinks.src.modules.core.tool import Tool
from synalinks.src.modules.language_models import LanguageModel
from synalinks.src.modules.language_models.language_model import StreamingIterator
from synalinks.src.programs import Program
from synalinks.src.saving.object_registration import register_synalinks_serializable


def _lm_response(*, content=None, reasoning_content=None, tool_calls=None):
    """Build a litellm-shaped response for the native function-calling path.

    `tool_calls` is a list of `{"name": ..., "arguments": {...}}` (flat
    synalinks shape); this helper wraps each into the OpenAI nested
    `{id, type, function}` envelope and JSON-encodes the arguments (a
    string is sent as written: what the model wrote, valid JSON or not).
    """
    message = {"content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": (
                        tc["arguments"]
                        if isinstance(tc["arguments"], str)
                        else json.dumps(tc["arguments"])
                    ),
                },
            }
            for i, tc in enumerate(tool_calls)
        ]
    return {"choices": [{"message": message}]}


@register_synalinks_serializable()
async def calculate(expression: str):
    """Calculate the result of a mathematical expression.

    Args:
        expression (str): The mathematical expression to calculate, such as
            '2 + 2'. The expression can contain numbers, operators (+, -, *, /),
            parentheses, and spaces.
    """
    if not all(char in "0123456789+-*/(). " for char in expression):
        return {
            "result": None,
            "log": "Error: invalid characters in expression",
        }
    try:
        # Evaluate the mathematical expression safely
        result = round(float(eval(expression, {"__builtins__": None}, {})), 2)
        return {
            "result": result,
            "log": "Successfully executed",
        }
    except Exception as e:
        return {
            "result": None,
            "log": f"Error: {e}",
        }


@register_synalinks_serializable()
async def thinking(thinking: str):
    """Think about something.

    Args:
        thinking (str): Your step by step thinking.
    """
    return {
        "thinking": thinking,
    }


@register_synalinks_serializable()
async def get_weather(location: str):
    """Get weather information for a location.
    Args:
        location (str): The location to get weather for.
    """
    # Mock weather data
    weather_data = {
        "New York": {"temp": 22, "condition": "Sunny"},
        "London": {"temp": 15, "condition": "Cloudy"},
        "Tokyo": {"temp": 28, "condition": "Rainy"},
    }

    if location in weather_data:
        return {
            "location": location,
            "temperature": weather_data[location]["temp"],
            "condition": weather_data[location]["condition"],
            "success": True,
        }
    else:
        return {"location": location, "error": "Location not found", "success": False}


@register_synalinks_serializable()
async def failing_tool(should_fail: bool = True):
    """A tool that intentionally fails for testing error handling.
    Args:
        should_fail (bool): Whether the tool should fail.
    """
    if should_fail:
        raise ValueError("This tool was designed to fail")
    return {"status": "success"}


class FunctionCallingAgentTest(testing.TestCase):
    async def test_agent_instantiation(self):
        """Test basic agent instantiation."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
            Tool(thinking),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
        )(inputs)
        program = Program(
            inputs=inputs,
            outputs=outputs,
            name="function_calling_agent_test",
        )
        self.assertIsNotNone(program)

    async def test_agent_temperature_parameter(self):
        """Test that temperature is correctly passed to generators."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]

        agent = FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            temperature=0.7,
            name="temp_test",
        )

        # Verify temperature is stored
        self.assertEqual(agent.temperature, 0.7)
        # Verify temperature is passed to tool_calls_generator
        self.assertEqual(agent.tool_calls_generator.temperature, 0.7)

    async def test_agent_reasoning_effort_parameter(self):
        """Test that reasoning_effort is correctly passed to generators."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]

        agent = FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            reasoning_effort="low",
            name="reasoning_test",
        )

        # Verify reasoning_effort is stored
        self.assertEqual(agent.reasoning_effort, "low")
        # Verify reasoning_effort is passed to tool_calls_generator
        self.assertEqual(agent.tool_calls_generator.reasoning_effort, "low")

    async def test_agent_default_reasoning_effort_is_none(self):
        """Test that default reasoning_effort is None (not 'low' like ChainOfThought)."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]

        agent = FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            use_chain_of_thought=True,
            name="default_test",
        )

        # FunctionCallingAgent should default to None (no reasoning)
        # But its ChainOfThought generators will default to "low"
        self.assertIsNone(agent.reasoning_effort)
        # The ChainOfThought inside defaults None to "low"
        self.assertEqual(agent.tool_calls_generator.reasoning_effort, "low")

    @patch("litellm.acompletion")
    async def test_autonomous_mode_simple_calculation(self, mock_completion):
        """Autonomous mode issues a native tool call, runs it, then finalizes."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
            Tool(thinking),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=3,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="autonomous_calculation_test",
        )

        mock_completion.side_effect = [
            # Iter 1: native tool call to `calculate`.
            _lm_response(
                content="Adding the two numbers.",
                tool_calls=[
                    {"name": "calculate", "arguments": {"expression": "152648 + 485"}}
                ],
            ),
            # Iter 2: no tool calls: the reply is the answer.
            _lm_response(content="The calculation is done; the result is 153133."),
        ]

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="How much is 152648 + 485?",
                ),
            ]
        )
        result = await agent(input_messages)

        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))
        messages = result.get("messages", [])
        roles = [m.get("role") for m in messages]
        # The tool actually executed: an assistant tool-call followed by a
        # tool-result message carrying `calculate`'s output (153133).
        self.assertIn("assistant", roles)
        self.assertIn("tool", roles)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertTrue(
            any("153133" in json.dumps(m.get("content")) for m in tool_msgs),
            f"calculate result not found in tool messages: {tool_msgs}",
        )
        self.assertEqual(
            result.get("messages")[-1]["content"],
            "The calculation is done; the result is 153133.",
        )

    @patch("litellm.acompletion")
    async def test_arguments_that_are_no_json_are_the_tool_error(self, mock_completion):
        """Invalid JSON arguments fail the call, as a tool error the model reads."""
        language_model = LanguageModel(model="ollama/mistral")
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=[Tool(calculate)],
            autonomous=True,
            max_iterations=3,
        )(inputs)
        agent = Program(inputs=inputs, outputs=outputs, name="bad_arguments_test")
        mock_completion.side_effect = [
            _lm_response(
                tool_calls=[{"name": "calculate", "arguments": '{"expression": "1 +'}]
            ),
            _lm_response(content="I could not compute it."),
            _lm_response(content="Sorry, the calculation failed."),
        ]
        result = await agent(
            ChatMessages(messages=[ChatMessage(role="user", content="1 + 1?")])
        )
        messages = result.get("messages", [])
        (tool_call,) = next(m for m in messages if m.get("tool_calls"))["tool_calls"]
        # Kept as the model wrote it.
        self.assertEqual(tool_call["function"]["arguments"], '{"expression": "1 +')
        (tool_message,) = [m for m in messages if m.get("role") == "tool"]
        self.assertIn("not valid JSON", tool_message["content"])

    @patch("litellm.acompletion")
    async def test_unknown_tool_is_a_tool_error(self, mock_completion):
        """A made-up tool name comes back as a tool error, in both modes."""
        language_model = LanguageModel(model="ollama/mistral")
        user = ChatMessage(role="user", content="1 + 1?")
        unknown_call = {"name": "calculator", "arguments": {"expression": "1 + 1"}}
        for autonomous in (True, False):
            agent = FunctionCallingAgent(
                language_model=language_model,
                tools=[Tool(calculate)],
                autonomous=autonomous,
                max_iterations=3,
            )
            mock_completion.side_effect = [
                _lm_response(tool_calls=[unknown_call]),
                _lm_response(content="2"),
                _lm_response(content="2"),
            ]
            messages = [user]
            if not autonomous:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content="",
                        tool_calls=[
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression": "1 + 1"}',
                                },
                            }
                        ],
                    )
                )
            result = await agent(ChatMessages(messages=messages))
            tool_messages = [
                m for m in result.get("messages", []) if m.get("role") == "tool"
            ]
            self.assertIn("Unknown tool 'calculator'", tool_messages[0]["content"])

    @patch("litellm.acompletion")
    async def test_autonomous_mode_complex_calculation(self, mock_completion):
        """Autonomous mode runs a multi-step expression through `calculate`."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
            Tool(thinking),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=5,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="complex_calculation_test",
        )

        # (150 + 250) * 2 / 4 + 100 == 300
        mock_completion.side_effect = [
            _lm_response(
                content="Evaluating the full expression in one shot.",
                tool_calls=[
                    {
                        "name": "calculate",
                        "arguments": {"expression": "(150 + 250) * 2 / 4 + 100"},
                    }
                ],
            ),
            _lm_response(content="The expression evaluates to 300."),
            _lm_response(content="The result is 300."),
        ]

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content=(
                        "Calculate (150 + 250) * 2 / 4 and then add 100 to the result"
                    ),
                ),
            ]
        )
        result = await agent(input_messages)

        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))
        messages = result.get("messages", [])
        self.assertIn("tool", [m.get("role") for m in messages])
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertTrue(
            any("300" in json.dumps(m.get("content")) for m in tool_msgs),
            f"calculate result not found in tool messages: {tool_msgs}",
        )

    @patch("litellm.acompletion")
    async def test_autonomous_mode_returns_chat_messages_without_schema(
        self, mock_completion
    ):
        """Test that autonomous mode returns ChatMessages when no schema is provided."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=3,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="autonomous_no_schema_test",
        )

        mock_completion.side_effect = [
            # Iter 1: native tool call.
            _lm_response(
                content="I need to calculate 10 + 20.",
                tool_calls=[
                    {"name": "calculate", "arguments": {"expression": "10 + 20"}}
                ],
            ),
            # Iter 2: no tool calls: the reply is the answer.
            _lm_response(content="The calculation is complete. The result is 30."),
        ]

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="How much is 10 + 20?",
                ),
            ]
        )
        result = await agent(input_messages)

        # Verify result is ChatMessages
        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))

        # Verify messages include tool calls and tool results
        messages = result.get("messages", [])
        self.assertGreater(len(messages), 1)

        # Check that we have user, assistant with tool_calls, tool, and final assistant
        roles = [msg.get("role") for msg in messages]
        self.assertIn("user", roles)
        self.assertIn("assistant", roles)
        self.assertIn("tool", roles)
        self.assertEqual(
            messages[-1]["content"], "The calculation is complete. The result is 30."
        )

    @patch("litellm.acompletion")
    async def test_autonomous_mode_no_data_model_with_custom_input(self, mock_completion):
        """Autonomous agent with data_model=None and a non-ChatMessages input.

        The step that calls no tool is the answer (no final generator call),
        appended to the trajectory with its reasoning_content.
        """

        class Query(DataModel):
            query: str = Field(description="The user query")

        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]
        inputs = Input(data_model=Query)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=3,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="autonomous_no_schema_custom_input_test",
        )

        mock_completion.side_effect = [
            # Iter 1: native tool call.
            _lm_response(
                content="I need to add 1 + 1.",
                tool_calls=[{"name": "calculate", "arguments": {"expression": "1 + 1"}}],
            ),
            # Iter 2: no tool calls: the reply is the answer.
            _lm_response(content="The answer is 2.", reasoning_content="1 + 1 equals 2."),
        ]

        result = await agent(Query(query="How much is 1 + 1?"))

        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))
        messages = result.get("messages", [])
        # The final assistant message is the step's reply, reasoning included.
        last = messages[-1]
        self.assertEqual(last.get("role"), "assistant")
        self.assertEqual(last.get("content"), "The answer is 2.")
        self.assertEqual(last.get("reasoning_content"), "1 + 1 equals 2.")
        self.assertEqual(mock_completion.call_count, 2)

    @patch("litellm.acompletion")
    async def test_autonomous_mode_no_data_model_with_chain_of_thought(
        self, mock_completion
    ):
        """Autonomous agent with data_model=None and use_chain_of_thought=True.

        The CoT step generator reasons natively (`reasoning_content`) and
        replies in `content`: a reply without tool calls is the answer, its
        reasoning kept.
        """
        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=3,
            use_chain_of_thought=True,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="autonomous_no_schema_cot_test",
        )

        mock_completion.side_effect = [
            {
                "choices": [
                    {
                        "message": {
                            "content": "Done.",
                            "reasoning_content": "No work needed.",
                        }
                    }
                ]
            }
        ]

        input_messages = ChatMessages(messages=[ChatMessage(role="user", content="hi")])
        result = await agent(input_messages)

        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))
        last = result.get("messages")[-1]
        self.assertEqual(last.get("role"), "assistant")
        self.assertEqual(last.get("content"), "Done.")
        self.assertEqual(last.get("reasoning_content"), "No work needed.")
        self.assertEqual(mock_completion.call_count, 1)

    @patch("litellm.acompletion")
    async def test_autonomous_mode_streaming_final_answer(self, mock_completion):
        """With streaming=True and no data_model, the agent returns a
        StreamingIterator instead of a wrapped trajectory: the step that
        answers, handed over as a stream (no final generator call)."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=2,
            streaming=True,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="autonomous_streaming_test",
        )

        # The step calls no tool: its reply is the answer, handed over as a
        # stream.
        mock_completion.side_effect = [_lm_response(content="Hello world.")]

        input_messages = ChatMessages(
            messages=[ChatMessage(role="user", content="say hi")]
        )
        stream = await agent(input_messages)

        # The result must be the StreamingIterator itself, not a wrapped
        # ChatMessages; the caller drains it.
        collected = ""
        async for chunk in stream:
            collected += chunk.get("content", "")
        self.assertEqual(collected, "Hello world.")
        self.assertEqual(mock_completion.call_count, 1)

    @patch("litellm.acompletion")
    async def test_streaming_drained_to_chat_messages_in_batched_loop(
        self, mock_completion
    ):
        """Inside a batched loop (op_scope("inference"), as predict/evaluate
        run), a streaming agent drains its final answer into a concrete wrapped
        ChatMessages so the prediction stays scorable, and records the
        time-to-first-token latency onto the inference-phase counters."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=True,
            max_iterations=2,
            streaming=True,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="autonomous_streaming_batched_test",
        )

        # The step answers: its stream is drained in a batched loop.
        mock_completion.side_effect = [_lm_response(content="Hello world.")]

        input_messages = ChatMessages(
            messages=[ChatMessage(role="user", content="say hi")]
        )
        with op_scope("inference"):
            result = await agent(input_messages)

        # Concrete, scorable prediction, not a raw StreamingIterator.
        self.assertNotIsInstance(result, StreamingIterator)
        self.assertTrue(is_chat_messages(result))
        # The drained final answer is appended to the trajectory.
        contents = [m.get("content") for m in result.get_json()["messages"]]
        self.assertIn("Hello world.", contents)
        # Draining the stream recorded one inference-phase streamed call.
        self.assertEqual(language_model.inference_cumulated_streaming_calls, 1)

    @patch("litellm.acompletion")
    async def test_streaming_disabled_when_schema_provided(self, _mock_completion):
        """`streaming=True` alongside a structured `data_model` is silently
        downgraded, since structured output needs the full response."""

        class FinalAnswer(DataModel):
            answer: str = Field(description="The final answer")

        language_model = LanguageModel(model="ollama/mistral")
        agent = FunctionCallingAgent(
            language_model=language_model,
            tools=[Tool(calculate)],
            data_model=FinalAnswer,
            streaming=True,
            name="streaming_with_schema",
        )
        self.assertFalse(agent.streaming)
        self.assertFalse(agent.final_generator.streaming)

    @patch("litellm.acompletion")
    async def test_non_autonomous_mode_returns_chat_messages(self, mock_completion):
        """Test that non-autonomous mode returns ChatMessages."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=False,
            return_inputs_with_trajectory=False,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="non_autonomous_test",
        )

        mock_completion.side_effect = [
            _lm_response(
                content="I need to calculate 5 * 5.",
                tool_calls=[{"name": "calculate", "arguments": {"expression": "5 * 5"}}],
            ),
        ]

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="How much is 5 * 5?",
                ),
            ]
        )
        result = await agent(input_messages)

        # Verify result is ChatMessages (not ChatMessage)
        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))

        # Verify messages structure - only assistant message since no prior tool calls
        messages = result.get("messages", [])
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].get("role"), "assistant")

    @patch("litellm.acompletion")
    async def test_non_autonomous_mode_returns_tool_and_assistant_messages(
        self, mock_completion
    ):
        """Test non-autonomous mode returns tool messages and assistant message."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=False,
            return_inputs_with_trajectory=False,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="non_autonomous_tool_messages_test",
        )

        # Second LLM response after tool execution (no more tool calls)
        tool_calls_response = {
            "thinking": "The calculation result is 25. Task complete.",
            "tool_calls": [],
        }

        # Final generator response (ChatMessage format since no schema)
        final_response = {
            "role": "assistant",
            "content": "The result of 5 * 5 is 25.",
        }

        mock_responses = [
            {"choices": [{"message": {"content": json.dumps(tool_calls_response)}}]},
            {"choices": [{"message": {"content": json.dumps(final_response)}}]},
        ]

        mock_completion.side_effect = mock_responses

        # Input includes a previous assistant message with tool_calls
        # This simulates continuing the conversation after the user approved tool calls
        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="How much is 5 * 5?",
                ),
                ChatMessage(
                    role="assistant",
                    content="I need to calculate 5 * 5.",
                    tool_calls=[
                        {
                            "id": "test-tool-call-id",
                            "type": "function",
                            "function": {
                                "name": "calculate",
                                "arguments": {"expression": "5 * 5"},
                            },
                        }
                    ],
                ),
            ]
        )
        result = await agent(input_messages)

        # Verify result contains the new messages only (tool result + final assistant)
        # With return_inputs_with_trajectory=False, only new messages are returned
        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))

        # The result should contain only the new messages (tool result + final assistant)
        messages = result.get("messages", [])
        self.assertEqual(len(messages), 2)

        # First message should be the tool result
        self.assertEqual(messages[0].get("role"), "tool")
        self.assertEqual(messages[0].get("tool_call_id"), "test-tool-call-id")

        # Second message should be the final assistant response
        self.assertEqual(messages[1].get("role"), "assistant")

    @patch("litellm.acompletion")
    async def test_non_autonomous_mode_with_trajectory(self, mock_completion):
        """Test non-autonomous mode with return_inputs_with_trajectory=True."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=False,
            return_inputs_with_trajectory=True,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="non_autonomous_trajectory_test",
        )

        mock_completion.side_effect = [
            _lm_response(
                content="I need to calculate 3 + 3.",
                tool_calls=[{"name": "calculate", "arguments": {"expression": "3 + 3"}}],
            ),
        ]

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="How much is 3 + 3?",
                ),
            ]
        )
        result = await agent(input_messages)

        # Verify result is ChatMessages
        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))

        # Verify full trajectory is returned (user message + assistant message)
        messages = result.get("messages", [])
        self.assertGreaterEqual(len(messages), 2)
        self.assertEqual(messages[0].get("role"), "user")
        self.assertEqual(messages[-1].get("role"), "assistant")

    @patch("litellm.acompletion")
    async def test_interactive_mode_single_step(self, mock_completion):
        """Test interactive mode with single step execution."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
            Tool(thinking),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=False,
            return_inputs_with_trajectory=True,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="interactive_single_step_test",
        )

        tool_calls = {
            "thinking": "I need to calculate 152648 + 485.",
            "tool_calls": [
                {
                    "tool_name": "calculate",
                    "expression": "152648 + 485",
                }
            ],
        }

        mock_completion.return_value = {
            "choices": [{"message": {"content": json.dumps(tool_calls)}}]
        }

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="How much is 152648 + 485?",
                )
            ]
        )
        result = await agent(input_messages)

        # Verify result structure
        self.assertIsNotNone(result)
        self.assertTrue(is_chat_messages(result))
        messages = result.get("messages", [])
        self.assertGreaterEqual(len(messages), 2)
        self.assertEqual(messages[0].get("role"), "user")
        self.assertEqual(messages[-1].get("role"), "assistant")

    @patch("litellm.acompletion")
    async def test_interactive_mode_multi_step(self, mock_completion):
        """Test interactive mode with multiple steps simulation."""
        language_model = LanguageModel(model="ollama/mistral")
        tools = [
            Tool(calculate),
            Tool(thinking),
        ]
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=tools,
            autonomous=False,
            return_inputs_with_trajectory=True,
        )(inputs)
        agent = Program(
            inputs=inputs,
            outputs=outputs,
            name="interactive_multi_step_test",
        )

        mock_completion.side_effect = [
            # Step 1: calculate 100 + 200
            _lm_response(
                content="First, I need to calculate 100 + 200.",
                tool_calls=[
                    {"name": "calculate", "arguments": {"expression": "100 + 200"}}
                ],
            ),
            # Step 2: multiply result by 3
            _lm_response(
                content="Now I need to multiply 300 by 3.",
                tool_calls=[
                    {"name": "calculate", "arguments": {"expression": "300 * 3"}}
                ],
            ),
            # Step 3: no more tool calls: the reply is the answer.
            _lm_response(
                content=(
                    "The calculation is complete. 100 + 200 = 300, then 300 * 3 = 900."
                )
            ),
        ]

        input_messages = ChatMessages(
            messages=[
                ChatMessage(
                    role="user",
                    content="I need to calculate 100 + 200, then multiply by 3",
                )
            ]
        )

        # Simulate multiple interaction steps
        max_steps = 3
        for step in range(max_steps):
            result = await agent(input_messages)

            # Verify result is ChatMessages
            self.assertIsNotNone(result)
            self.assertTrue(is_chat_messages(result))

            # Get the latest assistant message
            messages = result.get("messages", [])
            if messages:
                last_message = messages[-1]
                if last_message.get("role") == "assistant":
                    tool_calls = last_message.get("tool_calls", [])
                    if not tool_calls:
                        break
                    # Continue with the result as new input
                    input_messages = result
                else:
                    break
            else:
                break

        # Verify we completed all steps
        self.assertEqual(step, 2)  # 0, 1, 2 = 3 steps

    # The root AGENTS.md body is injected verbatim (no added framing), so the
    # marker is a snippet of the file's own content.
    _AGENTS_MD_MARKER = "Always be terse."

    def _make_workdir_with_agents_md(self, body="# Conventions\nAlways be terse.\n"):
        tmpdir = tempfile.mkdtemp()
        self.addCleanup(self._cleanup_tmpdir, tmpdir)
        with open(os.path.join(tmpdir, "AGENTS.md"), "w", encoding="utf-8") as f:
            f.write(body)
        return tmpdir

    def _cleanup_tmpdir(self, tmpdir):
        import shutil

        shutil.rmtree(tmpdir, ignore_errors=True)

    async def test_agents_md_read_once_at_construction(self):
        """The root AGENTS.md is read at construction into the
        `custom_instructions` prompt variable, rendered by the agent prompt
        template under a Codex-style header (never the trainable
        instructions); nested AGENTS.md files are never read, even undecodable."""
        workdir = self._make_workdir_with_agents_md()
        nested = os.path.join(workdir, "pkg")
        os.makedirs(nested)
        with open(os.path.join(nested, "AGENTS.md"), "wb") as f:
            f.write(b"Nested rule that must NOT be injected: caf\xe9.")
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
            workdir=workdir,
        )
        self.assertIn("<custom_instructions>", agent.prompt_template)
        self.assertIn(
            "# AGENTS.md instructions from {{ item.directory }}",
            agent.prompt_template,
        )
        items = agent.prompt_variables["custom_instructions"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["directory"], ".")
        self.assertIn(self._AGENTS_MD_MARKER, items[0]["content"])
        self.assertNotIn("Nested rule", items[0]["content"])
        self.assertNotIn(self._AGENTS_MD_MARKER, agent.instructions)
        self.assertNotIn(
            self._AGENTS_MD_MARKER,
            agent.tool_calls_generator.state.get("instructions"),
        )

        # Deleting the file after construction must not change the variable:
        # it was read once and is not re-read on subsequent access.
        os.remove(os.path.join(workdir, "AGENTS.md"))
        self.assertIn(
            self._AGENTS_MD_MARKER,
            agent.prompt_variables["custom_instructions"][0]["content"],
        )

    async def test_no_workdir_means_no_custom_instructions_variable(self):
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
        )
        self.assertNotIn("custom_instructions", agent.prompt_variables)

    @patch("litellm.acompletion")
    async def test_agents_md_not_reinjected_across_interactive_steps(
        self, mock_completion
    ):
        """Feeding a returned trajectory back in must not stack AGENTS.md copies."""
        workdir = self._make_workdir_with_agents_md()
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
            autonomous=False,
            return_inputs_with_trajectory=True,
            workdir=workdir,
        )

        # Two interactive turns: the first makes one LM call (a tool call,
        # handed back to the caller), the second makes two (post-tool reply ->
        # final). All three are scripted so no call falls into the (mocked)
        # retry path. Auto-build traces on symbolic inputs, so it consumes none.
        mock_completion.side_effect = [
            _lm_response(
                content="Calculating.",
                tool_calls=[{"name": "calculate", "arguments": {"expression": "1 + 1"}}],
            ),
            # No tool call: this reply is the answer, not asked for again.
            _lm_response(content="Done: 1 + 1 = 2."),
        ]

        input_messages = ChatMessages(
            messages=[ChatMessage(role="user", content="What is 1 + 1?")]
        )

        # Two interactive turns, feeding the trajectory back into the agent.
        result = await agent(input_messages)
        result = await agent(result)
        self.assertEqual(mock_completion.call_count, 2)

        messages = result.get("messages", [])
        agents_md_count = sum(
            1
            for m in messages
            if isinstance(m.get("content"), str)
            and self._AGENTS_MD_MARKER in m["content"]
        )
        self.assertEqual(agents_md_count, 0)
        # The step generator's template carries the conventions instead,
        # exactly once per call (never stacked).
        per_call_counts = []
        for call in mock_completion.call_args_list:
            system = [
                m for m in call.kwargs.get("messages", []) if m.get("role") == "system"
            ]
            joined = "".join(str(m.get("content")) for m in system)
            per_call_counts.append(joined.count(self._AGENTS_MD_MARKER))
        self.assertEqual(per_call_counts[0], 1)
        self.assertLessEqual(max(per_call_counts), 1)

    # -- skills ---------------------------------------------------------------

    def _make_skills_root(self, name="pdf-filler", description="Fill PDF forms."):
        """Create a skills *root* containing one ``<name>/SKILL.md`` skill."""
        root = tempfile.mkdtemp()
        self.addCleanup(self._cleanup_tmpdir, root)
        skill_dir = os.path.join(root, name)
        os.makedirs(skill_dir)
        with open(os.path.join(skill_dir, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write(
                f"---\nname: {name}\ndescription: {description}\n---\n# {name}\nBody.\n"
            )
        return root

    @patch("litellm.acompletion")
    async def test_skills_discovered_at_each_call(self, mock_completion):
        """`skills` roots are discovered at each call into the
        `available_skills` prompt variable, rendered by the agent prompt
        template (not the trainable instructions, so in-context
        optimization cannot drop the listing): a skill added while the
        agent lives is listed by its next call."""
        root = self._make_skills_root()
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
            autonomous=False,
            skills=[root],
        )
        self.assertIn("<available_skills>", agent.prompt_template)
        self.assertIn("{{ skill.name }}", agent.prompt_template)
        mock_completion.return_value = _lm_response(content="Done.")
        input_messages = ChatMessages(
            messages=[ChatMessage(role="user", content="What is 1 + 1?")]
        )
        self.assertNotIn("available_skills", agent.prompt_variables)
        await agent(input_messages)
        self.assertEqual(
            agent.tool_calls_generator.prompt_variables["available_skills"],
            [{"name": "pdf-filler", "description": "Fill PDF forms."}],
        )
        skill_dir = os.path.join(root, "csv-reader")
        os.makedirs(skill_dir)
        with open(os.path.join(skill_dir, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write("---\nname: csv-reader\ndescription: Read CSV files.\n---\nBody.\n")
        await agent(input_messages)
        # The step generator's system prompt, one per call (the final-answer
        # generator keeps the default template).
        system_prompts = [
            call.kwargs["messages"][0]["content"]
            for call in mock_completion.call_args_list
            if "<available_skills>" in call.kwargs["messages"][0]["content"]
        ]
        self.assertEqual(len(system_prompts), 2)
        self.assertNotIn("csv-reader", system_prompts[0])
        self.assertIn("csv-reader", system_prompts[1])
        self.assertIn("pdf-filler", system_prompts[1])
        self.assertNotIn("<available_skills>", agent.instructions)
        self.assertNotIn(
            "<available_skills>",
            agent.tool_calls_generator.state.get("instructions"),
        )

    @patch("litellm.acompletion")
    async def test_skills_listed_with_chain_of_thought(self, mock_completion):
        """With `use_chain_of_thought`, the prompt is rendered by the
        generator inside `ChainOfThought`: the listing must reach that one."""
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
            autonomous=False,
            use_chain_of_thought=True,
            skills=[self._make_skills_root()],
        )
        mock_completion.return_value = _lm_response(content="Done.")
        await agent(ChatMessages(messages=[ChatMessage(role="user", content="Hi")]))
        system_prompts = [
            call.kwargs["messages"][0]["content"]
            for call in mock_completion.call_args_list
        ]
        self.assertTrue(any("pdf-filler" in prompt for prompt in system_prompts))

    async def test_no_skills_means_no_skills_variable(self):
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
        )
        self.assertNotIn("available_skills", agent.prompt_variables)
        self.assertEqual(agent.skills, [])

    async def test_skills_path_must_exist(self):
        with self.assertRaises(ValueError):
            FunctionCallingAgent(
                language_model=LanguageModel(model="ollama/mistral"),
                tools=[Tool(calculate)],
                skills=["/does/not/exist"],
            )

    @patch("litellm.acompletion")
    async def test_skills_injected_and_not_reinjected(self, mock_completion):
        """The available-skills block reaches every LM call's system prompt
        via the template, and never lands in the trajectory (so feeding a
        returned trajectory back in cannot stack copies)."""
        root = self._make_skills_root()
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
            autonomous=False,
            return_inputs_with_trajectory=True,
            skills=[root],
        )

        # Two interactive turns: the first makes one LM call (a tool call,
        # handed back to the caller), the second makes two (post-tool reply ->
        # final). All three are scripted so no call falls into the (mocked)
        # retry path. Auto-build traces on symbolic inputs, so it consumes none.
        mock_completion.side_effect = [
            _lm_response(
                content="Calculating.",
                tool_calls=[{"name": "calculate", "arguments": {"expression": "1 + 1"}}],
            ),
            # No tool call: this reply is the answer, not asked for again.
            _lm_response(content="Done."),
        ]

        input_messages = ChatMessages(
            messages=[ChatMessage(role="user", content="What is 1 + 1?")]
        )
        result = await agent(input_messages)
        result = await agent(result)
        self.assertEqual(mock_completion.call_count, 2)

        messages = result.get("messages", [])
        skills_count = sum(
            1
            for m in messages
            if isinstance(m.get("content"), str) and "<available_skills>" in m["content"]
        )
        self.assertEqual(skills_count, 0)
        # The step generator's template carries the block (the final-answer
        # generator keeps the default template), and it never stacks.
        per_call_counts = []
        for call in mock_completion.call_args_list:
            system = [
                m for m in call.kwargs.get("messages", []) if m.get("role") == "system"
            ]
            joined = "".join(str(m.get("content")) for m in system)
            per_call_counts.append(joined.count("<available_skills>"))
        self.assertEqual(per_call_counts[0], 1)
        self.assertLessEqual(max(per_call_counts), 1)


class FinalGeneratorAlwaysBuiltTest(testing.TestCase):
    """The final generator is built in every mode, not only when the output
    spec is derived from it: its variables must exist to save, load and train."""

    async def test_final_generator_built_in_every_mode(self):
        class Query(DataModel):
            query: str = Field(description="The user query")

        class Answer(DataModel):
            answer: str = Field(description="The answer")

        language_model = LanguageModel(model="ollama/mistral")
        for autonomous in (True, False):
            for data_model in (Answer, None):
                for return_inputs_with_trajectory in (False, True):
                    with self.subTest(
                        autonomous=autonomous,
                        schema=data_model is not None,
                        return_inputs_with_trajectory=return_inputs_with_trajectory,
                    ):
                        inputs = Input(data_model=Query if autonomous else ChatMessages)
                        agent = FunctionCallingAgent(
                            data_model=data_model,
                            language_model=language_model,
                            tools=[Tool(calculate)],
                            autonomous=autonomous,
                            return_inputs_with_trajectory=return_inputs_with_trajectory,
                        )
                        _ = await agent(inputs)
                        self.assertTrue(agent.final_generator.built)


class DefaultFinalInstructionsTest(testing.TestCase):
    def test_default_final_instructions_name_the_fields_of_the_schema(self):
        class Answer(DataModel):
            answer: str = Field(description="The answer")

        language_model = LanguageModel(model="ollama/mistral")
        tools = [Tool(calculate)]
        agent = FunctionCallingAgent(
            data_model=Answer, language_model=language_model, tools=tools
        )
        self.assertEqual(
            agent.final_instructions,
            agent.instructions
            + "\n\nYour task is to answer with a JSON containing the following keys:"
            "\n- `answer` (str): The answer",
        )
        # Saved final instructions come back as given: the fields are named once.
        reloaded = FunctionCallingAgent.from_config(agent.get_config())
        self.assertEqual(reloaded.final_instructions, agent.final_instructions)
        chat = FunctionCallingAgent(language_model=language_model, tools=tools)
        self.assertEqual(chat.final_instructions, chat.instructions)
        given = FunctionCallingAgent(
            data_model=Answer,
            language_model=language_model,
            tools=tools,
            final_instructions="Answer now.",
        )
        self.assertEqual(given.final_instructions, "Answer now.")


class SkillsToolWiringTest(testing.TestCase):
    """The built-in `read_skill` tool added when Agent Skills are configured."""

    def _make_skills_root(self):
        root = tempfile.mkdtemp()
        skill_dir = os.path.join(root, "pdf-processing")
        os.makedirs(skill_dir)
        with open(os.path.join(skill_dir, "SKILL.md"), "w") as f:
            f.write(
                "---\n"
                "name: pdf-processing\n"
                "description: Extract PDF text. Use when handling PDFs.\n"
                "---\n"
                "Use pdfplumber.\n"
            )
        return root

    async def test_skills_add_builtin_read_skill_tool(self):
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            skills=[self._make_skills_root()],
        )
        self.assertIn("read_skill", agent.tools)
        report = await agent.tools["read_skill"](name="pdf-processing")
        self.assertIn("pdfplumber", report.get_json()["content"])

    async def test_no_skills_no_read_skill_tool(self):
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
        )
        self.assertNotIn("read_skill", agent.tools)

    async def test_user_read_skill_tool_wins_over_builtin(self):
        async def read_skill(name: str):
            """Custom reader.

            Args:
                name (str): The skill name.
            """
            return {"custom": True}

        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(read_skill)],
            skills=[self._make_skills_root()],
        )
        report = await agent.tools["read_skill"](name="x")
        self.assertTrue(report.get_json()["custom"])

    async def test_skill_tool_alone_satisfies_the_tools_requirement(self):
        # With skills set, the built-in reader counts as a tool, so an agent
        # may be constructed without any user tools.
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            skills=[self._make_skills_root()],
        )
        self.assertEqual(list(agent.tools), ["read_skill"])

    async def test_skills_listing_has_no_location(self):
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            skills=[self._make_skills_root()],
        )
        with patch("litellm.acompletion", return_value=_lm_response(content="Done.")):
            await agent(ChatMessages(messages=[ChatMessage(role="user", content="Hi")]))
        skills = agent.tool_calls_generator.prompt_variables["available_skills"]
        self.assertEqual([s["name"] for s in skills], ["pdf-processing"])
        self.assertEqual(sorted(skills[0]), ["description", "name"])
        self.assertNotIn("<location>", agent.prompt_template)

    async def test_skill_tool_survives_serialization_roundtrip(self):
        root = self._make_skills_root()
        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            skills=[root],
        )
        config = agent.get_config()
        # Built-ins are not serialized with the user tools...
        self.assertEqual(config["tools"], [])
        # ...but rebuild from the `skills` config on reload.
        reloaded = FunctionCallingAgent.from_config(config)
        self.assertIn("read_skill", reloaded.tools)


class TruncatedGenerationTest(testing.TestCase):
    @patch("litellm.acompletion")
    async def test_length_cut_stops_without_burning_retries(self, mock_completion):
        language_model = LanguageModel(model="ollama/mistral", retry=3)
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=language_model,
            tools=[Tool(calculate)],
            autonomous=True,
            max_iterations=3,
        )(inputs)
        agent = Program(inputs=inputs, outputs=outputs, name="truncated_test")

        mock_completion.side_effect = [
            {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
            _lm_response(content="final"),
        ]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            await agent(ChatMessages(messages=[ChatMessage(role="user", content="hi")]))

        # One turn (not retried three times), then the final generator.
        self.assertEqual(mock_completion.call_count, 2)


class AnswerInTheLoopTest(testing.TestCase):
    """The answer comes from the step loop, as in LangChain's agents.

    A step's reply without tool calls is the answer: asking for it again
    samples anew, and a model that still wants a tool then writes the call as
    text (seen with GLM through OpenRouter). With a schema, the answer is a
    call to the `final_answer` output tool. The final generator only writes it
    when the steps give none.
    """

    @staticmethod
    async def _agent(name, **kwargs):
        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(calculate)],
            **kwargs,
        )(inputs)
        return Program(inputs=inputs, outputs=outputs, name=name)

    @staticmethod
    def _ask(text="10 + 20?"):
        return ChatMessages(messages=[ChatMessage(role="user", content=text)])

    @patch("litellm.acompletion")
    async def test_the_step_that_calls_no_tool_is_the_answer(self, mock_completion):
        agent = await self._agent("answer_in_loop", autonomous=True, max_iterations=3)
        mock_completion.side_effect = [
            _lm_response(
                tool_calls=[{"name": "calculate", "arguments": {"expression": "10 + 20"}}]
            ),
            _lm_response(content="The result is 30."),
        ]
        result = await agent(self._ask())
        self.assertEqual(result.get("messages")[-1]["content"], "The result is 30.")
        self.assertEqual(mock_completion.call_count, 2)
        for call in mock_completion.call_args_list:
            # Every step chooses freely: no call is forbidden.
            self.assertNotIn("tool_choice", call.kwargs)

    @patch("litellm.acompletion")
    async def test_interactive_step_that_calls_no_tool_is_the_answer(
        self, mock_completion
    ):
        agent = await self._agent("answer_in_loop_step", autonomous=False)
        mock_completion.side_effect = [_lm_response(content="Hello.")]
        result = await agent(self._ask("Hi"))
        self.assertEqual(result.get("messages")[-1]["content"], "Hello.")
        self.assertEqual(mock_completion.call_count, 1)

    @patch("litellm.acompletion")
    async def test_out_of_steps_the_final_generator_answers(self, mock_completion):
        # Still calling when `max_iterations` is spent: the final generator
        # writes the answer from the trajectory, no tools sent.
        agent = await self._agent(
            "answer_out_of_steps", autonomous=True, max_iterations=1
        )
        mock_completion.side_effect = [
            _lm_response(
                tool_calls=[{"name": "calculate", "arguments": {"expression": "10 + 20"}}]
            ),
            _lm_response(content="The result is 30."),
        ]
        result = await agent(self._ask())
        self.assertEqual(result.get("messages")[-1]["content"], "The result is 30.")
        final_call = mock_completion.call_args_list[-1].kwargs
        self.assertNotIn("tool_choice", final_call)
        self.assertNotIn("tools", final_call)

    @patch("litellm.acompletion")
    async def test_a_streaming_agent_streams_the_step_that_answers(self, mock_completion):
        agent = await self._agent(
            "answer_streamed", autonomous=True, max_iterations=3, streaming=True
        )
        mock_completion.side_effect = [
            _lm_response(
                tool_calls=[{"name": "calculate", "arguments": {"expression": "10 + 20"}}]
            ),
            _lm_response(content="The result is 30."),
        ]
        stream = await agent(self._ask())
        self.assertIsInstance(stream, StreamingIterator)
        self.assertEqual((await stream.aconsume()).get("content"), "The result is 30.")
        self.assertEqual(mock_completion.call_count, 2)
        # The second step saw the tool's result.
        second = mock_completion.call_args_list[1].kwargs["messages"]
        self.assertEqual(second[-1]["role"], "tool")
        self.assertIn("30", json.dumps(second[-1]["content"]))

    @patch("litellm.acompletion")
    async def test_words_then_a_call_is_a_step_not_the_answer(self, mock_completion):
        # GLM's habit: "I'll compute it." then the call, in one reply.
        agent = await self._agent(
            "answer_preamble", autonomous=True, max_iterations=3, streaming=True
        )
        mock_completion.side_effect = [
            _lm_response(
                content="I'll compute it.",
                tool_calls=[
                    {"name": "calculate", "arguments": {"expression": "10 + 20"}}
                ],
            ),
            _lm_response(content="The result is 30."),
        ]
        stream = await agent(self._ask())
        self.assertEqual((await stream.aconsume()).get("content"), "The result is 30.")
        second = mock_completion.call_args_list[1].kwargs["messages"]
        # The words before the call stay in the trajectory, with the call.
        self.assertEqual(second[-2]["content"], "I'll compute it.")
        self.assertEqual(second[-2]["tool_calls"][0]["function"]["name"], "calculate")
        self.assertEqual(second[-1]["role"], "tool")

    @patch("litellm.acompletion")
    async def test_a_structured_answer_is_a_call_to_the_output_tool(
        self, mock_completion
    ):
        class Answer(DataModel):
            answer: str = Field(description="The answer")

        agent = await self._agent(
            "answer_output_tool", data_model=Answer, autonomous=True, max_iterations=4
        )
        mock_completion.side_effect = [
            _lm_response(
                tool_calls=[{"name": "calculate", "arguments": {"expression": "10 + 20"}}]
            ),
            # Not the required structure: the model is told why.
            _lm_response(
                tool_calls=[{"name": "final_answer", "arguments": {"wrong": 1}}]
            ),
            _lm_response(
                tool_calls=[{"name": "final_answer", "arguments": {"answer": "30"}}]
            ),
        ]
        result = await agent(self._ask())
        self.assertEqual(result.get("answer"), "30")
        self.assertEqual(mock_completion.call_count, 3)
        for call in mock_completion.call_args_list:
            self.assertEqual(call.kwargs.get("tool_choice"), "required")
            names = [t["function"]["name"] for t in call.kwargs["tools"]]
            self.assertEqual(names, ["calculate", "final_answer"])
        third = mock_completion.call_args_list[2].kwargs["messages"]
        self.assertIn("does not fit the required structure", str(third[-1]["content"]))

    @patch("litellm.acompletion")
    async def test_interactive_structured_answer_is_a_call_to_the_output_tool(
        self, mock_completion
    ):
        class Answer(DataModel):
            answer: str = Field(description="The answer")

        agent = await self._agent(
            "answer_output_tool_step", data_model=Answer, autonomous=False
        )
        mock_completion.side_effect = [
            _lm_response(
                tool_calls=[{"name": "final_answer", "arguments": {"answer": "30"}}]
            )
        ]
        result = await agent(self._ask())
        self.assertEqual(result.get("answer"), "30")
        self.assertEqual(mock_completion.call_count, 1)

    def test_the_output_tool_never_shadows_a_tool(self):
        class Answer(DataModel):
            answer: str = Field(description="The answer")

        async def final_answer(text: str):
            """A tool of the caller's own, named like the output tool.

            Args:
                text (str): Some text.
            """
            return {"text": text}

        agent = FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            tools=[Tool(final_answer)],
            data_model=Answer,
        )
        self.assertEqual(agent._output_tool_name, "final_answer_")

    @patch("litellm.acompletion")
    async def test_a_structured_final_answer_sends_no_tools(self, mock_completion):
        class Answer(DataModel):
            answer: str = Field(description="The answer")

        inputs = Input(data_model=ChatMessages)
        outputs = await FunctionCallingAgent(
            language_model=LanguageModel(model="ollama/mistral"),
            data_model=Answer,
            tools=[Tool(calculate)],
            autonomous=True,
            max_iterations=2,
        )(inputs)
        agent = Program(inputs=inputs, outputs=outputs, name="final_schema_test")
        mock_completion.side_effect = [
            _lm_response(content="Done."),
            _lm_response(content=json.dumps({"answer": "30"})),
        ]
        await agent(ChatMessages(messages=[ChatMessage(role="user", content="10 + 20?")]))
        final_call = mock_completion.call_args_list[-1].kwargs
        # A schema and tools cannot share an LM call: asked without tools, as before.
        self.assertNotIn("tool_choice", final_call)
