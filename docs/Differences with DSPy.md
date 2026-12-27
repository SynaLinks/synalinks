# Differences with DSPy
## A Complete Guide

This document highlights the key differences between **DSPy** and **Synalinks**. Both frameworks build LM programs out of modules and improve them with in-context learning, but they differ in what a program *is*, what the optimizer can change, and how much of the stack ships in the box. We assume you have a basic understanding of in-context learning frameworks.

The DSPy side of this page describes **DSPy 3.5.1** (December 2026), as documented on [dspy.ai](https://dspy.ai).

---

## The Differences That Matter Most

1. **A program is a typed graph, checked before any LM call.** With the Functional API you wire modules from `Input` to outputs, and Synalinks computes the JSON schema of every edge at build time. A module that receives the wrong fields fails when you build the program, not in production. A DSPy program is Python code in `forward()`: it is only known to fit together once it runs.
2. **Every LM call uses constrained structured output.** The output is a JSON object that matches the schema, so there is nothing to parse and no parse error to recover from. DSPy formats and parses through an `Adapter` (XML markers by default), and raises `AdapterParseError` when the LM's answer does not parse.
3. **Trainable variables are JSON objects, not strings.** A variable has a schema, so the optimizer can evolve instructions and examples, but also plans, rules, code or any structured state, and constrained decoding keeps its structure valid. DSPy optimizers work on textual components (instructions) and few-shot demonstrations.
4. **Control flow is part of the graph.** `Decision` and `Branch` route, and the data model operators (`+`, `&`, `|`, `^`, `~`) merge, with the resulting schemas computed for you. Branches stay visible in `program.summary()`, serializable and trainable.
5. **The whole Keras training loop.** `compile()`, `fit()`, `evaluate()`, `predict()`, with epochs, batches, validation split, callbacks (`EarlyStopping`, `ProgramCheckpoint`, `BackupAndRestore`, `BudgetStopping`, `CSVLogger`, `Monitor`) and [KerasTuner](guides/Hyperparameter%20Search.md) for hyperparameter search. In DSPy, training is a call to `optimizer.compile(program, trainset=...)`.
6. **An embedded sandbox for agents.** [`DeepAgent` and the Recursive Language Model agent](guides/Agents.md) run code and shell commands in a confined runtime (namespaces and seccomp on Linux, a microVM on macOS) that needs no Docker and no sandbox service. It runs your real CPython with your installed packages, on a virtual filesystem, and it refuses to run code it cannot confine. DSPy's `RLM` runs code in Pyodide (Python compiled to WebAssembly) through Deno.
7. **Embedded knowledge bases.** A [`KnowledgeBase`](guides/Knowledge%20Base.md) stores your data models in an embedded SQL database (full-text, vector, regex and hybrid search) or an embedded graph database, with [constrained knowledge graph extraction](guides/Knowledge%20Graph%20Extraction.md), [GraphRAG](guides/GraphRAG.md), and ready-made [SQL](guides/SQL%20Agent.md), [Cypher](guides/Cypher%20Agent.md) and [vector RAG](guides/Vector%20RAG%20Agent.md) agents. No server to run. DSPy has no built-in module for knowledge graph extraction, graph storage, GraphRAG or graph-based memory: the search tools it provides (`dspy.retrievers.Embeddings`, `dspy.ColBERTv2`, and the Databricks and Weaviate retrievers) all find text passages by similarity.
8. **Decision models are first-class.** A [`DecisionModel`](guides/Decision%20Models.md) answers typed questions with calibrated probabilities, always picks one of your options, and is much faster and cheaper than an LM. `Generator`, `Decision`, `Branch`, `MultiDecision`, `SelfCritique` and `RubricsAsJudge` all take one. Its confidence thresholds (`min_confidence`, `threshold`) are hyperparameters: KerasTuner finds the best value for you, and because a decision call is cheap, trying many costs little. In DSPy, decision types live under `dspy.experimental`.
9. **Programs are saved as JSON, whole.** `program.save()` writes the architecture, the variables, the training configuration and the optimizer state to one JSON file you can diff and version with git. There is no pickle format. DSPy saves the state of a program as JSON, and saves a whole program with `cloudpickle`.
10. **Async only, parallel by default.** Every `call()` is async, independent branches run concurrently, and `FunctionCallingAgent` executes the tool calls of a turn in parallel. In DSPy the synchronous call is the default path and async is opt-in (`acall()`, `aforward()`).

---

## Key Concept Mapping

| **DSPy Concept** | **Synalinks Equivalent** | **Key Difference** |
|---|---|---|
| `Signature` | `DataModel` | A Pydantic model with a JSON schema, used for inputs, outputs and variables alike |
| `Module` with `forward()` | `Module` with async `call()` and `compute_output_spec()` | The output schema is known before the module runs |
| A program written in `forward()` | `Program` (Functional, Sequential or Subclassing API) | A graph of modules with schemas checked at build time |
| `Adapter` (`XMLAdapter`, `ChatAdapter`, `JSONAdapter`) | None | Constrained structured output on every call: nothing to parse |
| `Predict` | `Generator` | Can also be driven by a `DecisionModel` |
| `ChainOfThought` | `ChainOfThought` | Same idea; the `thinking` field is part of the output schema |
| `ReAct` | `FunctionCallingAgent` | Runs the tool calls of a turn in parallel |
| `RLM` with `PythonInterpreter` (Deno and Pyodide) | `RLM`, `DeepAgent` with `MirageSandbox` | Confined native CPython, shell and virtual filesystem, no Docker |
| `Refine`, `BestOfN` | `SelfCritique`, [input](guides/Input%20Guard.md) and [output](guides/Output%20Guard.md) guards | Guards are built from the same operators as the rest of the graph |
| Custom Python `if`/`else` in `forward()` | `Decision`, `Branch`, operators `+ & \| ^ ~` | Branching and merging stay in the graph, with schemas computed for you |
| Instructions and demos (strings) | Trainable variables (JSON objects) | The optimizer can evolve any structured state |
| `GEPA` | `OMEGA` | Keeps candidates with Dominated Novelty Search (quality-diversity) rather than a Pareto frontier |
| `LabeledFewShot`, `BootstrapFewShot` | `RandomFewShot` | Examples are selected from the predictions of the training run |
| `optimizer.compile(program, trainset=...)` | `program.compile(...)` then `await program.fit(...)` | Epochs, batches, validation, callbacks, history |
| `dspy.Evaluate` | `await program.evaluate(...)` | Same reward and metrics as training |
| Metric function | `Reward` and `Metric` objects | Built-in `ExactMatch`, `CosineSimilarity`, `LMAsJudge`, `RubricsAsJudge`, agents as judges, composable rewards |
| `dspy.retrievers.Embeddings`, `dspy.ColBERTv2`, Databricks and Weaviate retrievers | `KnowledgeBase` and retriever modules | Embedded SQL and graph databases, hybrid search, knowledge graph extraction |
| No built-in equivalent | Graph knowledge base, graph retrievers, [GraphRAG](guides/GraphRAG.md) | Graph RAG and graph-based agent memory without a graph server |
| `dspy.experimental` decision types | `DecisionModel` | Accepted by every module that decides; thresholds found with KerasTuner |
| `save()` to JSON, `save(save_program=True)` with `cloudpickle` | `program.save()`, `program.save_variables()` | JSON only, including the architecture and the optimizer state |
| `__call__()` sync, `acall()` async | `await program(...)` | Async only |
| MCP tools as a client | MCP tools as a client, and programs served as [MCP servers](guides/FastMCP%20Deployment.md) | Deployment guides for FastAPI and FastMCP |

---

## Also in the Box

- **Agents that follow your project's conventions**: all agents support [Agent Skills](https://agentskills.io/home), `AGENTS.md` and sub-agents.
- **Budget control**: the `BudgetStopping` callback stops a `fit()`, `evaluate()` or `predict()` run once it has spent a set amount of dollars or tokens.
- **[Multi-objective LM selection](guides/Multi-Objective%20LM%20Selection.md)**: pick the model on the Pareto frontier of reward, cost and latency.
- **Rewards on the internals**: agents can return their full trajectory, so a reward can score how the answer was reached, not only the answer.
- **[Observability](guides/Observability.md)**: hooks (`Logger`, `Recorder`, `Monitor`) trace every module call, with MLflow tracing and model logging.
- **Plots**: `plot_program()`, `plot_history()` and `plot_metrics()` document a program and its training.
- **Project scaffolding**: `uvx synalinks init` creates a project from a template, and the [Synalinks skills](https://github.com/SynaLinks/synalinks-skills) teach your coding agent the framework.

---

## Use Synalinks When

- You want format errors to be impossible rather than rare.
- You want a program whose structure is checked, plotted, saved and versioned as data.
- Your optimizer has to learn more than a prompt: plans, rules, code, structured memory.
- Your agents must run code safely without operating Docker or a sandbox service.
- You need RAG, GraphRAG or agentic memory without running a database server.
- Many steps of your pipeline only decide (routing, classification, guards, grading) and should not cost an LM call.
- Your team already knows Keras or JAX: the API is similar to the one they use every day.

---

## Summary

DSPy introduced programming, rather than prompting, language models. **Synalinks** takes the idea to the place Keras took deep learning: a declarative graph of strictly typed modules, a complete training loop, and the runtime a production system needs (sandbox, knowledge bases, decision models, deployment) in one pure-Python package. Structured JSON everywhere is what makes it hold together: inputs, outputs, variables and saved programs all share one representation that can be validated, constrained, versioned and learned.
