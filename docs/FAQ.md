# FAQ

## General questions

- [What makes Synalinks different from DSPy?](#what-makes-synalinks-different-from-dspy)
- [Do I need Docker to let agents run code?](#do-i-need-docker-to-let-agents-run-code)
- [Do I need a vector or graph database server?](#do-i-need-a-vector-or-graph-database-server)
- [When should I use a decision model instead of a language model?](#when-should-i-use-a-decision-model-instead-of-a-language-model)
- [Can the optimizer train something other than prompts?](#can-the-optimizer-train-something-other-than-prompts)
- [How do I keep the cost of a training run under control?](#how-do-i-keep-the-cost-of-a-training-run-under-control)
- [Can my coding agent write Synalinks code?](#can-my-coding-agent-write-synalinks-code)
- [Why do you focus on in-context techniques?](#why-do-you-focus-on-in-context-techniques)
- [I already use structured output, why would I use Synalinks?](#i-already-use-structured-output-why-would-i-use-synalinks)
- [Can Synalinks be used for non-LMs applications](#can-synalinks-be-used-for-non-lms-applications)
- [What are my options for saving programs?](#what-are-my-options-for-saving-programs)
- [How to do hyperparameter tuning with Synalinks?](#how-to-do-hyperparameter-tuning-with-synalinks)
- [How to pick the right LM when accuracy, cost, and latency all matter?](#how-to-pick-the-right-lm-when-accuracy-cost-and-latency-all-matter)
- [Where is the Synalinks configuration file stored?](#where-is-the-synalinks-configuration-file-stored)
- [How should I cite Synalinks?](#how-should-i-cite-synalinks)
- [Do you provide help or support?](#do-you-provide-help-or-support)

## Training related questions

- [What do "sample", "batch", and "epoch" mean?](#what-do-sample-batch-and-epoch-mean)
- [What's the difference between the `training` argument in `call()` and the `trainable` attribute?](#whats-the-difference-between-the-training-argument-in-call-and-the-trainable-attribute)
- [In `fit()`, how is the validation split computed?](#in-fit-how-is-the-validation-split-computed)
- [In `fit()`, is the data shuffled during training?](#in-fit-is-the-data-shuffled-during-training)
- [What's the difference between Program methods `predict()` and `__call__()`?](#whats-the-difference-between-program-methods-predict-and-__call__)

---

### What makes Synalinks different from DSPy?

Synalinks is to LM programs what Keras is to deep learning. The differences that matter most:

- **Typed graphs**: a program is a graph of modules whose JSON schemas are checked when you build it, before any LM call.
- **No parsing**: every LM call uses constrained structured output, so the answer always matches the schema.
- **JSON variables**: the optimizer trains structured variables (instructions, examples, plans, rules, code), not only strings.
- **The Keras training loop**: `compile()`, `fit()`, `evaluate()`, `predict()`, callbacks and KerasTuner.
- **GraphRAG and graph-based memory**: constrained knowledge graph extraction, an embedded graph database, graph retrievers and GraphRAG are built in. DSPy has no built-in module for any of them: the search tools it provides (`dspy.retrievers.Embeddings`, `dspy.ColBERTv2`, and the Databricks and Weaviate retrievers) all find text passages by similarity.
- **Batteries included**: an embedded sandbox for agents, an embedded SQL knowledge base, decision models, FastAPI and MCP deployment.
- **JSON saving**: the whole program (architecture, variables, optimizer state) is one JSON file. No pickle.
- **Async only**: branches and tool calls run in parallel by default.

See [Differences with DSPy](Differences%20with%20DSPy.md) for the full comparison and the concept mapping.

---

### Do I need Docker to let agents run code?

No. `DeepAgent` and the `RecursiveLanguageModelAgent` run code and shell commands in an embedded sandbox: no Docker, no container runtime, no external sandbox service. The code runs with your real Python and your installed packages, on a virtual filesystem, with the host filesystem hidden and the network cut by default.

The sandbox always uses the strongest isolation your machine supports and refuses to run code it cannot confine. It only needs one system dependency (`fuse3` on Linux, `libkrun` on macOS, WSL2 on Windows). See the [Agents](guides/Agents.md) and [Deep Agent](guides/Deep%20Agent.md) guides.

---

### Do I need a vector or graph database server?

No. A `KnowledgeBase` runs inside your Python process and stores everything in a local file:

- **SQL knowledge base**: one table per `DataModel`, with full-text (BM25), vector, regex and hybrid search.
- **Graph knowledge base**: entities and relations, with constrained knowledge graph extraction and semantic deduplication. This is what GraphRAG and graph-based agent memories are built on.

On top of them you get ready-made [SQL](guides/SQL%20Agent.md), [Cypher](guides/Cypher%20Agent.md) and [vector RAG](guides/Vector%20RAG%20Agent.md) agents and [GraphRAG](guides/GraphRAG.md). See the [Knowledge Base](guides/Knowledge%20Base.md) guide.

---

### When should I use a decision model instead of a language model?

Whenever a step only *decides*: routing, classification, guards, grading. A decision model answers typed questions (yes/no, one option out of a list, a score) with calibrated probabilities. Its answer is always one of your options, and it is much faster and cheaper than a language model.

Pass it through the `decision_model` argument of `Generator`, `Decision`, `Branch`, `MultiDecision`, `SelfCritique` or `RubricsAsJudge`, and keep the language model for the steps that have to write.

A decision model also knows how sure it is: set `min_confidence` (or `threshold` with a `MultiDecision`) and a decision is skipped rather than guessed. These thresholds are hyperparameters, so you do not have to pick them by hand: search for them with the [KerasTuner tuners](guides/Hyperparameter%20Search.md), like any other hyperparameter. See the [Decision Models](guides/Decision%20Models.md) guide.

---

### Can the optimizer train something other than prompts?

Yes. A trainable variable is a JSON object with a schema, not a string. Instructions and few-shot examples are the built-in ones, but a custom module can declare any structured state as trainable (a plan, a set of rules, a piece of code), and the optimizer keeps its structure valid with constrained structured output. See the [Trainable Variables](guides/Trainable%20Variables.md) guide.

---

### How do I keep the cost of a training run under control?

Add the `BudgetStopping` callback to `fit()`, `evaluate()` or `predict()`: it tracks what the run has spent, in dollars and/or tokens (inference, rewards and optimizer calls included), and stops as soon as the budget is reached. `EarlyStopping` stops when the reward no longer improves, and `BackupAndRestore` lets you resume an interrupted run. See the [Callbacks](guides/Callbacks.md) guide.

---

### Can my coding agent write Synalinks code?

Yes. Install the [Synalinks skills](https://github.com/SynaLinks/synalinks-skills) in Claude Code, Codex, OpenCode, Cursor, Copilot or any other agent: they teach it the framework conventions so it writes idiomatic Synalinks code instead of mixing Keras, LangChain and DSPy syntax. `uvx synalinks init` scaffolds a project to start from.

---

### Why do you focus on in-context techniques?

In the real-world, most problems that companies face, are not labelled in public datasets for ML engineers to train their networks against. Meaning that their is a big discrepency between the results annonced on public benchmarks and real-world problems. Making adoption difficult when companies face the reality and complexity of real-world.

Training a whole Language Model (LM) from scratch is out of the reach of most companies, so adapting them to real-world tasks is essential.

LMs have the capability to leverage their prompt to mimick the examples given, but it means that one have to update the examples/prompts each time you change the pipelines as you experiment. Making it cumberstone, but even with that, their is no guaranty that the examples/prompts you gave yield to the best results.

To select the best examples and instructions to give to the LMs, it needs a complex system like Synalinks that automate the generation and selection.

---

### I already use structured output, why would I use Synalinks?

While structured output ensure a correct format, ready to parse, it doesn't guaranty the content of the LMs answers. Synalinks use *constrained structured output in conjunction with in-context techniques* to ensure **both** format and content correctness.

---

### Can Synalinks be used for non-LMs applications?

While Synalinks provide everything to work with LMs, we emphasize that you can create modules (or entire pipelines) that don't use them. In fact, many neuro-symbolic systems use a conjunction of LMs modules with non-LMs modules. Synalinks backend can suit any algorithm that works with any kind of data-structure as long as they are formalized in JSON.

---

### What are my options for saving programs?

**1. Whole-program saving (configuration + variables)**

Whole program saving means creating a file that will contain:

- The architecture of the program, allowing you to re-create the program.
- The variables of the program
- The training configuration (reward, optimizer, metrics)
- The state of the optimizer, allowing you to resume the training exactly where you left off.

The default and recommended way to save the whole program is to do:

`program.save("my_program.json")`

After saving a program you can re-instanciate it via:

`program = synalinks.Program.load("my_program.json")`

**2. Variables-only saving**

If you need to save the variables of a program, you can it using:

`program.save_variables("my_program.variables.json")`

You can then load the variables into a program *with the same architecture*:

`program.load_variables("my_program.variables.json")`

**Note:** All programs and/or variables are saved in JSON format, we removed the pickle format for obvious security concerns.

---

### How to do hyperparameter tuning with Synalinks?

Synalinks is compatible with [KerasTuner](https://keras.io/keras_tuner/) which allows you to find hyperparameters: the temperature or reasoning effort of a language model, the architecture of a program, or the confidence thresholds of a [decision model](guides/Decision%20Models.md). See the [Hyperparameter Search](guides/Hyperparameter%20Search.md) guide for a step-by-step walkthrough.

---

### How to pick the right LM when accuracy, cost, and latency all matter?

Synalinks lets you score candidate language models against multiple objectives at once (reward, dollars per call, response time, etc.) and pick the LM that sits on the Pareto frontier of those trade-offs. See the [Multi-Objective LM Selection](guides/Multi-Objective%20LM%20Selection.md) guide for the full workflow.

---

### Where is the Synalinks configuration file stored?

The default directory where all Synalinks data is stored is:

```bash
$HOME/.synalinks/
```

Note that Windows users should replace `$HOME` with `%USERPROFILE%`.

Set the `SYNALINKS_HOME` environment variable to use another directory. If your home directory is not writable, `.synalinks/` is created in the system temp directory (`tempfile.gettempdir()`) instead.

The Synalinks configuration file is a JSON file stored at $HOME/.synalinks/synalinks.json. The default configuration file looks like this:

```json
{
    "backend": "pydantic",
    "floatx": "float32",
    "epsilon": 1e-07,
    "seed": 123,
    "api_base": "http://localhost:8000/api"
}
```

Likewise, cached dataset files, such as those downloaded with `get_file()`, are stored by default in `$HOME/.synalinks/datasets/`.

---

### How should I cite Synalinks?

Please cite Synalinks if it is useful in your research. Here is the bibtex entry to use:

```bibtex
@misc{sallami2025synalinks,
  title={Synalinks},
  author={Sallami, Yoan and Chollet, Fran\c{c}ois},
  year={2025},
  howpublished={\url{https://github.com/SynaLinks/Synalinks}},
}
```

---

### Do you provide help or support?

We provide consulting, development and technical support for companies that want to implement any neuro-symbolic systems. Using a framework is one thing, having a complete view of possible neuro-symbolic applications and the knowledge to create such complex systems is another. If you can't afford our services, you can find help in our public [Discord channel](https://discord.gg/82nt97uXcM).

---

### What do "sample", "batch", and "epoch" mean?

- **Sample**: A sample is one element of a dataset. For example, one DataModel is one sample.
- **Batch**: A batch is a set of N samples. The samples in a batch are processed independently, in parallel. During training, a batch result in only one program update. A batch approximates the input distribution better than a single input. The larger the batch, the better the approximation; however a larger batch will take longer to process and still result in only one update.
- **Epochs**: A epochs is an arbitrarly cutoff, generally defined as "one pass over the entire dataset", used to separate training into distinct phases, which is useful for logging and periodic evaluation. When using `validation_split` or `validation_data` with the `fit` method of Synalinks programs, evaluation will be run at the end of every epoch.

---

### What's the difference between the `training` argument in `call()` and the `trainable` attribute?

`training` is a boolean argument in `call` that determines whether the call should be run in inference mode or training mode. For example, in training mode, a `Generator` module save each LM prediction for later backpropagation. In inference mode, the `Generator` doesn't save the predictions.

`trainable` is a boolean module attribute that determines the trainable variables of the module should be updated to maximize the reward during training. If `module.trainable` is set to False, then `module.trainable_variables` will always be an empty list. 

Example:

```python
import synalinks
import asyncio


async def main():
    class ThinkingWithAnswer(synalinks.DataModel):
        thinking: str
        answer: str

    language_model = synalinks.LanguageModel(
        "ollama_chat/deepseek-r1",
    )

    program = synalinks.Sequential(
        [
            synalinks.Generator(
                data_model=ThinkingWithAnswer,
                language_model=language_model,
            ),
            synalinks.Generator(
                data_model=ThinkingWithAnswer,
                language_model=language_model,
            ),
        ],
        description="Two-stage answer",
    )

    program.modules[0].trainable = False  # Freeze the first generator

    assert program.modules[0].trainable_variables == []

    program.compile(...)
    history = await program.fit(...)  # Train only the second generator


if __name__ == "__main__":
    asyncio.run(main())
```

In essence, "inference mode vs training mode" and "module variable trainability" are two very different concepts.

---

### In `fit()`, how is the validation split computed?

If you set the `validation_split` argument in `program.fit` to e.g. 0.1, then the validation data used will be the *last 10%* of the data. If you set it to 0.25, it will be the *last 25%* of the data, etc. Note that the data isn't shuffled before extracting the validation split, so the validation is literally just the *last x%* of samples in the input you passed.

The same validation set is used for all epochs (within the same call to fit).

Note that the validation_split option is only available if your data is passed as Numpy arrays.

---

### In `fit()`, is the data shuffled during training?

If you pass your data as NumPy arrays and if the `shuffle` argument in `program.fit()` is set to True (which is the default), the training data will be globally randomly shuffled at each epoch.

Validation data is never shuffled.

---

### What's the difference between `Program` methods `predict()` and `__call__()`?

`predict()` loops over the data in batches (you can specify the batch size via `predict(x, batch_size=64)`) and returns a Numpy array of predictions.

While `program(x)` perform a single prediction, and is used to create APIs that process a single user request at a time.

This means that `predict()` calls can perform prediction on a dataset. While `program(x)` perform a single prediction.

---