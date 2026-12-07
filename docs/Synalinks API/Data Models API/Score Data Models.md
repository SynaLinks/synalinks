# Score Data Models

A score type is a discretized scale the language model picks a value from. It is
both an `Enum` and a number (`float` or `int`): the JSON schema constrains the
model to the listed values only, while Python code can use the picked value in
arithmetic directly. Use one as the type of a `DataModel` field, or pass it as the
`score_type` of `SelfCritique` and the `*AsJudge` rewards, which always normalize
the picked value to a reward between 0.0 and 1.0.

| Score type  | Kind    | Levels | Values                  | Reach for it when                                                         |
| ----------- | ------- | ------ | ----------------------- | ------------------------------------------------------------------------- |
| `Score`     | `float` | 11     | 0.0, 0.1, ..., 1.0      | You want a normalized confidence with coarse, easy-to-pick levels.        |
| `FineScore` | `float` | 21     | 0.0, 0.05, ..., 1.0     | The 11 levels of `Score` are too coarse (default of `SelfCritique` and `LMAsJudge`). |
| `Rating`    | `int`   | 5      | 1, 2, 3, 4, 5           | You want the familiar "rate it from 1 to 5" framing (stars, Likert, rubric grades). |
| `Rating10`  | `int`   | 10     | 1, 2, ..., 10           | 5 levels are too coarse but you keep the "out of 10" framing.             |
| `Rating20`  | `int`   | 20     | 1, 2, ..., 20           | You need fine integer resolution, e.g. to rank candidates that would tie (default of the agent, RLM and rubric judges). |

Each level has a name: `Score` and `FineScore` use quality labels (`VERY_BAD`,
`MEDIUM`, `GOOD`, `VERY_GOOD`, ...), the ratings use spelled-out numbers (`ONE`
to `TWENTY`). The full tables are in the reference below.

## Passing a score type

`score_type` takes the class itself or its name as a string. The name ignores case
and underscores, so these are all the same scale:

```python
import synalinks

synalinks.LMAsJudge(language_model=lm, score_type=synalinks.Rating10)
synalinks.LMAsJudge(language_model=lm, score_type="Rating10")
synalinks.LMAsJudge(language_model=lm, score_type="rating10")
synalinks.LMAsJudge(language_model=lm, score_type="rating_10")
```

Likewise `"FineScore"`, `"finescore"` and `"fine_score"` all resolve to
`FineScore`. An unknown name raises a `ValueError`.

## Custom score types

Any `Enum` whose members are `int` or `float` is a valid score type. Register it
with `synalinks.saving.register_synalinks_serializable()` to pass it by its
registered name too; unregistered scales are saved with their members and
rebuilt on load.

```python
import enum

import synalinks

class Stars(int, enum.Enum):
    ZERO = 0
    ONE = 1
    TWO = 2
    THREE = 3

synalinks.LMAsJudge(language_model=lm, score_type=Stars)
```

## Reference

::: synalinks.src.backend.pydantic.metrics
