# Modified from: keras/src/losses/losses.py
# Original authors: François Chollet et al. (Keras Team)
# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import EmbeddingRequest
from synalinks.src.backend.common import numpy as np
from synalinks.src.modules.embedding_models import get as _get_em
from synalinks.src.rewards.reward_wrappers import RewardFunctionWrapper
from synalinks.src.saving import serialization_lib


@synalinks_export("synalinks.rewards.cosine_similarity")
async def cosine_similarity(y_true, y_pred, embedding_model=None, axis=-1):
    """Embedding similarity; use for free-form text, not exact or numeric answers.

    Formula:

    ```
    reward = (sum(l2_norm(y_true) * l2_norm(y_pred))+1) / 2
    ```

    The formula is similar to the classic cosine similarity used in deep learning,
    but scaled to [0.0, 1.0] and adjusted to have a reward that tend
    towards 1.0 if the two objects are similar (and 0.0 otherwise).

    Each top-level field of `y_true` is embedded as one text (a list or nested
    field included) and compared with the same field of `y_pred`; the reward
    is the mean over the fields.

    Args:
        y_true (JsonDataModel): The ground truth JSON data_model.
        y_pred (JsonDataModel): The predicted JSON data_model.
        embedding_model (EmbeddingModel): The embedding model to use to compute the
            cosine similarity.
        axis (int): (Optional) Defaults to `-1`. The dimension along which the cosine
            similarity is computed.

    Returns:
        (float): The reward value, which tend to 1.0 if the values are similar,
            and towards 0.0 otherwise.
    """
    reward = 0.0
    if y_pred is not None and y_true is not None:
        em = _get_em(embedding_model)
        # One text per top-level field, paired by key (a list field is one text).
        y_true_json = y_true.get_json()
        y_pred_json = y_pred.get_json()
        y_true_texts = [str(value) for value in y_true_json.values()]
        y_pred_texts = [str(y_pred_json.get(key, "")) for key in y_true_json]
        y_true_result = await em(EmbeddingRequest(texts=y_true_texts))
        y_pred_result = await em(EmbeddingRequest(texts=y_pred_texts))
        y_true = np.normalize(
            np.convert_to_tensor(y_true_result.get("embeddings")), axis=axis
        )
        y_pred = np.normalize(
            np.convert_to_tensor(y_pred_result.get("embeddings")), axis=axis
        )
        reward = float(np.mean((np.sum(y_true * y_pred, axis=axis) + 1) / 2))
    return reward


@synalinks_export(
    [
        "synalinks.CosineSimilarity",
        "synalinks.rewards.CosineSimilarity",
    ]
)
class CosineSimilarity(RewardFunctionWrapper):
    """Embedding similarity; use for free-form text, not exact or numeric answers.

    Formula:

    ```
    reward = (sum(l2_norm(y_true) * l2_norm(y_pred))+1) / 2
    ```

    The formula is similar to the classic cosine similarity used in deep learning,
    but scaled to [0.0, 1.0] and adjusted to have a reward that tend
    towards 1.0 if the two objects are similar (and 0.0 otherwise).

    Example:

    ```python
    program.compile(
        reward=synalinks.rewards.CosineSimilarity(
            embedding_model=embedding_model
        ),
        optimizer=synalinks.optimizers.RandomFewShot(),
    )
    ```

    Args:
        embedding_model (EmbeddingModel): The embedding model to use to compute the
            cosine similarity.
        axis (int): (Optional) Defaults to `-1`. The dimension along which the cosine
            similarity is computed.
        name (str): (Optional) string name of the reward instance.
        in_mask (list): (Optional) list of keys to keep to compute the reward.
        out_mask (list): (Optional) list of keys to remove to compute the reward.
        in_mask_pattern (str): Optional. Regex pattern; fields whose names match
            are kept (combined with ``in_mask`` via OR).
        out_mask_pattern (str): Optional. Regex pattern; fields whose names match
            are dropped (combined with ``out_mask`` via OR).
    """

    def __init__(
        self,
        embedding_model=None,
        axis=-1,
        name="cosine_similarity",
        description=None,
        in_mask=None,
        out_mask=None,
        in_mask_pattern=None,
        out_mask_pattern=None,
    ):
        super().__init__(
            fn=cosine_similarity,
            name=name,
            in_mask=in_mask,
            out_mask=out_mask,
            in_mask_pattern=in_mask_pattern,
            out_mask_pattern=out_mask_pattern,
            axis=axis,
            embedding_model=embedding_model,
            description=description,
        )
        self.embedding_model = embedding_model
        self.axis = axis

    def get_config(self):
        return {
            "embedding_model": serialization_lib.serialize_synalinks_object(
                self.embedding_model
            ),
            "axis": self.axis,
            "name": self.name,
            "description": self.description,
            "in_mask": self.in_mask,
            "out_mask": self.out_mask,
            "in_mask_pattern": self.in_mask_pattern,
            "out_mask_pattern": self.out_mask_pattern,
        }

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        embedding_model = serialization_lib.deserialize_synalinks_object(
            config.pop("embedding_model")
        )
        return cls(embedding_model=embedding_model, **config)
