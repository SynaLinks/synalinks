# License Apache 2.0

from synalinks.src import metrics
from synalinks.src import testing
from synalinks.src.backend import DataModel


class Answer(DataModel):
    answer: str


class Labels(DataModel):
    labels: list[str]


class SampleAverageTest(testing.TestCase):
    async def test_short_and_long_answers_have_equal_weight(self):
        short = Answer(answer="paris")
        gold = Answer(answer=" ".join(f"red{i}" for i in range(20)))
        pred = Answer(answer=" ".join(f"blue{i}" for i in range(20)))
        for cls in (
            metrics.Accuracy,
            metrics.Precision,
            metrics.Recall,
            metrics.F1Score,
            metrics.FBetaScore,
        ):
            for average in (None, "micro", "macro", "weighted"):
                metric = cls(average=average)
                await metric(short, short)
                await metric(gold, pred)
                self.assertEqual(metric.result(), 0.5, (cls, average))
                metric.reset_state()
                self.assertEqual(metric.result(), 0.0)
                self.assertEqual(await metric(short, short), 1.0)

            pooled = cls.from_config(cls(sample_average=False).get_config())
            await pooled(short, short)
            await pooled(gold, pred)
            expected = 1 / 41 if cls is metrics.Accuracy else 1 / 21
            self.assertAlmostEqual(pooled.result(), expected)

    async def test_empty_label_sets(self):
        for cls in (
            metrics.CategoricalAccuracy,
            metrics.CategoricalF1Score,
            metrics.CategoricalFBetaScore,
            metrics.CategoricalPrecision,
            metrics.CategoricalRecall,
        ):
            for average in (None, "micro", "macro", "weighted"):
                metric = cls(average=average)
                await metric(Labels(labels=["x"]), Labels(labels=["y"]))
                await metric(Labels(labels=[]), Labels(labels=[]))
                self.assertEqual(metric.result(), 0.5, (cls, average))
                metric.reset_state()
                self.assertEqual(await metric(Labels(labels=[]), None), 0.0)

            pooled = cls.from_config(cls(sample_average=False).get_config())
            await pooled(Labels(labels=["x"]), Labels(labels=["y"]))
            await pooled(Labels(labels=[]), Labels(labels=[]))
            self.assertEqual(pooled.result(), 0.0)

    async def test_reduce_fields_before_averaging_samples(self):
        metric = metrics.F1Score(average="micro")
        first = Labels(labels=["paris", "red green blue"])
        await metric(first, Labels(labels=["paris", "one two three"]))
        second = Labels(labels=["paris"])
        await metric(second, second)
        self.assertAlmostEqual(metric.result(), (0.25 + 1) / 2)

    async def test_missing_fields_do_not_count_as_updates(self):
        metric = metrics.F1Score()
        await metric(Labels(labels=["red", "green"]), Labels(labels=["blue", "green"]))
        await metric(Labels(labels=["red"]), Labels(labels=["red"]))
        self.assertEqual(metric.result(), [0.5, 1.0])

    def test_sample_average_requires_a_boolean(self):
        for cls in (metrics.Accuracy, metrics.F1Score):
            with self.assertRaisesRegex(ValueError, "sample_average"):
                cls(sample_average="False")
