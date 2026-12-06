import io
import unittest

import pandas as pd

from workflow import SAMPLE, normalize, prepare, suggest, train


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean, cls.counts = prepare(SAMPLE)
        cls.model, cls.results, cls.scores = train(cls.clean)

    def test_cleans_placeholders_and_duplicates(self):
        self.assertEqual(normalize("Track {{Order Number}}!"), "track")
        self.assertTrue(self.clean["text"].is_unique)
        self.assertGreater(self.counts["Repeated messages"], 0)

    def test_counts_reconcile(self):
        target = sum(n for name, n in self.counts.items() if name != "Loaded rows")
        self.assertEqual(target, self.counts["Loaded rows"])

    def test_bad_headers_and_insufficient_data(self):
        for contents in ["text,label\nhello,other", "instruction,intent\nhello,payment_issue"]:
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                prepare(io.StringIO(contents))

    def test_conflicting_and_out_of_scope_rows(self):
        df = pd.read_csv(SAMPLE)
        extra = pd.DataFrame([
            ["new invented phrase", "payment_issue"], ["New invented phrase!", "get_refund"],
            ["something different", "other"], [" ", "get_refund"],
        ], columns=["instruction", "intent"])
        _, counts = prepare(io.StringIO(pd.concat([df, extra]).to_csv(index=False)))
        self.assertEqual(counts["Conflicting label rows"], 2)
        self.assertEqual(counts["Other intents"], 1)
        self.assertEqual(counts["Empty text or intent"], 1)

    def test_evaluation_covers_each_intent(self):
        self.assertEqual(set(self.results["intent"]), set(self.clean["intent"]))
        self.assertEqual(self.scores["Train messages"] + len(self.results), len(self.clean))
        self.assertGreater(self.scores["Accuracy"], self.scores["Baseline accuracy"])

    def test_example_and_empty_input(self):
        self.assertEqual(suggest(self.model, "Where is my order?")[0], "Order tracking")
        self.assertEqual(suggest(self.model, "zqxw qvzz")[0], "Manual review")
        with self.assertRaises(ValueError):
            suggest(self.model, "  ")


if __name__ == "__main__":
    unittest.main()
