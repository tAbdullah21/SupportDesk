import io
import unittest

from ticket_inbox import READY, REVIEW, ASSIGNED, decisions_table, import_tickets, similar_example
from workflow import ROOT, SAMPLE, prepare, train


class InboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clean, _ = prepare(SAMPLE)
        cls.model, held_out, _ = train(clean)
        cls.reference = clean.drop(index=held_out.index)
        cls.demo = import_tickets(ROOT / "data" / "demo_inbox.csv", {})

    def test_clear_mixed_and_unfamiliar(self):
        results = decisions_table(self.model, self.demo).set_index("ticket_id")
        self.assertEqual(results.at["T-101", "status"], REVIEW)
        self.assertIn("Payment support and Account access", results.at["T-101", "reason"])
        self.assertEqual(results.at["T-102", "suggested_team"], "Order tracking")
        self.assertEqual(results.at["T-102", "status"], READY)
        self.assertEqual(results.at["T-105", "status"], REVIEW)

    def test_example_is_from_the_training_split(self):
        text, team = similar_example(self.model, self.reference, "Can I reset my password?", "Account access")
        self.assertIn(text, self.reference["instruction"].values)
        self.assertEqual(team, "Account access")
        self.assertIsNone(similar_example(self.model, self.reference, "qzxq", ""))

    def test_assignments_survive_export_and_reimport(self):
        incoming = {key: dict(row) for key, row in self.demo.items()}
        incoming["T-101"]["assigned_team"] = "Payment support"
        exported = decisions_table(self.model, incoming)
        self.assertEqual(exported.iloc[0]["status"], ASSIGNED)
        restored = import_tickets(io.StringIO(exported.to_csv(index=False)), self.demo)
        self.assertEqual(incoming, restored)
        self.assertEqual(self.demo["T-101"]["assigned_team"], "")

    def test_conflicting_upload_is_atomic(self):
        csv = "ticket_id,message\nT-107,New refund ticket\nT-101,Conflicting new text"
        with self.assertRaises(ValueError):
            import_tickets(io.StringIO(csv), self.demo)
        self.assertNotIn("T-107", self.demo)
        with self.assertRaises(ValueError):
            import_tickets(io.StringIO("message\n!!!"), self.demo)

    def test_simple_upload_and_repeat_id(self):
        added = import_tickets(io.StringIO("message\nWhere is my order?"), self.demo)
        self.assertEqual(added["T-107"]["message"], "Where is my order?")
        self.assertEqual(import_tickets(ROOT / "data" / "demo_inbox.csv", added), added)
