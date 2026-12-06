import unittest

from streamlit.testing.v1 import AppTest
from workflow import ROOT


class AppTests(unittest.TestCase):
    def open_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        next(b for b in app.button if b.label == "Project tools").click().run()
        self.assertFalse(app.exception)
        return app

    def test_mixed_ticket_and_human_decision(self):
        app = self.open_app()
        self.assertIn("Payment support and Account access", " ".join(x.value for x in app.markdown))
        team = next(x for x in app.selectbox if x.label == "Assign to team")
        team.set_value("Payment support")
        next(b for b in app.button if b.label == "Save assignment").click().run()
        self.assertEqual(app.session_state.tickets["T-101"]["assigned_team"], "Payment support")
        app.selectbox(key="inbox_filter").set_value("Assigned").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="pick").value, "T-101")

    def test_add_ticket_and_blank(self):
        app = self.open_app()
        next(b for b in app.button if b.label == "Add to inbox").click().run()
        self.assertTrue(app.warning)
        app.text_area[0].set_value("My payment failed at checkout.")
        next(b for b in app.button if b.label == "Add to inbox").click().run()
        self.assertEqual(app.radio(key="pick").value, "T-107")
        self.assertEqual(len(app.session_state.tickets), 7)
        self.assertFalse(app.exception)

    def test_evaluation_chart_and_errors(self):
        app = self.open_app()
        self.assertTrue(app.get("image"))
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        examples = app.dataframe[0].value
        self.assertGreater(len(examples), 0)
        self.assertTrue((examples["expected_team"] != examples["predicted_team"]).all())
