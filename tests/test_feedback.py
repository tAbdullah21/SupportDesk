import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from customer import open_request
from feedback import rating_summary
from workflow import ROOT


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch("feedback.DATABASE", Path(folder.name) / "feedback.sqlite3")
        patcher.start()
        self.addCleanup(patcher.stop)

    def app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def vote(self, app, tab_index, choice):
        next(b for b in app.tabs[tab_index].button if b.label == choice).click().run()
        self.assertFalse(app.exception)

    def test_changes_update_the_same_vote_and_sessions_add_up(self):
        app = self.app()
        self.assertFalse(any(b.label == "Yes" for b in app.button))
        app.button(key="track_SD-1042").click().run()
        self.assertTrue(rating_summary().empty)
        self.vote(app, 0, "No")
        self.assertEqual(rating_summary()[["Yes", "No"]].values.tolist(), [[0, 1]])
        self.vote(app, 0, "Yes")
        app.button(key="track_SD-1042").click().run()
        self.assertTrue(next(b for b in app.tabs[0].button if b.label == "Yes").disabled)
        second = self.app()
        second.button(key="track_SD-1042").click().run()
        self.vote(second, 0, "No")
        next(b for b in second.button if b.label == "Project tools").click().run()
        self.assertFalse(second.exception)
        self.assertTrue(any("50%" in item.value and "2 rated replies" in item.value
                            for item in second.tabs[1].markdown))
        self.assertEqual(rating_summary()[["Yes", "No"]].values.tolist(), [[1, 1]])

    def test_support_reply_in_two_views_counts_once(self):
        app = self.app()
        key = open_request("Please refund my order", "Refund requests", "SD-1043",
                           app.session_state.tickets, app.session_state.my_requests)
        updates = app.session_state.my_requests[key]["updates"]
        updates.append({"author": "Support", "text": "We received the return."})
        app.text_input(key="customer_text").set_value("What happened to my refund?")
        app.button(key="ask_help").click().run()
        self.vote(app, 1, "No")
        self.assertTrue(next(b for b in app.tabs[0].button if b.label == "No").disabled)
        self.vote(app, 0, "Yes")
        updates.append({"author": "Support", "text": "We finished reviewing the return."})
        app.run()
        self.vote(app, 0, "No")
        self.assertEqual(rating_summary().values.tolist(), [["Support reply", "Refund requests", 1, 1]])
