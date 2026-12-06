import unittest

from streamlit.testing.v1 import AppTest

from customer import open_request, order_number, ticket_status
from workflow import ROOT


class CustomerTests(unittest.TestCase):
    def open_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        return app

    def test_home_is_customer_facing(self):
        app = self.open_app()
        self.assertEqual([tab.label for tab in app.tabs], ["Get help", "My requests"])
        self.assertEqual(len(app.session_state.my_requests), 0)
        self.assertFalse(any(box.label == "Assign to team" for box in app.selectbox))

    def test_known_order_unknown_order_and_blank_question(self):
        app = self.open_app()
        app.button(key="ask_help").click().run()
        self.assertIn("Type a question", " ".join(x.value for x in app.info))
        app.button(key="track_SD-1042").click().run()
        text = " ".join(x.value for x in app.markdown)
        self.assertIn("On its way", text)
        self.assertIn("7 December 2026", text)
        app.text_input(key="customer_text").set_value("Where is order SD-9999?")
        app.button(key="ask_help").click().run()
        self.assertIn("couldn't find SD-9999", " ".join(x.value for x in app.markdown))
        self.assertNotIn("7 December", " ".join(x.value for x in app.markdown))

    def test_refund_number_selector_receipt_and_retry(self):
        app = self.open_app()
        app.button(key="topic_Request a refund").click().run()
        app.radio(key="order_picker").set_value("SD-1043").run()
        app.button(key="send_request").click().run()
        key = next(iter(app.session_state.my_requests))
        self.assertEqual(app.session_state.my_requests[key]["order_id"], "SD-1043")
        app.button(key="send_request").click().run()
        self.assertEqual(len(app.session_state.my_requests), 1)
        self.assertNotIn("T-101", app.session_state.my_requests)
        self.assertFalse(app.exception)

    def test_handoff_and_ticket_states(self):
        tickets, requests = {}, {}
        number = open_request("I need help with a payment", "Payment support", None, tickets, requests)
        self.assertEqual(number, open_request("I need help with a payment", "Payment support", None, tickets, requests))
        self.assertEqual(ticket_status(tickets[number], requests[number]), "Received")
        tickets[number]["assigned_team"] = "Payment support"
        self.assertEqual(ticket_status(tickets[number], requests[number]), "With support")
        requests[number]["updates"].append({"author": "Customer", "text": "It happened today."})
        self.assertEqual(ticket_status(tickets[number], requests[number]), "Awaiting reply")
        requests[number]["updates"].append({"author": "Support", "text": "We have your details."})
        self.assertEqual(ticket_status(tickets[number], requests[number]), "Reply received")
        self.assertEqual(order_number("track sd 1042 please"), "SD-1042")

    def test_payment_access_and_unclear_message(self):
        app = self.open_app()
        for label, title in [("Payment problem", "Trouble at checkout?"),
                             ("Sign-in help", "Get back into your account")]:
            app.button(key="topic_" + label).click().run()
            self.assertIn(title, [x.value for x in app.subheader])
        app.text_input(key="customer_text").set_value("My payment failed. I also forgot my password.")
        app.button(key="ask_help").click().run()
        self.assertIn("Tell us a little more", [x.value for x in app.subheader])
        self.assertFalse(app.exception)
