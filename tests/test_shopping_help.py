import csv
import unittest

from streamlit.testing.v1 import AppTest

from customer import ORDERS, open_request
from shopping_help import matching_orders, refund_matches
from workflow import ROOT


def ask(app, question):
    app.text_input(key="customer_text").set_value(question)
    app.button(key="ask_help").click().run()
    return app.tabs[0]


class ShoppingHelpTests(unittest.TestCase):
    def open_app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()

    def test_20_shopper_questions(self):
        app = self.open_app()
        app.button(key="topic_Request a refund").click().run()
        app.radio(key="order_picker").set_value("SD-1043").run()
        app.button(key="send_request").click().run()
        reply = "Your return is under review."
        app.session_state.my_requests["T-107"]["updates"].append({"author": "Support", "text": reply})
        checks = {
            "track_item": "Track your order", "return_item": "Start a refund request",
            "report_duplicate": "Charged twice?", "refund_status": "Your refund request",
            "no_matching_refund": "Your refund request", "payment_help": "Trouble at checkout?",
            "sign_in": "Get back into your account", "ask_for_detail": "Tell us a little more",
            "unknown_order": "Track your order",
        }
        with (ROOT / "tests" / "customer_questions.csv").open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                step, reference = row["expected_step"], row["reference"]
                with self.subTest(question=row["question"]):
                    tab = ask(app, row["question"])
                    self.assertFalse(app.exception)
                    self.assertIn(checks[step], [heading.value for heading in tab.subheader])
                    answer = " ".join(line.value for line in tab.markdown)
                    self.assertIn(reference, answer)
                    if step == "refund_status":
                        self.assertIn(reply, [entry.value for entry in tab.text])
                        self.assertNotIn("Send refund request", [button.label for button in tab.button])
                    elif step == "no_matching_refund":
                        self.assertIn("couldn’t find a refund request", answer)
                    elif step == "report_duplicate":
                        self.assertIn("Report a duplicate charge", [button.label for button in tab.button])
                    elif step == "unknown_order":
                        self.assertIn("couldn't find " + reference, answer)
        self.assertEqual(len(app.session_state.my_requests), 1)

    def test_ambiguous_order_and_duplicate_charge_report(self):
        app = self.open_app()
        ask(app, "Where are my headphones and my charger?")
        self.assertEqual(app.radio(key="order_picker").options,
                         ["Wireless headphones (SD-1042)", "USB-C charger (SD-1044)"])
        app.radio(key="order_picker").set_value("SD-1044").run()
        self.assertIn("**Preparing**", [entry.value for entry in app.tabs[0].markdown])
        message = "I was charged twice for my headphones"
        ask(app, message)
        app.button(key="send_request").click().run()
        app.button(key="send_request").click().run()
        self.assertEqual(list(app.session_state.my_requests), ["T-107"])
        request = app.session_state.my_requests["T-107"]
        self.assertEqual((request["question"], request["order_id"], request["team"]),
                         (message, "SD-1042", "Payment support"))
        self.assertEqual(app.session_state.tickets["T-107"]["message"], message)
        self.assertIn("Duplicate charge", app.session_state.tickets["T-107"]["subject"])

    def test_distinct_refunds_and_latest_staff_reply(self):
        app = self.open_app()
        tickets, requests = app.session_state.tickets, app.session_state.my_requests
        for order in ["SD-1043", "SD-1044"]:
            open_request("Please refund " + order, "Refund requests", order, tickets, requests)
        requests["T-107"]["updates"].extend([
            {"author":"Support", "text":"Received the sleeve."},
            {"author":"Support", "text":"Return approved for review."},
            {"author":"Customer", "text":"Thank you."}])
        ask(app, "Where is my refund?")
        self.assertEqual(len(app.radio(key="refund_picker").options), 2)
        app.radio(key="refund_picker").set_value("T-107").run()
        self.assertIn("Return approved for review.", [entry.value for entry in app.tabs[0].text])
        self.assertNotIn("Received the sleeve.", [entry.value for entry in app.tabs[0].text])
        tab = ask(app, "Refund status for T-108?")
        self.assertIn("Support hasn’t replied yet.", [entry.value for entry in tab.markdown])
        self.assertFalse(refund_matches("Where is refund T-107 for SD-1044?", ["SD-1044"], requests))
        self.assertFalse(refund_matches("Where is refund T-999?", [], requests))
        self.assertEqual(matching_orders("SD-9999 is for my headphones", ORDERS), ["SD-9999"])
