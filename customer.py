"""Customer self-service, with fictional order records and requests scoped to one session."""

import pandas as pd
import streamlit as st

from feedback import rate_reply
from shopping_help import ORDER_ID, REQUEST_ID, matching_orders, next_step, refund_matches
from ticket_inbox import next_id
from workflow import ROOT, normalize

ORDERS = pd.read_csv(ROOT / "data" / "demo_orders.csv").set_index("order_id")
TOPICS = {
    "Track an order": ("Order tracking", "Where is my order?"),
    "Request a refund": ("Refund requests", "I'd like a refund for my order."),
    "Payment problem": ("Payment support", "My payment failed at checkout."),
    "Sign-in help": ("Account access", "I forgot my password."),
}


def order_number(text):
    match = ORDER_ID.search(text)
    return "SD-" + match.group(1) if match else None


def start_question(question, team=None):
    st.session_state.question = question.strip()
    st.session_state.topic_choice = team
    st.session_state.pop("order_picker", None)
    st.session_state.pop("refund_picker", None)


def submit_question():
    start_question(st.session_state.customer_text)


def use_topic(label):
    team, sample = TOPICS[label]
    st.session_state.customer_text = sample
    start_question(sample, team)


def use_order(code):
    question = f"Where is order {code}?"
    st.session_state.customer_text = question
    start_question(question, "Order tracking")


def ticket_status(ticket, request):
    updates = request["updates"]
    if updates:
        return "Reply received" if updates[-1]["author"] == "Support" else "Awaiting reply"
    return "With support" if ticket["assigned_team"] else "Received"


def open_request(question, team, order_id, tickets, requests, subject=None):
    """Keep repeated clicks on the same request idempotent."""
    for ticket_id, item in requests.items():
        if (item["question"], item["team"], item["order_id"]) == (question, team, order_id):
            return ticket_id
    ticket_id = next_id(tickets)
    subject = subject or team or "Customer support"
    if order_id:
        subject += " · " + order_id
    tickets[ticket_id] = {"subject": subject, "message": question, "assigned_team": ""}
    requests[ticket_id] = {"question": question, "team": team, "order_id": order_id, "updates": []}
    return ticket_id


def request_form(question, team, order_id, label, subject=None):
    requests = st.session_state.my_requests
    if st.button(label, type="primary", key="send_request"):
        ticket_id = open_request(question, team, order_id, st.session_state.tickets, requests, subject)
        st.session_state.receipt = ticket_id
    receipt = st.session_state.get("receipt")
    if receipt in requests:
        item = requests[receipt]
        if (item["question"], item["team"], item["order_id"]) == (question, team, order_id):
            st.success(f"Request {receipt} received. You can see updates in My requests.")


def pick_order(candidates):
    if len(candidates) == 1:
        return candidates[0]
    options = candidates or ORDERS.index.tolist()
    return st.radio("Which order do you need help with?", options, index=None, key="order_picker",
                    format_func=order_label)


def order_label(code):
    return f"{ORDERS.at[code, 'item']} ({code})" if code in ORDERS.index else code


def show_refund_status(question, orders):
    st.subheader("Your refund request", anchor=False)
    requests = st.session_state.my_requests
    matches = refund_matches(question, orders, requests)
    if not matches:
        references = [order_label(code) for code in orders]
        number = REQUEST_ID.search(question)
        if number:
            references.append(number.group().upper())
        scope = " for " + ", ".join(references) if references else ""
        st.write(f"We couldn’t find a refund request{scope} in this session.")
        st.write("Check the request number in My requests, or choose Request a refund to start one.")
        rate_reply("Help center", "Refund status", (question, "no matching request"))
        return

    def describe(key):
        order = requests[key]["order_id"]
        return f"{key} · {order_label(order)}" if order else key

    key = matches[0] if len(matches) == 1 else st.radio(
        "Which refund would you like to check?", matches, format_func=describe, index=None, key="refund_picker")
    if key is None:
        return
    request = requests[key]
    status = ticket_status(st.session_state.tickets[key], request)
    st.write(f"**{describe(key)}** · {status}")
    updates = request["updates"]
    last_reply = next((i for i in reversed(range(len(updates))) if updates[i]["author"] == "Support"), None)
    if last_reply is not None:
        st.caption("Latest support reply")
        st.text(updates[last_reply]["text"])
        rate_reply("Support reply", request["team"], (key, last_reply))
    else:
        st.write("Support hasn’t replied yet.")
        rate_reply("Help center", "Refund status", (question, key, status))
    st.caption("Open My requests to see the conversation or send a follow-up.")


def show_answer(model):
    question = st.session_state.get("question")
    if question is None:
        return
    if not normalize(question):
        st.info("Type a question in English, or choose one of the topics above.")
        return
    orders = matching_orders(question, ORDERS)
    team = st.session_state.topic_choice or next_step(question, model, orders)
    with st.container(key="help_answer"):
        st.caption("Your question")
        st.text(question)
        order_id = orders[0] if len(orders) == 1 else None
        if team == "Refund status":
            show_refund_status(question, orders)
            return
        elif team == "Duplicate charge":
            st.subheader("Charged twice?", anchor=False)
            st.write("Send the original message to payment support so they can check both charges. Leave out your card number.")
            if orders:
                order_id = pick_order(orders)
                if order_id is None:
                    return
                st.write(order_label(order_id))
            request_form(question, "Payment support", order_id, "Report a duplicate charge", "Duplicate charge")
        elif team in ("Order tracking", "Refund requests"):
            heading = "Track your order" if team == "Order tracking" else "Start a refund request"
            st.subheader(heading, anchor=False)
            order_id = pick_order(orders)
            if order_id is None:
                return
            if order_id not in ORDERS.index:
                st.write(f"We couldn't find {order_id} in the demo store. Check the number or send it to support.")
                request_form(question, team, order_id, "Ask support to check")
            else:
                record = ORDERS.loc[order_id]
                st.write(f'**{record["item"]}** · {order_id}')
                if team == "Order tracking":
                    st.write(f'**{record["status"]}**')
                    st.write(record["update"])
                    request_form(question, team, order_id, "I still need help")
                else:
                    st.write("Send this order to the returns team for review. You can add details and read their reply in My requests.")
                    request_form(question, team, order_id, "Send refund request")
        elif team == "Payment support":
            st.subheader("Trouble at checkout?", anchor=False)
            st.write("Check your order history for a confirmation before trying again. If a charge appears without an order, ask support to check it. Leave out your card details.")
            request_form(question, team, order_id, "Get help with this payment")
        elif team == "Account access":
            st.subheader("Get back into your account", anchor=False)
            st.write("On the store’s sign-in page, select **Forgot password** and use the newest reset email. If the link has expired or no email arrives, you can ask support for help here.")
            request_form(question, team, order_id, "Get help signing in")
        else:
            st.subheader("Tell us a little more", anchor=False)
            st.write("What were you trying to do, and what happened? Add the details to your question, choose a topic above, or send the whole message to support.")
            request_form(question, "", order_id, "Send to support")
        rate_reply("Help center", team, (question, order_id))


def conversation(ticket_id, author):
    """Both sides of the local demo read and update the same request thread."""
    request = st.session_state.my_requests[ticket_id]
    for index, entry in enumerate(request["updates"]):
        st.caption(entry["author"])
        st.text(entry["text"])
        if author == "Customer" and entry["author"] == "Support":
            rate_reply("Support reply", request["team"] or "Customer support", (ticket_id, index), "thread")
    field = "Add a follow-up" if author == "Customer" else "Reply to the customer"
    with st.form(f"thread_{author}_{ticket_id}", clear_on_submit=True, border=False):
        note = st.text_area(field, max_chars=1500)
        if st.form_submit_button("Send follow-up" if author == "Customer" else "Send reply"):
            if note.strip():
                request["updates"].append({"author": author, "text": note.strip()})
                st.rerun()
            st.warning("Enter a message first.")


def help_center(model):
    st.title("How can we help you?")
    st.write("Track a delivery, request a refund, or get help with checkout and sign-in.")
    if "customer_text" not in st.session_state:
        st.session_state.customer_text = st.session_state.get("question", "")
    main, orders = st.columns([1.4, 0.85], gap="medium")
    with main:
        with st.container(key="ask_panel"):
            with st.form("ask", border=False):
                st.text_input("What happened?", key="customer_text", max_chars=1500,
                              placeholder="For example, where are my headphones?")
                st.form_submit_button("Get help", key="ask_help", type="primary", on_click=submit_question)
            st.caption("Or choose a topic")
            with st.container(horizontal=True, gap="small"):
                for label in TOPICS:
                    st.button(label, key="topic_" + label, on_click=use_topic, args=(label,))
        show_answer(model)
    with orders, st.container(key="your_orders"):
        st.subheader("Your demo orders", anchor=False)
        st.caption("Choose an order to see its delivery status.")
        for code, record in ORDERS.iterrows():
            st.button(f'{record["item"]} · {code}', key="track_" + code,
                      on_click=use_order, args=(code,), width="stretch")


def my_requests():
    st.title("My requests")
    st.caption("Requests and replies are saved for this demo session.")
    requests = st.session_state.my_requests
    if not requests:
        st.info("You haven’t sent a support request yet. Use Get help to start one.")
        return
    for key in reversed(requests):
        item = requests[key]
        ticket = st.session_state.tickets[key]
        status = ticket_status(ticket, item)
        with st.expander(f'{key} · {ticket["subject"]} · {status}', expanded=(key == next(reversed(requests)))):
            st.caption("Your original message")
            st.text(item["question"])
            if ticket["assigned_team"]:
                st.write("Your support team: " + ticket["assigned_team"])
            conversation(key, "Customer")
