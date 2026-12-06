"""Customer help center, with optional agent and course demonstration screens."""

import io

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure

from customer import conversation, help_center, my_requests
from feedback import show_ratings
from ticket_inbox import ASSIGNED, READY, REVIEW, analyse, decisions_table, import_tickets, next_id, similar_example
from workflow import (FRESH, QUEUES, ROOT, SAMPLE, confusion_counts, evaluate_fresh, log, normalize, prepare,
                      team_metrics, train)

DEMO = ROOT / "data" / "demo_inbox.csv"


@st.cache_data(show_spinner=False)
def load_workspace(contents):
    clean, counts = prepare(io.BytesIO(contents))
    model, results, scores = train(clean)
    reference = clean.drop(index=results.index)
    routing = analyse(model, results["instruction"])
    results["routed_team"] = [team for team, reason in routing]
    results["review_reason"] = [reason for team, reason in routing]
    return clean, counts, model, results, scores, reference


@st.cache_data(show_spinner=False)
def check_fresh(contents, fresh_contents):
    """Run the fresh test once per training file and fresh file, not on every click."""
    model = load_workspace(contents)[2]
    return evaluate_fresh(model, io.BytesIO(fresh_contents))


def add_tickets():
    with st.popover("Add tickets"):
        with st.form("add_one", clear_on_submit=True):
            message = st.text_area("New customer message", max_chars=3000)
            if st.form_submit_button("Add to inbox"):
                if normalize(message):
                    ticket_id = next_id(st.session_state.tickets)
                    st.session_state.tickets[ticket_id] = {
                        "subject": message.strip()[:55], "message": message.strip(), "assigned_team": ""}
                    st.session_state.pending_selection = ticket_id
                    st.rerun()
                else:
                    log.warning("Ticket not added: the message has no English words.")
                    st.warning("Enter a customer message with English words.")
        st.divider()
        new_csv = st.file_uploader("Import incoming tickets", type="csv", key="incoming")
        st.caption("Include a message column. Optional columns are ticket_id, subject and assigned_team.")
        if st.button("Import CSV", disabled=new_csv is None):
            try:
                imported = import_tickets(io.BytesIO(new_csv.getvalue()), st.session_state.tickets)
                changed = [key for key in imported if imported[key] != st.session_state.tickets.get(key)]
                if changed:
                    log.info(f"Imported {len(changed)} new or updated tickets from CSV.")
                    st.session_state.tickets = imported
                    st.session_state.pending_selection = changed[0]
                    st.rerun()
                else:
                    st.info("These ticket IDs are already in the inbox.")
            except (ValueError, OSError) as error:
                log.error(f"Ticket CSV import failed: {error}")
                st.error(str(error))


def show_ticket(row, model, reference):
    st.caption(row["ticket_id"] + "  /  " + row["status"])
    st.subheader(row["subject"], anchor=False)
    st.text(row["message"])
    st.divider()
    st.caption("Routing recommendation")
    st.write("**" + (row["suggested_team"] or "Agent review needed") + "**")
    st.write(row["reason"])
    match = similar_example(model, reference, row["message"], row["suggested_team"])
    if match:
        with st.expander("See a similar labelled training message"):
            st.text(match[0])
            st.caption(f"Training label: {match[1]}")
    if row["assigned_team"]:
        st.success("Assigned to " + row["assigned_team"])
    options = list(QUEUES.values())
    initial = row["assigned_team"] or row["suggested_team"]
    with st.form("review_" + row["ticket_id"], border=False):
        selected = st.selectbox("Assign to team", options, index=options.index(initial) if initial else None,
                                placeholder="Choose a team")
        if st.form_submit_button("Save assignment", type="primary"):
            if selected:
                st.session_state.tickets[row["ticket_id"]]["assigned_team"] = selected
                st.rerun()
            else:
                st.warning("Select a team before saving.")
    if row["ticket_id"] in st.session_state.my_requests:
        st.subheader("Customer conversation", anchor=False)
        conversation(row["ticket_id"], "Support")


def show_inbox(model, reference):
    if "pending_selection" in st.session_state:
        st.session_state.pick = st.session_state.pop("pending_selection")
        st.session_state.inbox_filter = "All"
    rows = decisions_table(model, st.session_state.tickets)
    st.title("Support inbox")
    st.write("Review incoming messages and assign each ticket to the team that can help.")
    with st.container(horizontal=True, gap="small"):
        add_tickets()
        st.download_button("Export decisions", rows.to_csv(index=False), "ticket_decisions.csv", "text/csv")
    totals = rows["status"].value_counts()
    summary = st.columns(3)
    for column, state in zip(summary, [REVIEW, READY, ASSIGNED]):
        column.metric(state, int(totals.get(state, 0)), border=True)
    left, right = st.columns([0.95, 1.4], gap="medium")
    with left, st.container(key="ticket_list"):
        st.subheader("Tickets", anchor=False)
        view = st.selectbox("Filter tickets", ["All", REVIEW, READY, ASSIGNED], key="inbox_filter")
        visible = rows if view == "All" else rows[rows["status"] == view]
        if visible.empty:
            st.info("No tickets in this view.")
            return
        labels = dict(zip(visible["ticket_id"], visible["subject"]))
        ids = list(labels)
        if st.session_state.get("pick") not in ids:
            st.session_state.pick = ids[0]
        choose = st.radio if len(ids) <= 8 else st.selectbox
        ticket_id = choose("Select a ticket", ids, key="pick", format_func=lambda key: key + " · " + labels[key])
    with right, st.container(key="selected_ticket"):
        show_ticket(rows.loc[rows["ticket_id"] == ticket_id].iloc[0], model, reference)
    st.caption("Assignments stay in this browser session. Export the CSV to keep or reopen your decisions.")


def plot_counts(clean):
    sizes = clean["intent"].map(QUEUES).value_counts().sort_values()
    figure = Figure(figsize=(7, 2.6), layout="constrained")
    axis = figure.subplots()
    bars = axis.barh(sizes.index, sizes.values, color="#27775b", height=0.56)
    axis.bar_label(bars, padding=4)
    axis.set(title="Cleaned messages per team", xlabel="Cleaned messages", ylabel="Team",
             xlim=(0, sizes.max() * 1.15))
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    st.pyplot(figure)


def plot_lengths(clean):
    """Histogram of how many words each cleaned message has (Lab06 ax.hist)."""
    words = [len(text.split()) for text in clean["text"]]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.hist(words, bins=16, color="#27775b")
    ax.set_title("Words per cleaned message")
    ax.set_xlabel("Words")
    ax.set_ylabel("Messages")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)        # free the figure's memory after Streamlit has drawn it
    st.caption(f"Average {sum(words) / len(words):.1f} words. Shortest {min(words)}, longest {max(words)}.")


def plot_confusion(table, title):
    """Heatmap of true team (rows) against predicted team (columns), as in Lab06."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted team")
    ax.set_ylabel("True team")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)        # free the figure's memory after Streamlit has drawn it


def show_metrics(metrics):
    """Show precision, recall and F1 per team with a plain-English definition."""
    st.dataframe(metrics.round(3), hide_index=True)
    st.caption("Precision: of the messages sent to a team, the share that belonged there. "
               "Recall: of a team's real messages, the share the model found. F1 combines both.")


def show_fresh(contents):
    """Run the model on the fresh hand-labelled messages and show the results."""
    st.subheader("Fresh messages test")
    try:
        accuracy, mistakes, table, metrics = check_fresh(contents, FRESH.read_bytes())
    except (ValueError, OSError) as error:
        log.error(f"Could not run the fresh test: {error}")
        st.warning(f"Could not run the fresh test. {error}")
        return
    total = int(table.values.sum())
    st.metric("Correct top predictions", f"{total - len(mistakes)} / {total}")
    st.write(f"Accuracy on fresh messages: {accuracy:.1%}.")
    st.caption("These messages were drafted with an AI assistant in everyday wording and labelled before testing. "
               "They are not from the Bitext dataset, so they show how the model handles new wording.")
    matrix, numbers = st.columns(2, gap="large")
    with matrix:
        plot_confusion(table, "Fresh messages")
    with numbers:
        show_metrics(metrics)
    st.write("**Mistakes on fresh messages**")
    if mistakes.empty:
        st.info("No mistakes on the fresh messages.")
    else:
        wrong = mistakes.copy()
        wrong["expected_team"] = wrong["intent"].map(QUEUES)
        wrong["predicted_team"] = wrong["prediction"].map(QUEUES)
        st.dataframe(wrong[["message", "expected_team", "predicted_team", "score"]].round(2), hide_index=True)
        st.caption("A score of 0.00 means none of the words appeared in training. "
                   "In the inbox, scores below 0.70 go to an agent for review instead of being routed.")


def show_evaluation(clean, counts, results, scores, contents):
    distribution, evaluation = st.columns(2, gap="large")
    with distribution:
        st.subheader("Messages by team")
        plot_counts(clean)
        st.subheader("Message length")
        plot_lengths(clean)
        with st.expander("Cleaning summary"):
            st.table(pd.Series(counts, name="Rows"))
        st.download_button("Download cleaned CSV", clean.to_csv(index=False), "cleaned_tickets.csv", "text/csv")
    with evaluation:
        st.subheader("Held-out test")
        correct = (results["prediction"] == results["intent"]).sum()
        st.metric("Correct top predictions", f"{correct:,} / {len(results):,}")
        st.write(f'Accuracy: {scores["Accuracy"]:.1%}. Most-common-team baseline: {scores["Baseline accuracy"]:.1%}.')
        ready = results[results["routed_team"] != ""]
        st.write(f'Ready to route: {len(ready):,} of {len(results):,} messages ({len(ready) / len(results):.1%}).')
        if not ready.empty:
            correct_ready = (ready["routed_team"] == ready["intent"].map(QUEUES)).sum()
            st.write(f'Correct among ready tickets: {correct_ready:,} of {len(ready):,} ({correct_ready / len(ready):.1%}).')
        st.caption("Bitext contains similar phrasings. The fresh messages test below checks new wording.")
    examples = results.copy()
    examples["expected_team"] = examples["intent"].map(QUEUES)
    examples["predicted_team"] = examples["prediction"].map(QUEUES)
    if st.checkbox("Show prediction mistakes only"):
        examples = examples[examples["intent"] != examples["prediction"]]
    if examples.empty:
        st.info("No prediction mistakes in this test split.")
    else:
        st.dataframe(examples[["instruction", "expected_team", "predicted_team"]].head(10), hide_index=True)
    st.download_button("Download test predictions", results.to_csv(index=False), "test_predictions.csv", "text/csv")
    st.divider()
    st.subheader("Held-out test: true vs predicted team")
    matrix, numbers = st.columns(2, gap="large")
    with matrix:
        plot_confusion(confusion_counts(results), "Held-out split")
    with numbers:
        show_metrics(team_metrics(results))
        st.caption("Almost every message is on the diagonal. Bitext has many similar phrasings, "
                   "so this random split is easier than real customer messages.")
    st.divider()
    show_fresh(contents)


def staff_workspace():
    inbox, data_tab = st.tabs(["Agent inbox", "Data & evaluation"])
    with data_tab:
        st.title("Data & evaluation")
        show_ratings()
        with st.expander("Training data"):
            upload = st.file_uploader("Use a different labelled training CSV", type="csv", key="training")
            st.caption("The included data is from Bitext. Use public or fictional examples with instruction and intent columns.")
    try:
        contents = upload.getvalue() if upload is not None else SAMPLE.read_bytes()
        clean, counts, model, results, scores, reference = load_workspace(contents)
    except (ValueError, OSError) as error:
        log.error(f"Could not load the training data: {error}")
        with data_tab:
            st.error(f"Could not load the training data. {error}")
        with inbox:
            st.info("Replace or remove the invalid training file in Data & evaluation.")
        return
    with inbox:
        show_inbox(model, reference)
    with data_tab:
        show_evaluation(clean, counts, results, scores, contents)


def switch_view():
    st.session_state.staff_view = not st.session_state.get("staff_view", False)


st.set_page_config(page_title="SupportDesk | Help center", layout="wide")
st.html(ROOT / "style.css")
st.html('<div class="desk-brand"><span class="desk-mark" aria-hidden="true">S</span>SupportDesk</div>')
if "tickets" not in st.session_state:
    st.session_state.tickets = import_tickets(DEMO, {})
if "my_requests" not in st.session_state:
    st.session_state.my_requests = {}

if st.session_state.get("staff_view", False):
    st.button("Back to customer view", on_click=switch_view)
    staff_workspace()
else:
    get_help, requests = st.tabs(["Get help", "My requests"])
    with get_help:
        _, _, model, _, _, _ = load_workspace(SAMPLE.read_bytes())
        help_center(model)
    with requests:
        my_requests()
    st.divider()
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.caption("Demo store · Sample orders and local support requests")
        st.button("Project tools", type="tertiary", on_click=switch_view)
