"""Collect optional reply ratings and summarize them across local demo sessions."""

import hashlib
import json
import sqlite3
from contextlib import closing
from uuid import uuid4

import pandas as pd
import streamlit as st

from workflow import ROOT

DATABASE = ROOT / "feedback.sqlite3"


def save_vote(reply_id, source, topic, vote):
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS ratings (
            reply_id TEXT PRIMARY KEY, source TEXT NOT NULL, topic TEXT NOT NULL,
            vote TEXT NOT NULL CHECK (vote IN ('Yes', 'No')))""")
        db.execute("""INSERT INTO ratings VALUES (?, ?, ?, ?)
            ON CONFLICT(reply_id) DO UPDATE SET vote = excluded.vote""", (reply_id, source, topic, vote))


def record_vote(reply_id, source, topic, vote):
    try:
        save_vote(reply_id, source, topic, vote)
    except sqlite3.Error:
        st.session_state.rating_error = reply_id
        return
    st.session_state.ratings[reply_id] = vote
    st.session_state.pop("rating_error", None)


def rate_reply(source, topic, identity, placement="answer"):
    if "rating_session" not in st.session_state:
        st.session_state.rating_session = uuid4().hex
        st.session_state.ratings = {}
    # The same support message can appear in both the answer and the request thread.
    # Only the widget key needs to differ between those locations.
    parts = [st.session_state.rating_session, source, topic, identity]
    reply_id = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    current = st.session_state.ratings.get(reply_id)
    st.caption("Was this the reply you expected?")
    with st.container(horizontal=True, gap="small"):
        for choice in ("Yes", "No"):
            st.button(choice, key=f"rate_{placement}_{reply_id}_{choice}", disabled=current == choice,
                      type="primary" if current == choice else "secondary", on_click=record_vote,
                      args=(reply_id, source, topic, choice))
    if st.session_state.get("rating_error") == reply_id:
        st.warning("Your feedback could not be saved. Please try again.")
    elif current:
        st.caption(f'You rated this reply “{current}”.')


def rating_summary():
    columns = ["Reply type", "Topic", "Yes", "No"]
    if not DATABASE.is_file():
        return pd.DataFrame(columns=columns)
    with closing(sqlite3.connect(DATABASE)) as db:
        rows = db.execute("""SELECT source, topic, SUM(vote = 'Yes'), SUM(vote = 'No')
                             FROM ratings GROUP BY source, topic ORDER BY source, topic""").fetchall()
    return pd.DataFrame(rows, columns=columns)


def show_ratings():
    st.subheader("Customer feedback", anchor=False)
    try:
        summary = rating_summary()
    except sqlite3.Error:
        st.warning("The saved ratings could not be opened.")
        return
    if summary.empty:
        st.caption("Ratings will appear here when a customer chooses Yes or No under a reply.")
        return
    yes, no = int(summary["Yes"].sum()), int(summary["No"].sum())
    total = yes + no
    st.write(f"**{yes / total:.0%}** of {total} rated {'reply' if total == 1 else 'replies'} met expectations · **{yes} Yes** · **{no} No**")
    with st.expander("Ratings by topic"):
        st.table(summary, hide_index=True)
        st.download_button("Download feedback summary", summary.to_csv(index=False), "reply_ratings.csv", "text/csv")
