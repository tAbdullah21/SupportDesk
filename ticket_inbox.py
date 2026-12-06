"""Classify incoming messages, find illustrative examples and record review decisions."""

import re

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from workflow import CONFIG, QUEUES, normalize, score_texts

READY = "Ready to route"
REVIEW = "Needs review"
ASSIGNED = "Assigned"


def analyse(model, messages):
    """Use one classifier on tickets and on clauses that may describe different issues."""
    messages = list(messages)
    texts = {}
    clauses = []
    for message in messages:
        whole = normalize(message)
        parts = [normalize(part) for part in re.split(r"[.!?;]+|\b(?:and|but|also)\b", message, flags=re.I)]
        parts = [part for part in parts if part]
        texts[whole] = None
        for part in parts:
            texts[part] = None
        clauses.append(parts)
    if not messages:
        return []
    scores = dict(zip(texts, score_texts(model, list(texts))))

    suggestions = []
    for message, parts in zip(messages, clauses):
        team, score = scores[normalize(message)]
        candidates = []
        for part in parts:
            part_team, part_score = scores[part]
            if part_score >= CONFIG["clause_score"] and part_team not in candidates:
                candidates.append(part_team)
        if len(candidates) > 1:
            suggestions.append(("", "Possible separate issues: " + " and ".join(candidates) + "."))
        elif score == 0:
            suggestions.append(("", "No familiar support terms were found. Ask what the customer needs help with."))
        elif score < CONFIG["min_model_score"]:
            suggestions.append(("", "The wording gives too little evidence to choose one team."))
        else:
            suggestions.append((team, "The message matches wording seen in this team’s training messages."))
    return suggestions


def similar_example(model, training, message, team):
    """Find the closest training text by word-count cosine similarity."""
    candidates = training
    if team:
        candidates = training[training["intent"].map(QUEUES) == team]
    words = model["words"]
    scores = cosine_similarity(words.transform([normalize(message)]), words.transform(candidates["text"]))[0]
    best = scores.argmax()
    if scores[best] < 0.4:
        return None
    row = candidates.iloc[best]
    return row["instruction"], QUEUES[row["intent"]]


def next_id(existing):
    numbers = [int(key[2:]) for key in existing if re.fullmatch(r"T-[0-9]{1,12}", key)]
    number = max(numbers, default=0) + 1
    return f"T-{number:03d}"


def import_tickets(source, existing):
    """Validate the complete import before adding tickets. Reimported IDs are idempotent."""
    data = pd.read_csv(source, dtype=str, keep_default_na=False)
    if "message" not in data or data.empty:
        raise ValueError("Include a message column and at least one ticket.")
    output = existing.copy()
    for number, row in enumerate(data.to_dict("records"), start=2):
        message = row["message"].strip()
        ticket_id = row.get("ticket_id", "").strip() or next_id(output)
        subject = row.get("subject", "").strip() or message[:55]
        assigned = row.get("assigned_team", "").strip()
        if not normalize(message):
            raise ValueError(f"Row {number} needs an English customer message.")
        if assigned and assigned not in QUEUES.values():
            raise ValueError(f"Row {number} has an unknown assigned team.")
        if ticket_id in output:
            if output[ticket_id]["message"] != message:
                raise ValueError(f"Ticket {ticket_id} already has a different message. Use a unique ID.")
            if assigned and not output[ticket_id]["assigned_team"]:
                output[ticket_id] = {**output[ticket_id], "assigned_team": assigned}
            continue
        output[ticket_id] = {"subject": subject, "message": message, "assigned_team": assigned}
    return output


def decisions_table(model, tickets):
    rows = []
    routing = analyse(model, [ticket["message"] for ticket in tickets.values()])
    for (ticket_id, ticket), (team, reason) in zip(tickets.items(), routing):
        state = READY if team else REVIEW
        if ticket["assigned_team"]:
            state = ASSIGNED
        rows.append({"ticket_id": ticket_id, **ticket, "suggested_team": team, "status": state, "reason": reason})
    return pd.DataFrame(rows)
