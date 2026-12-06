"""Clean customer messages and train a word-count classifier."""

import json
import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "bitext_four_intents.csv"
FRESH = ROOT / "data" / "fresh_messages.csv"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
QUEUES = CONFIG["queues"]

# Logging set up as in Lab03 Part 7: one named logger, a log file and the screen.
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "app.log"

log = logging.getLogger("supportdesk")
log.setLevel(logging.INFO)
log.handlers.clear()        # if this module is loaded again (Streamlit reloads it after a code change),
                            # don't add the handlers twice

# to a file ("a" keeps the history from earlier runs; "w" would overwrite it)
file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
log.addHandler(file_handler)

# and to the screen
console = logging.StreamHandler()
console.setFormatter(logging.Formatter("%(levelname)-8s | %(message)s"))
log.addHandler(console)


def normalize(message):
    """Lowercase a ticket, remove dataset placeholders, and keep English words."""
    text = re.sub(r"\{\{[^{}]*\}\}", " ", message.lower())
    return " ".join(re.findall(r"[a-z]+", text))


def prepare(source):
    """Read the two needed columns and keep one clear label per message."""
    raw = pd.read_csv(source, dtype="string", keep_default_na=False)
    if "instruction" not in raw or "intent" not in raw:
        log.error("Training CSV rejected: missing instruction or intent column.")
        raise ValueError("The CSV needs columns named instruction and intent.")

    data = raw[["instruction", "intent"]].copy()
    data["intent"] = data["intent"].str.strip().str.lower()
    data["instruction"] = data["instruction"].str.strip()
    data["text"] = data["instruction"].apply(normalize)
    filled = data[(data["text"] != "") & (data["intent"] != "")]
    supported = filled[filled["intent"].isin(QUEUES)]

    # Remove all copies of a message if the labels disagree.
    label_counts = supported.groupby("text")["intent"].nunique()
    conflicts = label_counts[label_counts > 1].index
    consistent = supported[~supported["text"].isin(conflicts)]
    clean = consistent.drop_duplicates("text").reset_index(drop=True)

    counts = {
        "Loaded rows": len(raw),
        "Empty text or intent": len(raw) - len(filled),
        "Other intents": len(filled) - len(supported),
        "Conflicting label rows": len(supported) - len(consistent),
        "Repeated messages": len(consistent) - len(clean),
        "Usable messages": len(clean),
    }
    per_intent = clean["intent"].value_counts()
    for intent in QUEUES:
        if per_intent.get(intent, 0) < 5:
            log.error(f"Training CSV rejected: fewer than 5 messages for {intent}.")
            raise ValueError(f"Include at least 5 distinct messages for {intent}.")
    log.info(f"Loaded {len(raw)} rows and kept {len(clean)} messages.")
    if counts["Conflicting label rows"] > 0:
        log.warning(f"Removed {counts['Conflicting label rows']} rows whose labels disagree.")
    if counts["Empty text or intent"] > 0 or counts["Other intents"] > 0:
        log.warning(f"Skipped {counts['Empty text or intent']} empty rows and "
                    f"{counts['Other intents']} rows with other intents.")
    return clean, counts


def train(clean):
    """Train on 80% of the messages and check predictions on the other 20%."""
    training, testing = train_test_split(
        clean, test_size=CONFIG["test_fraction"], random_state=CONFIG["seed"],
        stratify=clean["intent"],
    )
    model = Pipeline([
        ("words", CountVectorizer(stop_words="english")),
        ("classifier", MultinomialNB()),
    ])
    model.fit(training["text"], training["intent"])

    results = testing[["instruction", "intent"]].copy()
    results["prediction"] = model.predict(testing["text"])
    most_common = training["intent"].mode().iloc[0]
    scores = {
        "Train messages": len(training),
        "Test messages": len(testing),
        "Accuracy": (results["prediction"] == results["intent"]).mean(),
        "Baseline accuracy": (results["intent"] == most_common).mean(),
    }
    log.info(f"Trained on {len(training)} messages and tested on {len(testing)}.")
    log.info(f"Test accuracy {scores['Accuracy']:.4f} (baseline {scores['Baseline accuracy']:.4f}).")
    return model, results, scores


def score_texts(model, texts):
    """Return the top team and its score for each normalized message."""
    words = model["words"].transform(texts)
    probabilities = model["classifier"].predict_proba(words)
    scored = []
    for row, known in zip(probabilities, words.getnnz(axis=1)):
        best = row.argmax()
        scored.append((QUEUES[model.classes_[best]], float(row[best]) if known else 0.0))
    return scored


def suggest(model, message):
    """Suggest a team for one message before the inbox checks for multiple issues."""
    text = normalize(message)
    if not text:
        raise ValueError("Enter a customer message with English words.")
    team, score = score_texts(model, [text])[0]
    if score < CONFIG["min_model_score"]:
        return "Manual review", score or None
    return team, score


def confusion_counts(results):
    """Count how often each true team (row) was predicted as each team (column).

    results needs an intent column (the true label) and a prediction column.
    """
    teams = list(QUEUES)
    rows = []
    for actual in teams:
        row = []
        for predicted in teams:
            row.append(len(results[(results["intent"] == actual) & (results["prediction"] == predicted)]))
        rows.append(row)
    names = [QUEUES[team] for team in teams]
    return pd.DataFrame(rows, index=names, columns=names)


def team_metrics(results):
    """Precision, recall and F1 for each team, counted by hand, plus their macro average.

    precision = right answers for a team / all messages predicted as that team
    recall    = right answers for a team / all messages that really belong to it
    F1        = 2 * precision * recall / (precision + recall)
    """
    rows = []
    for team in QUEUES:
        right = len(results[(results["intent"] == team) & (results["prediction"] == team)])
        predicted = len(results[results["prediction"] == team])
        actual = len(results[results["intent"] == team])
        precision = right / predicted if predicted else 0.0
        recall = right / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"Team": QUEUES[team], "Messages": actual,
                     "Precision": precision, "Recall": recall, "F1": f1})
    metrics = pd.DataFrame(rows)
    # Macro average: every team counts the same, however many messages it has.
    rows.append({"Team": "Macro average", "Messages": len(results),
                 "Precision": metrics["Precision"].mean(), "Recall": metrics["Recall"].mean(),
                 "F1": metrics["F1"].mean()})
    return pd.DataFrame(rows)


def evaluate_fresh(model, source=FRESH):
    """Test the model on new hand-labelled messages that were never used for training."""
    fresh = pd.read_csv(source, dtype="string", keep_default_na=False)
    if "message" not in fresh or "intent" not in fresh or fresh.empty:
        log.error("Fresh test file rejected: it needs message and intent columns.")
        raise ValueError("The fresh test CSV needs columns named message and intent.")
    fresh["intent"] = fresh["intent"].str.strip().str.lower()
    unknown = fresh[~fresh["intent"].isin(QUEUES)]
    if len(unknown) > 0:
        bad = unknown["intent"].iloc[0]
        log.error(f"Fresh test file rejected: unknown intent {bad}.")
        raise ValueError(f"Unknown intent in the fresh test CSV: {bad}.")
    texts = [normalize(message) for message in fresh["message"]]
    if "" in texts:
        log.error("Fresh test file rejected: a message has no English words.")
        raise ValueError(f"Row {texts.index('') + 2} of the fresh test CSV needs an English message.")
    fresh["prediction"] = model.predict(texts)
    # The same score the inbox uses: 0.00 means none of the words were seen in training.
    fresh["score"] = [score for team, score in score_texts(model, texts)]
    accuracy = (fresh["prediction"] == fresh["intent"]).mean()
    mistakes = fresh[fresh["prediction"] != fresh["intent"]]
    log.info(f"Fresh test: {len(fresh) - len(mistakes)} of {len(fresh)} right (accuracy {accuracy:.4f}).")
    for message, intent, prediction in zip(mistakes["message"], mistakes["intent"], mistakes["prediction"]):
        log.warning(f"Fresh mistake: expected {intent}, predicted {prediction}: {message}")
    return accuracy, mistakes, confusion_counts(fresh), team_metrics(fresh)
