# SupportDesk

SupportDesk helps online shoppers describe a problem, find the right support department and follow up on a request. It handles order tracking, refunds, payment issues and account access through a Streamlit interface. The application uses fictional order records and a local text classifier trained on public customer-support messages.

## Start in VS Code

1. Install Python 3.12 and the Python extension for VS Code.
2. Extract this ZIP and open the **SupportDesk** folder in VS Code.
3. Open **run.py**, select your Python 3.12 interpreter and click **Run Python File** in the top right.
4. Wait for package installation, then open the **Local URL** printed in the terminal. Stop the app with **Control+C**.

The launcher creates `.supportdesk-env` inside the project and installs `requirements.txt`. The first installation needs internet access. The classifier runs locally and requires no API key.

If macOS reports **Operation not permitted** for Downloads, allow VS Code access to Downloads in System Settings, reopen VS Code and open the project folder again.

For an environment that already has the dependencies installed, run these commands from the project folder using its Python interpreter.

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Try the customer journey

| Customer message | Expected behavior |
| --- | --- |
| Where are my headphones? | Match the headphones to order SD-1042 and show the recorded delivery update. |
| The laptop sleeve doesn't fit. Can I send it back? | Show the sleeve and the option to send a refund request. |
| I was charged twice for my headphones. | Offer to report the duplicate charge with the original message and order number. |
| I forgot my password. | Show account-access guidance. |
| My payment failed. I also forgot my password. | Ask the customer to clarify the issue. |
| Where is order SD-9999? | Explain that the order could not be found. |

After sending a refund request, ask **What happened to my refund?** to see its status. Open **Project tools**, select that request and send a support reply. Return to the customer screen to read the reply. **My requests** holds the conversation during the current session.

Customers can answer **Was this the reply you expected?** with Yes or No. Changing the vote updates the same rating. Feedback totals and a CSV download appear under **Project tools → Data & evaluation → Customer feedback**. Ratings persist locally in `feedback.sqlite3`. Customer conversations and inbox changes are held in the current session. Export the reviewed inbox to retain assignments.

## Support and evaluation views

**Project tools** includes an agent inbox with six fictional practice tickets. An agent sees the original message, suggested department, score and a similar labelled training message when a sufficiently close example exists. The agent can review the suggestion, save an assignment and reply to a customer request.

An inbox CSV needs a `message` column. Optional columns are `ticket_id`, `subject` and `assigned_team`. Exporting and re-importing the reviewed inbox preserves assignments. The export does not preserve customer conversations.

**Data & evaluation** shows the cleaning summary, department counts, message-length histogram, confusion matrices, prediction mistakes and per-department metrics. It accepts an alternative training CSV containing `instruction` and `intent`, with at least five distinct usable messages for each supported intent. Customer self-service continues to use the bundled training data.

## Data processing with Python

| Step | Implementation |
| --- | --- |
| Load | `pandas.read_csv` reads the message and intent columns. |
| Validate | Check required columns, supported labels and sufficient examples for all four departments. Invalid input produces a message in the interface. |
| Clean | Strip spaces, lowercase text, remove placeholders and punctuation, discard empty entries and unsupported intents, remove conflicting labels and deduplicate normalized messages. |
| Explore | Count retained messages, departments and words per message using pandas. |
| Visualize | Use Matplotlib for a department bar chart and message-length histogram, and seaborn for confusion-matrix heatmaps. |
| Transform | Split with seed 42 and a stratified 80/20 split. A scikit-learn Pipeline fits `CountVectorizer(stop_words="english")` and `MultinomialNB` using only the training portion. |
| Export | Download cleaned messages, test predictions and reviewed inbox assignments as CSV files. |
| Summary | Show cleaning counts, evaluation metrics and customer-feedback totals. Log processing results and errors in `logs/app.log`. |

Text is stored in CSV rows. Cleaning standardizes the message text, and transformation converts its words into numeric counts for classification.

## How a department is selected

| Training label | Department |
| --- | --- |
| `track_order` | Order tracking |
| `get_refund` | Refund requests |
| `payment_issue` | Payment support |
| `recover_password` | Account access |

Naive Bayes learns word frequencies within each department and scores a new message. In the inbox, messages with no recognized words or a highest score below 0.70 go to review. Clauses that confidently indicate different departments are flagged as mixed requests, using a threshold of 0.85. These settings are in `config.json`.

Cosine similarity compares word-count vectors to display a related training message when similarity reaches 0.40. The example illustrates familiar wording. An agent still chooses the final assignment.

The customer interface combines the classifier with item-name matching and specific phrases such as **charged twice** and **send it back**. Delivery facts come from the fictional order CSV. Refund status comes from an existing request and its support replies. Selecting a topic or order explicitly uses that choice.

## Results and limitations

The bundled 3,986 rows become 3,627 usable messages, divided into 2,901 training and 726 test messages.

| Evaluation | Result |
| --- | --- |
| Held-out Bitext top predictions | 725/726 correct, 99.9% |
| Most-common-department baseline on Bitext | 199/726 correct, 27.4% |
| Additional 40-message evaluation | 27/40 correct, 67.5% |
| Macro F1 on the 40 messages | 0.675 |
| Full inbox rules on the 40 messages | 25 suggestions, 15 held for review, 21/25 suggestions correct |

The Bitext split contains similar wording on both sides, which makes its score optimistic. The 40 additional messages contain everyday wording, with ten messages per department. Claude drafted this set, which was labelled and excluded from model fitting. It was also used to compare stop-word settings, so it is a development evaluation. A new independent test would require additional messages and a fixed model.

For example, **where's my stuff** contains no recognized vocabulary and goes to review. The classifier can also give a high score to the wrong department. On the 40 messages, the inbox rules withheld nine wrong top predictions and six correct ones, while four wrong suggestions remained. A score is not a guarantee of correctness.

Other limitations include English-only text processing, four supported departments, loss of negation through stop-word removal and imperfect mixed-topic detection. The application uses fictional records, with no account authentication, payment processing, carrier connection or email delivery.

## Tests

Run the suite from the project folder.

```
python -m pytest tests/ -q
```

If you launched with `run.py`, use its environment directly.

macOS

```
.supportdesk-env/bin/python -m pytest tests/ -q
```

Windows

```
.supportdesk-env\Scripts\python.exe -m pytest tests/ -q
```

The suite covers cleaning, invalid inputs, model evaluation, inbox import/export, review rules, reply feedback and Streamlit interactions. It also checks the 20 customer scenarios in `tests/customer_questions.csv`, including expected actions and order references.

## Project files

| File or folder | Purpose |
| --- | --- |
| `app.py`, `customer.py`, `style.css` | Customer interface and support workspace |
| `workflow.py` | Loading, cleaning, logging, training and evaluation |
| `ticket_inbox.py` | Review rules, related examples and inbox import/export |
| `shopping_help.py` | Item matching and customer action selection |
| `feedback.py` | Local reply-rating storage and summaries |
| `run.py`, `requirements.txt` | Launcher and dependency versions |
| `config.json`, `.streamlit/config.toml` | Model settings and interface configuration |
| `data/` | Public training subset, additional evaluation messages and fictional records |
| `tests/` | Automated tests and expected customer scenarios |
| `AI_Usage_Report.md` | Development assistance and verification record |

The `.gitignore` excludes local environments, caches, feedback databases, logs and local secrets from GitHub.

## Sources and course concepts

Training data comes from Bitext Innovations' public customer-support dataset under CDLA-Sharing-1.0. The bundled subset keeps four intents and the original message wording. Attribution, source links, subset reproduction instructions and the license are included in [data/NOTICE.md](data/NOTICE.md) and [data/LICENSE.txt](data/LICENSE.txt).

The implementation applies pandas cleaning, Matplotlib/seaborn charts, a scikit-learn Pipeline, bag-of-words classification, logging and pytest. SQLite persists reply ratings, while cosine similarity supplies related-message examples. Development assistance is documented in [AI_Usage_Report.md](AI_Usage_Report.md).

Zendesk intelligent triage is an existing support-ticket classification solution that also supports attributes such as language and sentiment. SupportDesk focuses on four departments and customer self-service for this course project. [Zendesk intelligent triage](https://support.zendesk.com/hc/en-us/articles/4964463770650-About-intelligent-triage)
