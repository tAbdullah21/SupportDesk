# SupportDesk AI Usage Report

ARTI303 · Programming for Artificial Intelligence

## Tools and assistance

ChatGPT assisted with the implementation guidance, debugging, customer workflows, documentation, and final packaging. Codex inspected the source, executed tests and checked the reported examples and metrics.

Claude assisted with logging, charts, evaluation metrics, tests and README revisions, as reported by the team member who supplied those changes. Claude also drafted the 40 labelled messages in `data/fresh_messages.csv`. They were excluded from model fitting and used during development to compare stop-word settings.

The application runs a local scikit-learn classifier. It requires no ChatGPT or Claude API connection.

## Selected prompt log

The following prompts are summarized from the project conversation.

| Request | Assistance | Verification or correction |
| --- | --- | --- |
| Build a customer-service project using course concepts. | Project structure, implementation guidance and documentation. | Inspected the modules and traced the required data-processing workflow. |
| Make the app work mainly from the customer's point of view. | Customer help, order matching and request follow-up. | Automated Streamlit tests check customer questions, item selection, refund requests and support replies. |
| Add a button to rate whether the reply met expectations. | Yes/No feedback and local storage. | Tests check stored votes, vote updates and summary counts. |
| Explain how Python cleans and processes the messages. | Workflow explanation and a worked cleaning example. | Checked `normalize()` and `prepare()` against the CSV and confirmed 3,986 input rows become 3,627 usable messages. |
| Verify the claimed 99% accuracy. | Evaluation review and clearer reporting. | Reproduced 725/726 on the Bitext split and 27/40 on the additional set. Described the wording overlap and small evaluation size. |
| Add examples of how the app handles messages. | Customer scenarios and explanation of routing decisions. | Checked the classifier, item-matching logic, fictional order records and tests. |
| Prepare the final project ZIP for GitHub. | README cleanup, archive checks and launcher 

## Verification and corrections

The final package was checked with Python 3.12 and the dependency versions in `requirements.txt`. All 38 tests passed, including 22 subtests. The suite covers processing, evaluation helpers, invalid inputs, routing, feedback storage and customer-interface behavior.

The reported 99.9% accuracy applies to the held-out Bitext split. The additional 40 messages produced 67.5% accuracy and a macro F1 of 0.675. The documentation explains that similar wording can appear across the Bitext split and that the additional set was used during development.

Routing checks withhold uncertain and mixed-topic messages for review. On the 40-message set, they withhold nine incorrect predictions, but four wrong suggestions remain. These limitations are documented alongside the results.

The launcher now selects the project directory before creating its environment and invoking pip, avoiding an inherited working-directory problem. Runtime databases, logs, environments and caches are excluded from the submitted archive.

## Independent group work

The group selected the customer-service use case, requested a customer-focused interface and supplied screenshots from the running application. A team member supplied project revisions and reported testing them. Individual implementation ownership cannot be established from the available conversation alone. Each member's actual implementation and verification contributions should be recorded accurately in the separately submitted project report.
