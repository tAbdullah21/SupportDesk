# Dataset attribution

**Bitext Innovations, 2024.** Bitext Customer Support LLM Chatbot Training Dataset. The publisher lists CDLA-Sharing-1.0. The same license applies to the bundled data subset. Its text is included in LICENSE.txt in this directory.

[Dataset card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) · [Pinned source CSV](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv) · [Publisher's license](https://github.com/bitext/customer-support-llm-chatbot-training-dataset/blob/main/LICENSE.txt)

## Changes made for this project

From the 26,872-row release, the project selected four intents, preserved their source order, and kept only the instruction and intent fields in bitext_four_intents.csv. The file contains 3,986 rows before cleaning. No message text was rewritten in the packaged CSV. The queue titles in the application are project-defined display names.

To reproduce the subset with pandas using the original downloaded CSV as source.csv, run the following from the project folder.

```python
from pathlib import Path
import pandas as pd

source = pd.read_csv("source.csv")
intents = ["track_order", "get_refund", "payment_issue", "recover_password"]
selected = source.loc[source["intent"].isin(intents), ["instruction", "intent"]]
selected.to_csv(Path("data") / "bitext_four_intents.csv", index=False)
```

Bitext describes generating variants from linguistic seeds. Similar phrasing can occur on both sides of a random split. The dataset contains informal language, spelling errors, and occasional profanity. Use public or fictional messages in demos. Include this attribution and license with redistributed dataset files and identify subsequent changes.
