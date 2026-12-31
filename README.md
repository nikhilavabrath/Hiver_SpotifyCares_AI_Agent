# AI Customer Support Agent

An LLM agent that reads a customer's message, works out what they need, drafts a reply based on how similar cases were answered before, and decides whether a human should take over. It always gives a reason for that decision.

Built on real @SpotifyCares conversations from the Kaggle "Customer Support on Twitter" dataset, as a take-home project for Hiver. It is not affiliated with Spotify.

**Stack:** Python · LLM APIs (Groq, Anthropic or Gemini) · BM25 retrieval · scikit-learn · pandas

## How it works

```mermaid
flowchart LR
    M[Customer message] --> C[Classify intent]
    C --> R[Find similar past replies with BM25]
    R --> D[Draft a grounded reply]
    D --> E{Escalation rules}
    E -->|safe| A[Suggest the reply]
    E -->|risky or unclear| H[Send to a human, with the reason]
```

The escalation step uses plain rules instead of an LLM, so every decision can be explained. Billing issues, legal or fraud words, low confidence and weak matches always go to a human.

## Results

Tested on 40 messages sampled from 171 that I labelled by hand.

| System | Intent accuracy | Escalation F1 | Wrongly auto-handled | Reply quality (1 to 5) |
|---|---|---|---|---|
| **LLM agent** | **70%** | **0.52** | **20%** | **4.93** |
| TF-IDF nearest-neighbour baseline | 40% | 0.00 | 40% | 4.60 |
| Always-the-same-answer baseline | 0% | 0.00 | 40% | 1.87 |

Reply quality was scored by an LLM judge on 15 replies per system. I checked that judge against my own blind scores on 26 replies: Pearson r = 0.91, always within one point.

**Limits:** 40 messages is a small sample, because free API limits blocked a full run. The agent still missed half of the cases that needed a human. The [report](reports/REPORT.md) covers the failures, and the [decision log](reports/DECISION_LOG.md) explains the design choices.

## Run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here     # free key: https://console.groq.com/keys

# try one message
python3 src/pipeline.py "my spotify keeps crashing on my phone"

# run the full evaluation
python3 eval/run_eval.py --golden data/golden_eval/golden_labeled.csv
```

Without an API key it runs in mock mode with simple keyword rules. That only tests that the code works; those numbers are not real results.

## Project structure

```
src/       pipeline, retrieval, LLM client, escalation rules
eval/      baselines, metrics, evaluation run, judge check
data/      processed conversations and the hand-labelled test set
reports/   report and decision log
golden_labeling_tool.html   browser tool I used to label messages
```
