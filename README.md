# Module 5 — Fault-Tolerant LLM Orchestrator

## Overview

Module 5 provides a fault-tolerant LLM orchestration and structured extraction system.

It processes incoming requests using deterministic routing and LLM fallback, validates structured responses, handles provider failures, and sends unsuccessful requests to a manual-review queue.

## Core Features

1. Deterministic-first request routing.
2. Prompt-injection detection.
3. PII redaction before logging.
4. LLM fallback for supported requests.
5. Structured extraction using Pydantic v2.
6. Automatic validation repair with exactly one retry.
7. Primary and secondary LLM provider failover.
8. Rate-limit handling with retry delays.
9. Manual-review dead-letter queue.
10. Golden dataset evaluation.
11. Automated pytest testing.
12. GitHub Actions CI workflow.

## Technology Stack

- Python 3.13
- Pydantic v2
- OpenAI SDK
- Groq SDK
- Google GenAI SDK
- pytest
- python-dotenv
- GitHub Actions

## Project Structure

```text
m5_llm_orchestrator/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── router.py
│   ├── extractor.py
│   ├── providers.py
│   └── orchestrator.py
│
├── tests/
│   ├── __init__.py
│   └── test_orchestrator.py
│
├── fixtures/
│   └── golden_cases.json
│
├── reports/
│   └── eval_report.json
│
├── .env.example
├── .gitignore
├── requirements.txt
├── eval.py
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/akilradheswar/m5-llm-orchestrator.git
cd m5-llm-orchestrator
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Copy `.env.example` to `.env` and configure your provider credentials locally.

Never commit `.env` or expose API keys.

## Running the Project

Run the automated test suite:

```bash
python -m pytest -v
```

Run the offline evaluation:

```bash
python eval.py
```

## Evaluation

The project uses 50 golden test cases covering:

- Clean inputs
- Ambiguous inputs
- Adversarial inputs
- Unanswerable inputs

The offline evaluation measures:

- Classification accuracy
- Structured schema validity
- Ungrounded output rate
- P95 processing latency
- Estimated API cost

Configured thresholds:

| Metric | Threshold |
|---|---:|
| Accuracy | >= 85% |
| Schema validity | >= 98% |
| Estimated cost | <= $1 |

Note: The current evaluation is an offline deterministic baseline. Its results should not be interpreted as live LLM performance.

## CI/CD

GitHub Actions automatically:

1. Installs Python dependencies.
2. Runs offline pytest tests.
3. Executes the evaluation script.
4. Uploads the evaluation report as an artifact.

## Architecture

```text
Incoming Request
       |
       v
Deterministic Router
       |
       v
Safety Checks
       |
       v
LLM Fallback
       |
       v
Primary Provider
       |
       | Failure
       v
Secondary Provider
       |
       v
Structured Extraction
       |
       v
Pydantic Validation
       |
       | Invalid
       v
One Repair Retry
       |
       v
Final Result
       |
       | Processing Failure
       v
Manual Review Queue
```

## Module Responsibility

Module 5 owns LLM orchestration, provider failover, structured extraction, validation repair, and manual-review handling.

The routing module or its consumer is responsible for its own routing decisions and integration with this module through an agreed interface.

## Future Improvements

- Add a persistent dead-letter queue.
- Add asynchronous message processing.
- Add per-slice evaluation metrics.
- Add token-based cost estimation.
- Add integration tests with the consuming module.
- Expose an API or queue interface if required by the agreed integration contract.

## Author

Module 5 — Akil