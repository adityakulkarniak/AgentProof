# AgentProof

**An explainable AI customer-support agent that answers from approved knowledge, investigates existing tickets through controlled tools, and escalates cases that need human attention.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1C3C3C)
![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1?logo=postgresql&logoColor=white)

<p align="center">
  <a href="https://agentproof-demo-n13k.onrender.com/"><strong>Open live demo</strong></a> ·
  <a href="https://adityakulkarniak.github.io/AgentProof/"><strong>Explore case study</strong></a> ·
  <a href="https://adityakulkarniak.github.io/AgentProof/visualizations/"><strong>View system visuals</strong></a>
</p>

AgentProof is an independently built AI customer-support application. It combines knowledge-grounded responses, controlled ticket investigation and persisted human escalation in an explicit agent workflow.

The live demo is hosted on Render's free tier and may take a short time to wake after inactivity.

## Explore the product

| Entry point | What to look at |
|---|---|
| [Dashboard](https://agentproof-demo-n13k.onrender.com/) | Support workspace overview |
| [AI Playground](https://agentproof-demo-n13k.onrender.com/playground) | Try customer-support conversations |
| [Tickets](https://agentproof-demo-n13k.onrender.com/tickets-ui) | Browse ticket records |
| [Escalations](https://agentproof-demo-n13k.onrender.com/escalations-ui) | Review persisted human-support cases |
| [API documentation](https://agentproof-demo-n13k.onrender.com/docs) | Explore the FastAPI endpoints |
| [Health check](https://agentproof-demo-n13k.onrender.com/health) | Check application availability |
| [Interactive case study](https://adityakulkarniak.github.io/AgentProof/) | Understand the problem, architecture and product decisions |
| [Interactive system visuals](https://adityakulkarniak.github.io/AgentProof/visualizations/) | Explore the workflow and system components |

## Engineering journey

AgentProof was built incrementally, with each layer addressing a practical requirement of the support workflow.

| Area | Engineering work | Product outcome |
|---|---|---|
| Backend foundation | FastAPI, PostgreSQL, SQLAlchemy and Alembic | A persistent ticket API and versioned database schema |
| AI integration | Ollama, Qwen and LangChain | Structured model responses through the application API |
| Agent workflow | LangGraph and a controlled, read-only ticket tool | Explicit workflow routing and verified ticket lookups |
| Knowledge retrieval | RAG with PostgreSQL and pgvector | Support answers grounded in approved knowledge |
| Reliability | Functional evaluation, failure handling and human escalation | Defined support scenarios tested; 20/20 functional evaluation cases passed |
| Product delivery | Web interface, deployment and technical documentation | A public application that can be explored and tested |

The implementation details, architecture, design decisions and interactive support scenarios are covered in the [interactive case study](https://adityakulkarniak.github.io/AgentProof/). The repository and its tests provide the implementation evidence; the case study distinguishes completed functionality from evidence and improvements still pending.


## Problem

Customer-support teams repeatedly answer policy questions, investigate ticket status, and decide which cases need human attention. A generic LLM can produce fluent but unsupported answers; a rule-only system struggles with varied natural-language requests; and unrestricted tools create unnecessary operational risk.

## Solution

AgentProof combines:
- Intent classification for incoming support requests.
- Retrieval-augmented generation (RAG) over approved support knowledge.
- Controlled, read-only ticket investigation.
- Explicit LangGraph workflow stages and conditional routing.
- Persisted human-support escalations.
- Structured request logging and configurable LangSmith integration.
- A functional evaluation suite for defined support scenarios.

The system is designed not to invent customer data, unsupported policy details, or actions it has not verified.

## Architecture

```mermaid
flowchart TD
    C[Customer UI] --> API[FastAPI routes and services]
    API --> G[LangGraph support workflow]
    G --> CL[Classify request]
    CL --> T{Ticket reference?}
    T -->|Yes| TT[Controlled ticket lookup]
    T -->|No| R[RAG retrieval when knowledge is needed]
    TT --> F[Format grounded response]
    R --> F
    F --> E{Human support required?}
    E -->|Yes| H[Persist escalation]
    E -->|No| A[Return response]
    H --> A
    DB[(PostgreSQL + pgvector)] <--> TT
    DB <--> R
    L[Ollama / Qwen model] <--> G
```

The committed LangGraph source diagram is available at [docs/architecture/agentproof-support-graph.mmd](docs/architecture/agentproof-support-graph.mmd). The diagram above is a high-level product view; the interactive case study provides the explanatory version.

## Agent workflow

1. Receive the customer message and classify its intent.
2. Detect whether the request includes an existing ticket reference.
3. Retrieve approved knowledge for policy or support questions.
4. Invoke the controlled ticket lookup only when a ticket reference is present.
5. Compose a response from available evidence and verified ticket data.
6. Persist an escalation when the request requires human support.

The workflow is conditional: a request without a ticket reference does not trigger ticket investigation.

## Features

- **Knowledge-grounded answers:** retrieve relevant approved knowledge chunks rather than relying only on model pretraining.
- **Ticket investigation:** retrieve existing ticket information through a bounded application tool.
- **Safe not-found handling:** avoid fabricating ticket records when a reference does not exist.
- **Human escalation:** store cases that need human attention.
- **Web interface:** dashboard, AI Playground, Tickets and Escalations pages.
- **Observability foundations:** structured logs, request context and optional LangSmith tracing.
- **Evaluation:** functional cases plus separate diagnostic LLM-judge metrics.

See the live [Dashboard](https://agentproof-demo-n13k.onrender.com/), [Playground](https://agentproof-demo-n13k.onrender.com/playground), [Tickets](https://agentproof-demo-n13k.onrender.com/tickets-ui) and [Escalations](https://agentproof-demo-n13k.onrender.com/escalations-ui).

## Technology stack — and why

| Technology | Responsibility | Why it is used |
|---|---|---|
| Python + FastAPI | API and application services | Typed HTTP contracts and a clear service boundary |
| PostgreSQL | Operational persistence | Reliable relational storage for tickets and escalations |
| pgvector | Vector retrieval | Similarity search alongside application data |
| SQLAlchemy + Alembic | Data access and migrations | Explicit models and versioned schema changes |
| LangChain | Model integration | Model abstraction and prompt composition |
| LangGraph | Agent workflow | Explicit state, named nodes and conditional paths |
| Ollama + Qwen | Local model inference | Local development without a paid hosted model API |
| Jinja2 + HTML/CSS/JavaScript | Web interface | Lightweight server-rendered UI |
| Pytest | Verification | Repeatable tests for defined application behavior |

### Why RAG?

Support policies and product documentation are external sources of truth that can change. RAG retrieves relevant approved content at request time, giving the response an evidence base. It reduces reliance on model pretraining alone; it does not guarantee correctness if the knowledge base is incomplete or retrieval misses relevant content.

### Why LangGraph?

The support process has explicit branches: ticket lookup is conditional, knowledge retrieval is relevant to policy questions, and escalation is a distinct outcome. A state graph makes those paths easier to inspect and test than one large prompt or an unconstrained agent loop.

### Alternatives and trade-offs

- **Rules only:** predictable for narrow flows, but brittle for varied natural-language requests.
- **LLM only:** flexible, but can produce unsupported policy claims and has no inherent access to current ticket records.
- **Single linear chain:** simpler, but less expressive for conditional ticket investigation and escalation.
- **Unrestricted agent tools:** flexible, but not an appropriate default for sensitive support operations. AgentProof uses bounded application capabilities.

## Example customer interactions

These are illustrative interaction patterns. Exact responses depend on the current knowledge base and database state.

| Customer request | Expected behavior |
|---|---|
| “How long does an approved refund take?” | Retrieve the documented refund policy and answer from its evidence |
| “Check ticket 3 for me.” | Use the controlled ticket lookup and report returned fields |
| “Can I get an exception not documented in the policy?” | Avoid inventing an exception; explain evidence is insufficient and route appropriately |
| “Please check ticket 999999.” | Report not found rather than fabricate a ticket |
| “I need help with an account-security issue.” | Identify the need for human review and create/route an escalation according to the implemented workflow |

## Observability

The repository includes structured logging, request context middleware and configurable LangSmith integration. LangSmith is optional and disabled unless configured.

Configuration names in `.env.example`:
- `LANGSMITH_ENABLED`
- `LANGSMITH_API_KEY`
- `LANGSMITH_ENDPOINT`
- `LANGSMITH_PROJECT`

**Trace screenshot status:** pending verification of a genuine trace in the intended LangSmith project. Do not interpret the presence of configuration code as proof that a successful trace has been captured.

## Evaluation results

**Functional evaluation: 20/20 cases passed** in the completed functional evaluation run.

This pass result is separate from the LLM-judge relevance and groundedness scores. Judge scores are diagnostic signals for answer quality; they are not the functional pass count and are not claimed to be perfect 5/5 scores.

A passing defined suite demonstrates behavior on those cases, not correctness for every possible customer request. New policies and edge cases still need evaluation.

## Local installation and configuration

### Prerequisites

- Python 3.12
- PostgreSQL configured for the project's pgvector usage
- Ollama installed and running
- Git

### Setup outline

1. Clone this repository:
   ```bash
   git clone https://github.com/adityakulkarniak/AgentProof.git
   cd AgentProof
   ```
2. Create and activate a Python virtual environment.
3. Install project dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a local `.env` using `.env.example` as the template. Set your local PostgreSQL credentials; do not commit this file.
5. Create the PostgreSQL database and apply the repository's Alembic migrations.
6. Start Ollama and pull the model configured in your local environment.
7. Apply the database migrations:
   ```bash
   alembic upgrade head
   ```
8. Start Ollama and pull the chat and embedding models configured for your environment.
9. Ingest the included knowledge-base documents:
   ```bash
   # macOS / Linux
   PYTHONPATH=src python scripts/ingest_knowledge.py

   # Windows PowerShell
   $env:PYTHONPATH = "src"
   python scripts/ingest_knowledge.py
   ```
10. Start the application:
   ```bash
   # macOS / Linux
   PYTHONPATH=src python -m uvicorn agentproof.main:app --reload

   # Windows PowerShell
   $env:PYTHONPATH = "src"
   python -m uvicorn agentproof.main:app --reload
   ```

Then open http://127.0.0.1:8000. Review `alembic.ini`, `.env.example` and `src/agentproof/config.py` when adapting the setup to your environment. Never commit database passwords or API keys.

## Deployment architecture

The public application is deployed on Render. The interactive static case study is published through GitHub Pages from the repository's `docs/` directory.

The static case study is separate from the FastAPI runtime. GitHub Pages serves HTML/CSS/JavaScript; the live product remains hosted by Render.

## Limitations

- RAG quality depends on source quality, ingestion and retrieval.
- Local model latency and output quality depend on available compute and model behavior.
- LLM-judge metrics are diagnostic and should not be conflated with functional test results.
- LangSmith trace evidence and a real screen-recorded demo remain to be captured and verified.
- The Render free-tier service may have cold starts.

## Roadmap

- Record a real end-to-end product walkthrough and create an optimized demo GIF.
- Capture real product screenshots for dashboard, playground, ticket lookup and escalation.
- Add a verified LangSmith trace screenshot after a successful traced run.
- Continue expanding support edge-case evaluation.
- Improve operational reliability and deployment monitoring.

## Repository structure

| Path | Purpose |
|---|---|
| `src/agentproof/api/` | HTTP routes and web pages |
| `src/agentproof/agents/` | LangGraph support workflow |
| `src/agentproof/ai/` | Model clients, prompts and classification |
| `src/agentproof/rag/` and `retrieval/` | Knowledge retrieval and grounded response logic |
| `src/agentproof/db/` and `services/` | Persistence and application services |
| `src/agentproof/evaluation/` | Functional evaluation and quality diagnostics |
| `src/agentproof/observability/` | Structured logging and optional tracing |
| `migrations/` | Versioned database schema |
| `tests/` | Unit, integration and API tests |
| `data/knowledge_base/` | Approved support knowledge used by the demo |
| `scripts/` | Knowledge ingestion and evaluation utilities |
| `docs/` | Interactive case study, system visuals and architecture sources |

