# AgentProof

**An explainable AI customer-support agent that answers from approved knowledge, investigates existing tickets through controlled tools, and escalates cases that need human attention.**

<p align="left">
  <a href="https://agentproof-demo-n13k.onrender.com/">Live application</a> ·
  <a href="https://adityakulkarniak.github.io/AgentProof/">Interactive case study</a> ·\n  <a href="https://adityakulkarniak.github.io/AgentProof/visualizations/">Interactive system visuals</a> ·
  <a href="https://github.com/adityakulkarniak/AgentProof">Source code</a>
</p>

> The interactive case study is published from `docs/` using GitHub Pages. It contains professional, code-based diagrams and interactive support-scenario walkthroughs. Real screen-recorded media and verified LangSmith trace evidence are intentionally marked as pending until captured from the running product.

## Product demo

**Live application:** https://agentproof-demo-n13k.onrender.com/

| Product area | Link |
|---|---|
| Dashboard | https://agentproof-demo-n13k.onrender.com/ |
| AI Playground | https://agentproof-demo-n13k.onrender.com/playground |
| Tickets | https://agentproof-demo-n13k.onrender.com/tickets-ui |
| Escalations | https://agentproof-demo-n13k.onrender.com/escalations-ui |
| API health | https://agentproof-demo-n13k.onrender.com/health |

The Render free-tier service may spin down after inactivity, so the first request can take longer to load.

## Real product walkthrough

The repository's interactive case study explains the problem, system boundaries, workflow, technology decisions, customer-support scenarios, evaluation interpretation, deployment and limitations:

**https://adityakulkarniak.github.io/AgentProof/**\n\nInteractive execution map: **https://adityakulkarniak.github.io/AgentProof/visualizations/**

A real demo GIF/video is a capture task, not an illustration task. No fabricated product recording or fake LangSmith screenshot is included. Add those assets after recording the deployed application and verifying a real trace.


## The independent product-building journey

AgentProof did not begin as a complete AI agent. I built it in layers, starting with a working backend and adding capabilities as the product needed them. The order below is the clearest way to understand that progression; in practice, some work overlapped and earlier parts were revisited when testing exposed gaps.

### 01 — Foundation: make the data and API dependable

I started with the application basics: FastAPI routes, PostgreSQL, a ticket model, SQLAlchemy services, Alembic migrations and backend tests. That gave the product a real place to store and retrieve support records before introducing AI.

**Why this mattered:** an assistant cannot reliably investigate a ticket if the application has no reliable source of ticket data.

### 02 — AI integration: bring in a local model

Next, I connected Ollama and Qwen to the API, added prompts and structured response schemas, and handled model errors. I then introduced LangChain's model interface while keeping the existing API contract working.

**Why this mattered:** I wanted model output to fit into a predictable application response, rather than letting an unstructured chat response become the product.

### 03 — Agent engineering: make the workflow explicit

I moved the support behavior into LangGraph, defined the state and workflow nodes, and added a controlled, read-only ticket lookup tool backed by PostgreSQL.

**Why this mattered:** the system needs to recognize when a ticket reference is present, use the tool only in that case, and format its response from the record actually returned.

### 04 — Knowledge intelligence: ground answers in approved content

I added a retrieval path using PostgreSQL with pgvector, so policy and support questions can be answered using relevant chunks from the approved knowledge base.

**Why this mattered:** support policy should come from documented source material, not from a model guessing based on its training. When the evidence is not there, the assistant should say so.

### 05 — Reliability: test failure paths and human handoff

I built functional evaluation cases and tests around retrieval, tools and application behavior. The completed functional evaluation run reported **20/20 cases passing**. I also added failure handling, structured logging and persisted escalation records for cases that need a person.

**Why this mattered:** a useful support product must handle unknown tickets, missing evidence and sensitive cases—not just the happy path. The LLM-judge relevance and groundedness scores are separate diagnostic measures, not the 20/20 functional result.

### 06 — Product delivery: make it usable

I added the dashboard, AI Playground, Tickets and Escalations pages, prepared the deployment configuration, documented the project and deployed the public application.

**Why this mattered:** I wanted someone to be able to try the product and understand what it does without first setting up the development environment.

### 07 — Product presentation: show the work honestly

I prepared this README, the interactive case study, architecture and workflow explanations, and the live product links. The real end-to-end screen recording and a verified LangSmith trace screenshot are still pending. I have left those as open evidence tasks rather than presenting mockups as real product captures.

**The point of this journey:** this is an independently built product, not a claim that every part was easy or that the work happened in a perfect straight line. The source code, tests, commits and deployed application are the evidence. Planned work and evidence that has not yet been captured are labelled as such.

**Explore:** [Interactive case study](https://adityakulkarniak.github.io/AgentProof/) · [Interactive system visuals](https://adityakulkarniak.github.io/AgentProof/visualizations/) · [Live application](https://agentproof-demo-n13k.onrender.com/)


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
7. Follow the repository's ingestion scripts and current source configuration to load approved knowledge documents.
8. Start the API with Uvicorn using the application import path documented by the project.

Example development server command:
```bash
uvicorn agentproof.main:app --reload
```

The exact database role, migration command and ingestion inputs depend on your local configuration. Review `alembic.ini`, `.env.example`, `src/agentproof/config.py` and the ingestion scripts before running. Never publish database passwords or API keys.

## Deployment architecture

The public application is deployed on Render:
- Public app: https://agentproof-demo-n13k.onrender.com/
- Interactive static case study: GitHub Pages from the repository's `docs/` directory (after Pages is enabled).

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

- `src/agentproof/` — application, API, AI workflow, retrieval, persistence and services
- `migrations/` — database migrations
- `tests/` — automated tests
- `data/` — project data and knowledge inputs
- `docs/architecture/` — source architecture diagrams
- `docs/index.html` — interactive product case study for GitHub Pages

## Links

- [Live application](https://agentproof-demo-n13k.onrender.com/)
- [Interactive case study](https://adityakulkarniak.github.io/AgentProof/)
- [GitHub repository](https://github.com/adityakulkarniak/AgentProof)
