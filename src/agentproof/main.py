from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from agentproof.api.routes.pages import router as pages_router
from agentproof.config import settings
from agentproof.observability.logging import configure_logging
from agentproof.observability.langsmith import configure_langsmith
from agentproof.observability.middleware import RequestContextMiddleware
from agentproof.api.routes.escalations import router as escalations_router

# Configure logging and tracing before importing API routes.
configure_logging()
configure_langsmith(settings)


from agentproof.api.routes.tickets import router as tickets_router
from agentproof.api.routes.ai import router as ai_router


app = FastAPI(
    title="AgentProof API",
    description="Backend API for the AgentProof AI support agent platform.",
    version="0.1.0",
)

app.mount(
    "/static",
    StaticFiles(directory="src/agentproof/static"),
    name="static",
)

app.include_router(pages_router)

app.add_middleware(RequestContextMiddleware)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "application": "AgentProof",
    }


app.include_router(tickets_router)
app.include_router(ai_router)
app.include_router(escalations_router)