from fastapi import FastAPI

from agentproof.api.routes.tickets import router as tickets_router
from agentproof.api.routes.ai import router as ai_router


app = FastAPI(
    title="AgentProof API",
    description="Backend API for the AgentProof AI support agent platform.",
    version="0.1.0",
)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "application": "AgentProof",
    }


app.include_router(tickets_router)
app.include_router(ai_router)