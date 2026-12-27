from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

router = APIRouter(tags=["Frontend"])
templates = Jinja2Templates(directory="src/agentproof/templates")


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request, name="dashboard.html", context={"active_page": "dashboard"}
    )


@router.get("/playground", response_class=HTMLResponse, include_in_schema=False)
def playground(request: Request):
    return templates.TemplateResponse(
        request=request, name="playground.html", context={"active_page": "playground"}
    )


@router.get("/tickets-ui", response_class=HTMLResponse, include_in_schema=False)
def tickets_page(request: Request):
    return templates.TemplateResponse(
        request=request, name="tickets.html", context={"active_page": "tickets"}
    )


@router.get("/escalations-ui", response_class=HTMLResponse, include_in_schema=False)
def escalations_page(request: Request):
    return templates.TemplateResponse(
        request=request, name="escalations.html", context={"active_page": "escalations"}
    )
