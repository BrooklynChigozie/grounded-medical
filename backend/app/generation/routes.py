from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.generation.explainer import (
    MAX_REPORT_CHARS,
    Explanation,
    ExplanationError,
    explain_report,
)


class PrivateValidationRoute(APIRoute):
    """Do not echo invalid report bodies or field values back to callers."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handle = super().get_route_handler()

        async def safe_handle(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError:
                raise HTTPException(
                    status_code=422,
                    detail=f"Send a JSON object with nonblank text (up to {MAX_REPORT_CHARS} characters).",
                ) from None

        return safe_handle


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Annotated[
        str,
        StringConstraints(strict=True, min_length=1, max_length=MAX_REPORT_CHARS),
    ]


router = APIRouter(route_class=PrivateValidationRoute)


@router.post("/explain", response_model=Explanation)
async def explain(request: ExplainRequest) -> Explanation:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Report text must not be blank.")
    try:
        return await explain_report(text)
    except ExplanationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
