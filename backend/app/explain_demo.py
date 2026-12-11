"""Local Week 1 demo. Run only the explanation routes."""

from fastapi import FastAPI

from app.generation.routes import router

app = FastAPI(title="Grounded Medical: Week 1 explanation demo")
app.include_router(router)
