from contextlib import asynccontextmanager
from fastapi import FastAPI
from sqlmodel import Session

from db import create_db_and_tables, engine, seed
from api import admin, internal, messages, users


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()
    with Session(engine) as session:
        seed(session)
    yield


app = FastAPI(lifespan=lifespan)

app.include_router(users.router, prefix="/users", tags=["users"])
app.include_router(messages.router, prefix="/messages", tags=["messages"])
app.include_router(admin.router, prefix="/admin", tags=["admin"])
app.include_router(internal.router, prefix="/internal", tags=["internal"])


@app.get("/health")
def health():
    return {"status": "ok"}
