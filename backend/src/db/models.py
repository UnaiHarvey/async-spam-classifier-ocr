from sqlmodel import SQLModel, Field, Relationship
from datetime import datetime

class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True, index=True)
    username: str = Field(unique=True, index=True, max_length=255)
    email: str = Field(unique=True, max_length=255)
    password_hash: str = Field(max_length=255)

    messages: list["Message"] = Relationship(back_populates="user")

class Message(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True, index=True)
    subject: str = Field(max_length=255)
    body: str = Field(default="")
    user_id: int = Field(foreign_key="user.id")
    created_at: datetime = Field(default_factory=datetime.now)

    user: "User" = Relationship(back_populates="messages")
    classification: "Classification" = Relationship(back_populates="message")

class Classification(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True, index=True)
    message_id: int = Field(foreign_key="message.id", unique=True)
    task_id: str | None = Field(default=None)
    label: str | None = Field(default=None)
    score: float | None = Field(default=None)
    status: str = Field(default="pending")
    extracted_text: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)

    message: "Message" = Relationship(back_populates="classification")