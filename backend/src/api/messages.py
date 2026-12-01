import base64
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlmodel import Session, select

from db import get_session, Classification, Message
from services import (
    create_message_from_image,
    create_message_with_classification,
)

router = APIRouter()


class MessageCreate(BaseModel):
    subject: str
    body: str
    user_id: int
    classify: bool = True
    label: Optional[str] = None
    score: Optional[float] = None


def _with_status(m: Message, clf: Classification | None) -> dict:
    return {
        "id": m.id,
        "subject": m.subject,
        "body": m.body,
        "user_id": m.user_id,
        "created_at": m.created_at.isoformat(),
        "status": clf.status if clf else None,
        "label": clf.label if clf else None,
        "score": clf.score if clf else None,
        "task_id": clf.task_id if clf else None,
        "extracted_text": clf.extracted_text if clf else None,
    }


@router.post("", status_code=201)
def create_message(body: MessageCreate, session: Session = Depends(get_session)):
    return create_message_with_classification(
        body.subject,
        body.body,
        body.user_id,
        session,
        classify=body.classify,
        label=body.label,
        score=body.score,
    )


@router.post("/from-image", status_code=201)
async def create_message_image(
    subject: str = Form(...),
    user_id: int = Form(...),
    image: UploadFile = File(...),
    session: Session = Depends(get_session),
):
    image_bytes = await image.read()
    image_b64 = base64.b64encode(image_bytes).decode()
    return create_message_from_image(subject, image_b64, user_id, session)


@router.get("")
def list_messages(session: Session = Depends(get_session)):
    messages = session.exec(select(Message)).all()
    result = []
    for m in messages:
        clf = session.exec(
            select(Classification).where(Classification.message_id == m.id)
        ).first()
        result.append(_with_status(m, clf))
    return result


@router.get("/spam")
def list_spam(session: Session = Depends(get_session)):
    rows = session.exec(
        select(Message, Classification)
        .join(Classification, Classification.message_id == Message.id)
        .where(Classification.label == "spam")
    ).all()
    return [_with_status(m, c) for m, c in rows]


@router.get("/ham")
def list_ham(session: Session = Depends(get_session)):
    rows = session.exec(
        select(Message, Classification)
        .join(Classification, Classification.message_id == Message.id)
        .where(Classification.label == "ham")
    ).all()
    return [_with_status(m, c) for m, c in rows]


@router.get("/{message_id}")
def get_message(message_id: int, session: Session = Depends(get_session)):
    message = session.get(Message, message_id)
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")
    clf = session.exec(
        select(Classification).where(Classification.message_id == message_id)
    ).first()
    return _with_status(message, clf)


@router.delete("/{message_id}")
def delete_message(message_id: int, session: Session = Depends(get_session)):
    message = session.get(Message, message_id)
    if not message:
        raise HTTPException(status_code=404, detail="Message not found")
    clf = session.exec(
        select(Classification).where(Classification.message_id == message_id)
    ).first()
    if clf:
        session.delete(clf)
    session.delete(message)
    session.commit()
    return {"ok": True}
