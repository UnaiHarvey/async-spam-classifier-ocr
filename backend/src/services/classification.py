from typing import Optional
from sqlmodel import Session, select

from db import Message, Classification
from .inference_client import (
    enqueue_classification,
    enqueue_image_classification,
    classify_sync,
)


def create_message_with_classification(
    subject: str,
    body: str,
    user_id: int,
    session: Session,
    classify: bool = True,
    label: Optional[str] = None,
    score: Optional[float] = None,
) -> dict:
    message = Message(subject=subject, body=body, user_id=user_id)
    session.add(message)
    session.flush()

    if classify:
        task_id = enqueue_classification(body)
        classification = Classification(
            message_id=message.id, task_id=task_id, status="pending"
        )
    else:
        classification = Classification(
            message_id=message.id,
            task_id=None,
            label=label,
            score=score,
            status="completed",
        )
        task_id = None

    session.add(classification)
    session.commit()
    session.refresh(message)

    return {
        "id": message.id,
        "subject": message.subject,
        "task_id": task_id,
        "status": classification.status,
        "label": classification.label,
        "score": classification.score,
    }


def create_message_from_image(
    subject: str,
    image_b64: str,
    user_id: int,
    session: Session,
) -> dict:
    message = Message(subject=subject, body="", user_id=user_id)
    session.add(message)
    session.flush()

    task_id = enqueue_image_classification(image_b64)
    classification = Classification(
        message_id=message.id, task_id=task_id, status="pending"
    )
    session.add(classification)
    session.commit()
    session.refresh(message)

    return {
        "id": message.id,
        "subject": message.subject,
        "task_id": task_id,
        "status": "pending",
    }


def classify_message_sync(message_id: int, session: Session):
    message = session.get(Message, message_id)
    if not message:
        return None

    result = classify_sync(message.body)

    classification = session.exec(
        select(Classification).where(Classification.message_id == message_id)
    ).first()
    if classification:
        classification.label = result["label"]
        classification.score = result["score"]
        classification.status = "completed"
        session.add(classification)
        session.commit()

    return {
        "message_id": message_id,
        "label": result["label"],
        "score": result["score"],
        "status": "completed",
    }
