from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select
from datetime import datetime
from db import get_session, Classification, Message
import services.classification as svc

router = APIRouter()

@router.post("/messages/{message_id}/classify")
def admin_classification(message_id: int, db: Session = Depends(get_session)):
    message = db.exec(select(Message).where(Message.id == message_id)).first()
    if message is None:
        raise HTTPException(status_code=404, detail="Message not found")

    result = svc.classify_sync(message.body)

    classification = db.exec(
        select(Classification).where(Classification.message_id == message_id)
    ).first()
    if classification is None:
        classification = Classification(message_id=message.id)
        db.add(classification)

    classification.label = result["label"]
    classification.score = result["score"]
    classification.status = "completed"
    classification.updated_at = datetime.now()

    db.commit()

    return {
        "message_id": message_id,
        "label": classification.label,
        "score": classification.score,
        "status": classification.status,
    }