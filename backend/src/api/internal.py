from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select
from pydantic import BaseModel
from datetime import datetime

from db import get_session, Classification, Message, User

router = APIRouter()

class CallbackBody(BaseModel):
    task_id: str
    label: str | None
    score: float | None
    extracted_text: str | None = None

@router.post("/callback")
def callback(data: CallbackBody, db: Session = Depends(get_session), ):
    classification = db.exec(select(Classification).where(Classification.task_id == data.task_id)).first()
    if classification is None:
        raise HTTPException(status_code=404, detail="Classification not found")
    
    if data.label is None:
        classification.status = "failed"
    else:
        classification.status = "completed"

    if data.extracted_text is not None:
        classification.message.body = data.extracted_text


    classification.label = data.label
    classification.score = data.score
    classification.extracted_text = data.extracted_text
    classification.updated_at = datetime.now()

    db.commit()
    return {"ok": True}

