from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select
from pydantic import BaseModel

from db import get_session, Classification, Message, User

router = APIRouter()


@router.get("")
def list_users(session: Session = Depends(get_session)):
    users = session.exec(select(User)).all()
    return [{"id": u.id, "username": u.username} for u in users]


class GetUserByUsernameResponse(BaseModel):
    id: int
    username: str
    email: str

@router.get("/by-username/{username}", response_model=GetUserByUsernameResponse)
def get_user_by_username(username: str, db: Session = Depends(get_session)):
    user = db.exec(select(User).where(User.username == username)).first()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.get("/{user_id}")
def get_user(user_id: int, session: Session = Depends(get_session)):
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {"id": user.id, "username": user.username, "email": user.email}


@router.get("/{user_id}/messages")
def get_user_messages(user_id: int, session: Session = Depends(get_session)):
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    messages = session.exec(select(Message).where(Message.user_id == user_id)).all()
    result = []
    for m in messages:
        clf = session.exec(
            select(Classification).where(Classification.message_id == m.id)
        ).first()
        result.append(
            {
                "id": m.id,
                "subject": m.subject,
                "body": m.body,
                "user_id": m.user_id,
                "username": user.username,
                "status": clf.status if clf else None,
                "label": clf.label if clf else None,
            }
        )
    return result
