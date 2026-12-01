from sqlmodel import Session, SQLModel, create_engine
from config import DB_URL

from db.models import User

connect_args = {"check_same_thread": False} if "sqlite" in DB_URL else {}
engine = create_engine(DB_URL, connect_args=connect_args)


def create_db_and_tables():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session


def seed(session: Session):
    if session.get(User, 1):
        return
    # Passwords do not matter in this scenario.
    # More users can be added to test with more data.
    users = [
        User(username="alice", email="alice@example.com", password_hash="hashed_alice"),
        User(username="bob", email="bob@example.com", password_hash="hashed_bob"),
    ]
    for u in users:
        session.add(u)
    session.commit()
