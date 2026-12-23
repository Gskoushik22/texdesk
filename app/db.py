import os

from sqlmodel import Session, SQLModel, create_engine

DATABASE_URL = os.getenv("TEXDESK_DB", "sqlite:///texdesk.db")
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)


def init_db(eng=None) -> None:
    from . import models  # noqa: F401  (register tables)

    SQLModel.metadata.create_all(eng or engine)


def get_session():
    with Session(engine) as session:
        yield session
