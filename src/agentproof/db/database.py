
from sqlalchemy import URL, create_engine
from sqlalchemy.orm import Session, sessionmaker

from agentproof.config import settings


database_url = URL.create(
    drivername="postgresql+psycopg",
    username=settings.db_user,
    password=settings.db_password.get_secret_value(),
    host=settings.db_host,
    port=settings.db_port,
    database=settings.db_name,
)

# Require SSL for remote databases, but not local PostgreSQL.
connect_args = (
    {"sslmode": "require"}
    if settings.db_host not in {"localhost", "127.0.0.1"}
    else {"sslmode": "disable"}
)

engine = create_engine(
    database_url,
    pool_pre_ping=True,
    connect_args=connect_args,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def get_db():
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
