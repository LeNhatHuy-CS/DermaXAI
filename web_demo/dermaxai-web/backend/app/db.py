from datetime import datetime, timezone

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from . import config

config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
_is_sqlite = config.DATABASE_URL.startswith("sqlite")
# timeout: SQLite chỉ cho một người ghi mỗi lúc; một lượt chạy AI giữ quyền ghi tới vài giây trên CPU nên phải chờ đủ lâu.
engine = create_engine(config.DATABASE_URL,
                       connect_args={"check_same_thread": False, "timeout": 30} if _is_sqlite else {})

if _is_sqlite:
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_connection, _record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from . import models  # noqa: F401  (đăng ký bảng)
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns():
    """create_all không thêm cột vào bảng đã có: CSDL cũ được bổ sung cột mới (giá trị mặc định NULL / 0)."""
    from sqlalchemy import inspect, text
    inspector = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            have = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in have:
                    continue
                kind = column.type.compile(dialect=engine.dialect)
                default = " DEFAULT 0" if kind.upper().startswith(("INTEGER", "BOOLEAN")) else ""
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {kind}{default}'))
