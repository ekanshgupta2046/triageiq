from triageiq.db.checkpointer import open_checkpointer
from triageiq.db.connection import get_database_url, make_engine
from triageiq.db.models import Base


if __name__ == "__main__":
    engine = make_engine()
    Base.metadata.create_all(engine)
    print("tables:", ", ".join(Base.metadata.tables))

    with open_checkpointer(get_database_url()) as checkpointer:
        checkpointer.setup()
    print("checkpoint tables ready")