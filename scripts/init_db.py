from triageiq.db.connection import make_engine
from triageiq.db.models import Base


if __name__ == "__main__":
    engine = make_engine()
    Base.metadata.create_all(engine)
    print("tables:", ", ".join(Base.metadata.tables))