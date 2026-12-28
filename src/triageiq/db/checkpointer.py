from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy.engine import make_url


@contextmanager
def open_checkpointer(url):
    plain_url = make_url(url).set(drivername="postgresql").update_query_dict({"connect_timeout": "3"})
    with PostgresSaver.from_conn_string(plain_url.render_as_string(hide_password=False)) as checkpointer:
        yield checkpointer