import os

from dotenv import load_dotenv
from sqlalchemy import create_engine


def get_database_url():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("DATABASE_URL is not set")
    return url


def make_engine():
    load_dotenv()
    return create_engine(get_database_url(), connect_args={"connect_timeout": 3}, pool_pre_ping=True, hide_parameters=True)