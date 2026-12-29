import os
import secrets

from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer = HTTPBearer(auto_error=False)


def load_approver_tokens():
    load_dotenv()
    tokens = {}
    for pair in os.environ.get("APPROVER_TOKENS", "").split(","):
        name, _, token = pair.strip().partition(":")
        if name and token:
            tokens[name] = token
    return tokens


def get_approver(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    tokens = load_approver_tokens()
    if not tokens:
        raise HTTPException(status_code=503, detail="approval is not configured")
    if credentials:
        for name, token in tokens.items():
            if secrets.compare_digest(credentials.credentials.encode(), token.encode()):
                return name
    raise HTTPException(status_code=401, detail="missing or invalid token", headers={"WWW-Authenticate": "Bearer"})