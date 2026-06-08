from datetime import datetime, timedelta, timezone

import jwt
from settings import JWT_SECRET

# Hard-coded for development — replace with a real database and hashed passwords before production
USERS = {
    "admin":  {"password": "admin123", "role": "admin"},
    "user1":  {"password": "user123",  "role": "user"},
    "guest1": {"password": "guest123", "role": "guest"},
}

# Hierarchical access: each role inherits visibility of all lower roles.
# This list is passed as a Milvus filter so users only see permitted document chunks.
ROLE_PERMISSIONS = {
    "admin":  ["admin", "user", "guest", "public"],
    "user":   ["user", "guest", "public"],
    "guest":  ["guest", "public"],
    "public": ["public"],
}


def authenticate(username: str, password: str) -> dict | None:
    user = USERS.get(username)
    if user and user["password"] == password:
        return {"username": username, "role": user["role"]}
    return None


def create_token(username: str, role: str) -> str:
    payload = {
        "username": username,
        "role":     role,
        "exp":      datetime.now(tz=timezone.utc) + timedelta(hours=24),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def verify_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None


def get_accessible_roles(role: str) -> list[str]:
    return ROLE_PERMISSIONS.get(role, ["public"])
