"""
auth.py — Authentication and JWT handling
"""

import hashlib
import hmac
import time

SECRET_KEY = "super-secret-key-change-in-production"
TOKEN_EXPIRY = 3600  # 1 hour in seconds


def hash_password(password: str) -> str:
    """Hash a plain-text password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(plain: str, hashed: str) -> bool:
    """Compare a plain password against its stored hash."""
    return hmac.compare_digest(hash_password(plain), hashed)


def generate_token(user_id: int, role: str) -> str:
    """
    Generate a simple JWT-like token.
    Format: user_id.role.expiry.signature
    """
    expiry = int(time.time()) + TOKEN_EXPIRY
    payload = f"{user_id}.{role}.{expiry}"
    signature = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def verify_token(token: str) -> dict | None:
    """
    Verify a JWT token.
    Returns the decoded payload dict if valid, None if invalid or expired.
    """
    try:
        parts = token.split(".")
        if len(parts) != 4:
            return None

        user_id, role, expiry, signature = parts
        payload = f"{user_id}.{role}.{expiry}"

        # Verify signature
        expected_sig = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected_sig):
            return None

        # Check expiry
        if int(expiry) < int(time.time()):
            return None

        return {"user_id": int(user_id), "role": role, "expiry": int(expiry)}

    except Exception:
        return None


def require_role(token: str, required_role: str) -> bool:
    """Check if a token belongs to a user with the required role."""
    payload = verify_token(token)
    if not payload:
        return False
    return payload["role"] == required_role


def login(username: str, password: str, user_store: dict) -> str | None:
    """
    Authenticate a user and return a token if credentials are valid.
    user_store: dict mapping username → {password_hash, role, id}
    Returns token string or None if authentication fails.
    """
    user = user_store.get(username)
    if not user:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return generate_token(user["id"], user["role"])


def logout(token: str, blacklist: set) -> bool:
    """
    Invalidate a token by adding it to the blacklist.
    Returns True if token was valid, False if already invalid.
    """
    if verify_token(token) is None:
        return False
    blacklist.add(token)
    return True
