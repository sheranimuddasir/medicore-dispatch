"""The admin account and the password check. No Streamlit code here.

There is one account. It is created on the first start and kept in data/users.json, separate from the
live state. Only a salted scrypt hash of the password is stored.

An online server can lose its files, so there the account comes from the server's private settings
(environment variables, which Streamlit fills from its Secrets). This prints them for the account made here:

    python auth.py
"""
import hashlib
import hmac
import json
import os
import secrets
import threading
from pathlib import Path

USERS_FILE = Path(__file__).resolve().parent / "data" / "users.json"
LOCK = threading.Lock()
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}
MIN_PASSWORD = 8
SETTINGS = {"username": "MEDICORE_ADMIN_USER", "salt": "MEDICORE_ADMIN_SALT", "hash": "MEDICORE_ADMIN_HASH"}


def _hash(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **SCRYPT)


def _from_settings():
    """The account from the server's private settings, or None if there is none. Half an account is an error."""
    record = {k: os.environ.get(name, "").strip() for k, name in SETTINGS.items()}
    if not any(record.values()):
        return None
    try:
        if not record["username"] or len(bytes.fromhex(record["salt"])) < 16 \
                or len(bytes.fromhex(record["hash"])) != SCRYPT["dklen"]:
            raise ValueError
    except ValueError:
        raise ValueError("The admin account in the server's settings is not complete.") from None
    return record


def _load():
    """The stored account, or None if it has not been created yet.

    A damaged file is reported, not ignored: ignoring it would let anybody create a new admin.
    """
    record = _from_settings()
    if record:
        return record
    if not USERS_FILE.exists():
        return None
    try:
        data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
        record = data.get("account")
        if record is None:              # a file from an older version with several accounts, no longer used
            return None
        return {k: record[k] for k in ("username", "salt", "hash")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("The account file data/users.json cannot be read.") from None


def _user(record):
    return {"username": record["username"], "name": record["username"], "role": "admin"}


def admin_exists():
    with LOCK:
        return _load() is not None


def create_admin(username, password):
    """Create the account on the first start. Refused once an account exists."""
    username = username.strip()
    if not username:
        raise ValueError("Enter a username.")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"The password needs at least {MIN_PASSWORD} characters.")
    with LOCK:
        if _load() is not None:
            raise ValueError("The admin account already exists. Sign in instead.")
        salt = secrets.token_bytes(16)
        record = {"username": username, "salt": salt.hex(), "hash": _hash(password, salt).hex()}
        USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = USERS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"account": record}, indent=1), encoding="utf-8")
        os.replace(tmp, USERS_FILE)
    return _user(record)


def authenticate(username, password):
    """The signed-in admin, or None if the username or password is wrong."""
    with LOCK:
        record = _load()
    if record is None:
        return None
    # Always do the password work, so timing does not reveal whether the username was right.
    right_password = hmac.compare_digest(_hash(password, bytes.fromhex(record["salt"])), bytes.fromhex(record["hash"]))
    right_name = hmac.compare_digest(username.strip().lower().encode(), record["username"].lower().encode())
    return _user(record) if right_password and right_name else None


def settings_text():
    """The account made on this computer as lines for the Secrets box of the online server."""
    with LOCK:
        record = _load()
    if record is None:
        raise ValueError("There is no account yet. Start the app on this computer and create it first.")
    return "\n".join(f"{name} = {json.dumps(record[k])}" for k, name in SETTINGS.items())


if __name__ == "__main__":
    try:
        print(settings_text())
        print('MEDICORE_TIMEZONE = "Asia/Karachi"')
    except ValueError as e:
        raise SystemExit(str(e))
