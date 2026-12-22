"""Customer memberships, independent of market data, forecasts and paper funds."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import secrets
import sqlite3
from threading import Lock
import time
from urllib.parse import urlsplit

from argon2 import PasswordHasher, Type
from argon2.exceptions import VerifyMismatchError
import certifi
import psycopg


SESSION_SECONDS = 30 * 60
PRO_SECONDS = 30 * 86400
_passwords = PasswordHasher(memory_cost=32768, time_cost=3, parallelism=1, type=Type.ID)
_hash_lock = Lock()  # Bound concurrent memory use on the shared app.
_schema = (
    """CREATE TABLE IF NOT EXISTS astra_members (
        username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,
        requested BIGINT NOT NULL DEFAULT 0, pro_until BIGINT NOT NULL DEFAULT 0)""",
    """CREATE TABLE IF NOT EXISTS astra_sessions (
        digest TEXT PRIMARY KEY, username TEXT NOT NULL REFERENCES astra_members(username),
        expires BIGINT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS astra_throttle (
        bucket TEXT PRIMARY KEY, attempts INTEGER NOT NULL, expires BIGINT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS astra_membership_events (
        username TEXT NOT NULL REFERENCES astra_members(username), action TEXT NOT NULL,
        recorded BIGINT NOT NULL)""",
)


class AccessError(ValueError):
    """A short message safe to display to the visitor."""


class StoreUnavailable(Exception):
    """Provider failures must never reveal database credentials."""


@dataclass(frozen=True)
class Member:
    username: str
    requested: int
    pro_until: int

    @property
    def pro(self):
        return self.pro_until > time.time()

    @property
    def status(self):
        return "Pro" if self.pro else "Requested" if self.requested else "Free"


@dataclass(frozen=True)
class OwnerGrant:
    digest: str
    expires: int


def _digest(token):
    # Only high-entropy, randomly generated tokens go through this function.
    return sha256(token.encode("utf-8")).hexdigest()


class Memberships:
    def __init__(self, directory: Path | None, database_url: str = ""):
        """directory is provided exclusively by the loopback desktop server."""
        self.directory = directory
        self._dsn = database_url.strip()
        if self._dsn:
            try:
                url = urlsplit(self._dsn)
                if url.scheme not in ("postgres", "postgresql") or not url.hostname:
                    raise StoreUnavailable()
            except ValueError:
                raise StoreUnavailable() from None
        elif directory is None:
            raise StoreUnavailable()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        with self._transaction() as query:
            if self._dsn:
                # PostgreSQL deployment uses a separately provisioned, DML-only role.
                query("SELECT 1 FROM astra_members, astra_sessions, astra_throttle, "
                      "astra_membership_events WHERE FALSE")
            else:
                for statement in _schema:
                    query(statement)

    @contextmanager
    def _transaction(self):
        try:
            if self._dsn:
                conn = psycopg.connect(self._dsn, sslmode="verify-full", sslrootcert=certifi.where(),
                                       connect_timeout=15, prepare_threshold=None)
            else:
                conn = sqlite3.connect(self.directory / "customers.sqlite3", timeout=5)
            try:
                if not self._dsn:
                    conn.execute("PRAGMA foreign_keys = ON")
                    conn.execute("BEGIN IMMEDIATE")

                def query(sql, params=()):
                    return conn.execute(sql.replace("?", "%s") if self._dsn else sql, params)

                yield query
                conn.commit()
            finally:
                conn.close()  # Rolls back incomplete transactions.
        except (sqlite3.Error, psycopg.Error, OSError):
            raise StoreUnavailable() from None

    def _reserve(self, action, username):
        """Reserve attempts atomically before expensive password work, across restarts."""
        now = int(time.time())
        with self._transaction() as query:
            query("DELETE FROM astra_throttle WHERE expires <= ?", (now,))
            query("DELETE FROM astra_sessions WHERE expires <= ?", (now,))
            for bucket, limit in ((action, 60 if action == "signup" else 300),
                                  (action + "/" + username, 5)):
                count = query(
                    """INSERT INTO astra_throttle(bucket, attempts, expires) VALUES (?, 1, ?)
                       ON CONFLICT(bucket) DO UPDATE SET attempts = astra_throttle.attempts + 1
                       RETURNING attempts""", (bucket, now + 900)).fetchone()[0]
                if count > limit:
                    raise AccessError("Too many attempts. Try again in 15 minutes.")

    def authenticate(self, username, password, *, register=False):
        name = username.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,31}", name):
            raise AccessError("Use 3–32 letters, digits, periods, underscores or hyphens. "
                              "Start with a letter or digit.")
        if not 15 <= len(password) <= 128 or not password.strip():
            raise AccessError("Use a passphrase of 15–128 characters.")
        self._reserve("signup" if register else "signin", name)
        if register:
            with _hash_lock:
                encoded = _passwords.hash(password)
        else:
            with self._transaction() as query:
                row = query("SELECT password_hash FROM astra_members WHERE username=?", (name,)).fetchone()
            with _hash_lock:
                try:
                    if not row:
                        _passwords.hash(password)  # Same costly operation for an unknown username.
                        raise AccessError("Check your username and passphrase.")
                    _passwords.verify(row[0], password)
                except VerifyMismatchError:
                    raise AccessError("Check your username and passphrase.") from None
        token = secrets.token_urlsafe(32)
        with self._transaction() as query:
            if register:
                created = query("INSERT INTO astra_members(username,password_hash) VALUES (?,?) "
                                "ON CONFLICT(username) DO NOTHING", (name, encoded))
                if created.rowcount != 1:
                    raise AccessError("Choose another username or sign in to an existing account.")
            else:
                query("DELETE FROM astra_throttle WHERE bucket=?", ("signin/" + name,))
            query("INSERT INTO astra_sessions(digest,username,expires) VALUES (?,?,?)",
                  (_digest(token), name, int(time.time()) + SESSION_SECONDS))
        return token

    def logout(self, token):
        with self._transaction() as query:
            query("DELETE FROM astra_sessions WHERE digest=?", (_digest(token),))

    @staticmethod
    def _member(query, token):
        row = query("SELECT username, requested, pro_until FROM astra_members "
                    "JOIN astra_sessions USING(username) WHERE digest=? AND expires>?",
                    (_digest(token), int(time.time()))).fetchone()
        if not row:
            raise AccessError("Session expired. Sign in again.")
        return Member(*row)

    def account(self, token):
        with self._transaction() as query:
            return self._member(query, token)

    def change(self, token, action):
        now = int(time.time())
        with self._transaction() as query:
            name = self._member(query, token).username
            if action == "request":
                changed = query("UPDATE astra_members SET requested=? WHERE username=? "
                                "AND requested=0 AND pro_until<=?", (now, name, now))
            elif action == "cancel":
                changed = query("UPDATE astra_members SET requested=0,pro_until=0 WHERE username=? "
                                "AND (requested>0 OR pro_until>?)", (name, now))
            else:
                raise AccessError("Unknown plan change.")
            self._event(query, changed, name, action, now)

    @staticmethod
    def _event(query, changed, name, action, now):
        if changed.rowcount != 1:
            raise AccessError("This membership has changed. Refresh to see its current status.")
        query("INSERT INTO astra_membership_events(username,action,recorded) VALUES (?,?,?)",
              (name, action, now))

    def _owner_digest(self):
        if self.directory is None:
            raise AccessError("Owner access requires the private laptop.")
        key = self.directory / "customer-owner.key"
        try:
            with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
                file.write(secrets.token_urlsafe(32))
        except FileExistsError:
            pass
        value = key.read_text(encoding="ascii").strip()
        if len(value) < 40:
            raise StoreUnavailable()
        return _digest(value)

    def prepare_owner(self):
        self._owner_digest()

    def authorize(self, key):
        digest = self._owner_digest()
        self._reserve("owner", "desktop")
        if not secrets.compare_digest(digest, _digest(key.strip())):
            raise AccessError("Check the owner key.")
        return OwnerGrant(digest, int(time.time()) + 600)

    def _require_owner(self, grant):
        if (not isinstance(grant, OwnerGrant) or grant.expires <= time.time() or
                not secrets.compare_digest(grant.digest, self._owner_digest())):
            raise AccessError("Unlock owner controls on the private laptop.")

    def subscriptions(self, grant):
        self._require_owner(grant)
        with self._transaction() as query:
            return [Member(*row) for row in query(
                "SELECT username,requested,pro_until FROM astra_members "
                "WHERE requested>0 OR pro_until>? ORDER BY requested DESC,username",
                (int(time.time()),)).fetchall()]

    def review(self, grant, member, action):
        self._require_owner(grant)
        now = int(time.time())
        with self._transaction() as query:
            if action in ("approve", "decline") and member.requested:
                end = now + PRO_SECONDS if action == "approve" else 0
                changed = query("UPDATE astra_members SET requested=0,pro_until=? "
                                "WHERE username=? AND requested=? AND pro_until<=?",
                                (end, member.username, member.requested, now))
            elif action == "revoke" and member.pro:
                changed = query("UPDATE astra_members SET pro_until=0 WHERE username=? AND pro_until=?",
                                (member.username, member.pro_until))
            else:
                raise AccessError("This action is unavailable for the selected member.")
            self._event(query, changed, member.username, action, now)
