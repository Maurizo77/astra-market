"""Isolated membership tests. These never consult a deployed database or secrets file."""
from pathlib import Path
import secrets
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import certifi
import psycopg

from customer import (AccessError, Memberships, PRO_SECONDS, SESSION_SECONDS, StoreUnavailable)


class CustomerTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = Memberships(self.folder)
        self.password = secrets.token_urlsafe(24)

    def owner(self):
        self.store.prepare_owner()
        return self.store.authorize((self.folder / "customer-owner.key").read_text())

    def test_identity_password_hash_token_expiry_and_signout(self):
        token = self.store.authenticate("Alice", self.password, register=True)
        self.assertEqual(self.store.account(token).username, "alice")
        self.assertFalse(self.store.account(token).pro)
        db = self.folder / "customers.sqlite3"
        with sqlite3.connect(db) as conn:
            pw = conn.execute("SELECT password_hash FROM astra_members").fetchone()[0]
            self.assertTrue(pw.startswith("$argon2id$"))
        conn.close()
        self.assertNotIn(token.encode(), db.read_bytes())
        self.assertNotIn(self.password.encode(), db.read_bytes())
        for username in ("alice", "unknown"):
            with self.assertRaisesRegex(AccessError, "Check your username"):
                self.store.authenticate(username, self.password + "wrong")
        with self.assertRaises(AccessError):
            self.store.authenticate("ALICE", self.password, register=True)
        replacement = self.store.authenticate("alice", self.password)
        self.store.logout(token)
        with self.assertRaises(AccessError):
            self.store.account(token)
        self.assertEqual(self.store.account(replacement).username, "alice")
        with patch("customer.time.time", return_value=time.time() + SESSION_SECONDS + 1):
            with self.assertRaises(AccessError):
                self.store.change(replacement, "request")

    def test_limit_is_persistent_and_expires(self):
        for _ in range(5):
            with self.assertRaisesRegex(AccessError, "Check your username"):
                self.store.authenticate("missing", self.password)
        with self.assertRaisesRegex(AccessError, "Too many attempts"):
            Memberships(self.folder).authenticate("missing", self.password)
        with patch("customer.time.time", return_value=time.time() + 901):
            with self.assertRaisesRegex(AccessError, "Check your username"):
                self.store.authenticate("missing", self.password)
        for username, pw in [("a", self.password), ("alice", "short"), ("alice';", self.password)]:
            with self.assertRaises(AccessError):
                self.store.authenticate(username, pw, register=True)

    def test_owner_approval_revoke_expiry_and_customer_isolation(self):
        a = self.store.authenticate("alice", self.password, register=True)
        b = self.store.authenticate("bob", self.password, register=True)
        with self.assertRaises(AccessError):
            self.store.change(a, "approve")
        with self.assertRaises(AccessError):
            self.store.authorize("not-a-key")
        owner = self.owner()
        with self.assertRaises(AccessError):
            self.store.subscriptions(a)
        self.store.change(a, "request")
        with self.assertRaises(AccessError):
            self.store.change(b, "cancel")
        request, = self.store.subscriptions(owner)
        self.store.review(owner, request, "approve")
        with self.assertRaises(AccessError):
            self.store.review(owner, request, "approve")
        self.assertTrue(self.store.account(a).pro)
        self.assertFalse(self.store.account(b).pro)
        self.store.review(owner, self.store.account(a), "revoke")
        self.assertFalse(self.store.account(a).pro)
        self.store.change(a, "request")
        self.store.review(owner, self.store.account(a), "approve")
        pro = self.store.account(a)
        with patch("customer.time.time", return_value=time.time()+PRO_SECONDS+1):
            self.assertFalse(pro.pro)
            with self.assertRaises(AccessError):
                self.store.subscriptions(owner)
        self.store.change(a, "cancel")
        self.assertFalse(self.store.account(a).pro)
        self.store.change(a, "request")
        self.store.review(owner, self.store.account(a), "decline")
        self.assertEqual(self.store.account(a).status, "Free")
        self.store.change(a, "request")
        withdrawn = self.store.account(a)
        self.store.change(a, "cancel")
        with self.assertRaises(AccessError):
            self.store.review(owner, withdrawn, "approve")

    @patch("customer.psycopg.connect")
    def test_hosted_requires_verified_database_and_never_has_owner_key(self, connect):
        for url in ("", "sqlite:///anything", "postgresql:///local"):
            with self.assertRaises(StoreUnavailable):
                Memberships(None, url)
        connect.assert_not_called()
        conn = connect.return_value = MagicMock()
        hosted = Memberships(None, "postgresql://example.invalid/test")
        self.assertEqual(connect.call_args.kwargs["sslmode"], "verify-full")
        self.assertEqual(connect.call_args.kwargs["sslrootcert"], certifi.where())
        self.assertEqual(conn.execute.call_count, 1)
        self.assertTrue(conn.execute.call_args.args[0].startswith("SELECT"))
        conn.close.assert_called_once()
        with self.assertRaises(AccessError):
            hosted.authorize("not-a-key")
        with self.assertRaises(AccessError):
            hosted.subscriptions(self.owner())
        connect.side_effect = psycopg.OperationalError("secret provider details")
        with self.assertRaises(StoreUnavailable) as error:
            hosted.account("anything")
        self.assertNotIn("secret", str(error.exception))
