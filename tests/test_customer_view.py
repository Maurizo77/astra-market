"""Customer panel routes run only in temporary directories with no live connection."""
import os
from pathlib import Path
import secrets
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import customer_view


def render(private):
    from customer_view import customer_panel
    import streamlit as st
    customer_panel(private, lambda pro: st.text("Full report" if pro else "Free report"))


class DashboardAccessTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("customer_view._LOCAL", self.folder))
        self.enterContext(patch("customer_view._database_url", return_value=""))
        self.enterContext(patch("customer.psycopg.connect", side_effect=AssertionError("Live access")))
        self.desktop = self.enterContext(patch("customer_view.private_mode", return_value=False))
        customer_view._store.clear()
        self.addCleanup(customer_view._store.clear)

    def app(self, private):
        app = AppTest.from_function(render, args=(private,), default_timeout=30).run()
        self.assertFalse(app.exception)
        return app

    def click(self, app, label):
        next(b for b in app.button if b.label == label).click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)

    def test_public_has_no_storage_fallback_even_if_private_requested(self):
        for flag in (True, False):
            app = self.app(flag)
            self.assertFalse(app.text_input)
            self.assertFalse(app.radio)
            app.toggle[0].set_value(True).run()
            self.assertEqual(app.text[0].value, "Free report")
        self.assertFalse(list(self.folder.iterdir()))

    def test_private_customer_and_owner_round_trip(self):
        self.desktop.return_value = True
        app = self.app(True)
        app.button_group[0].set_value("Create account").run()
        password = secrets.token_urlsafe(20)
        app.text_input[0].set_value("sample_member")
        app.text_input[1].set_value(password)
        app.text_input[2].set_value(password)
        self.click(app, "Create free account")
        self.assertEqual(app.text[-1].value, "Free report")
        self.assertFalse(app.radio)
        self.click(app, "Request Pro access")
        self.assertTrue(any(b.label == "Withdraw Pro request" for b in app.button))
        other = self.app(True)
        other.radio[0].set_value("Owner controls").run()
        other.text_input[0].set_value((self.folder / "customer-owner.key").read_text())
        self.click(other, "Unlock owner controls")
        self.click(other, "Approve 30 days")
        self.click(other, "Lock owner controls")
        self.click(app, "Refresh membership")
        self.assertEqual(app.text[-1].value, "Full report")
        self.click(app, "Cancel Pro and return to Free")
        self.assertEqual(app.text[-1].value, "Free report")
        self.click(app, "Sign out")
        self.assertFalse(app.text)
        self.assertTrue(app.text_input)


class MissingSecretsTests(unittest.TestCase):
    def test_missing_file(self):
        with patch.dict(os.environ), patch("customer_view.st.secrets") as storage:
            os.environ.pop("ASTRA_CUSTOMER_DATABASE_URL", None)
            storage.get.side_effect = FileNotFoundError()
            self.assertEqual(customer_view._database_url(), "")
