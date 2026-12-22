"""Server-side Streamlit sessions for customers and private owner reviews."""
from datetime import datetime, timezone
import os
from pathlib import Path

import streamlit as st
from argon2.exceptions import Argon2Error

from customer import AccessError, Memberships, StoreUnavailable
from paper_view import private_mode


_LOCAL = Path(__file__).resolve().parent / "local"
_TOKEN = "_astra_customer_session"
_GRANT = "_astra_owner_grant"
_URL = "ASTRA_CUSTOMER_DATABASE_URL"


def _database_url():
    if _URL in os.environ:
        return os.environ[_URL]
    try:
        return st.secrets.get(_URL, "")
    except FileNotFoundError:
        return ""


@st.cache_resource(ttl=600, max_entries=4, show_spinner=False)
def _store(directory, dsn):
    # Cache the configuration only. Every account query opens a new transaction.
    return Memberships(directory, dsn)


def _utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%d %b %Y, %H:%M UTC")


def _preview(reports):
    st.info("Customer sign-in and plan changes are unavailable. Free reports are available below.")
    if st.toggle("Preview free reports", key="customer_preview"):
        reports(False)


def _sign_in():
    create = st.segmented_control("Account access", ["Sign in", "Create account"],
                                  default="Sign in", required=True) == "Create account"
    with st.form("customer_register" if create else "customer_login", clear_on_submit=True):
        name = st.text_input("Username", max_chars=32, autocomplete="username")
        password = st.text_input("Passphrase", type="password", max_chars=128,
                                 autocomplete="new-password" if create else "current-password")
        if create:
            confirmation = st.text_input("Repeat passphrase", type="password", max_chars=128,
                                         autocomplete="new-password")
            st.caption("Use a unique username and a passphrase of 15–128 characters. "
                       "Save it in your password manager. There is no email recovery.")
        submitted = st.form_submit_button("Create free account" if create else "Sign in", type="primary")
    if submitted:
        if create and confirmation != password:
            raise AccessError("The two passphrases must match.")
        return name, password, create


def _customer(store, reports):
    token = st.session_state.get(_TOKEN)
    if not token:
        left, right = st.columns([1.2, 1])
        with right:
            st.markdown("#### Memberships")
            st.write("**Free** · View reports on 30 resolved forecasts.")
            st.write("**Pro** · Compare up to 180 forecasts, see monthly and model breakdowns "
                     "and download reports for 30 days after approval.")
            st.caption("No payment, automatic renewal or real trading. "
                       "Accounts use a username and passphrase. No email is required.")
        with left:
            submission = _sign_in()
            if submission:
                name, password, create = submission
                st.session_state[_TOKEN] = store.authenticate(name, password, register=create)
                st.rerun()
        return
    try:
        account = store.account(token)
    except AccessError:
        st.session_state.pop(_TOKEN, None)
        st.session_state["_customer_expired"] = True
        st.rerun()
    left, right = st.columns([3, 1])
    left.text(f"{account.username}  ·  {'Pro' if account.pro else 'Free'} membership")
    if right.button("Sign out", key="logout_customer"):
        st.session_state.pop(_TOKEN, None)
        store.logout(token)
        st.rerun()
    if account.pro:
        st.caption(f"Pro access expires {_utc(account.pro_until)}. Cancel to return to Free immediately.")
        if st.button("Cancel Pro and return to Free"):
            store.change(token, "cancel")
            st.rerun()
    elif account.requested:
        st.caption(f"Pro requested {_utc(account.requested)}. Awaiting owner approval.")
        if st.button("Withdraw Pro request"):
            store.change(token, "cancel")
            st.rerun()
    else:
        st.caption("Pro unlocks extended reports for 30 days after approval. No payment or automatic renewal.")
        if st.button("Request Pro access", type="primary"):
            store.change(token, "request")
            st.rerun()
    st.button("Refresh membership")
    reports(account.pro)


def _owner(store):
    grant = st.session_state.get(_GRANT)
    if not grant:
        store.prepare_owner()
        st.caption("Use the private key in local/customer-owner.key in your Astra project. "
                   "Keep it private. Owner access lasts 10 minutes.")
        with st.form("unlock_memberships", clear_on_submit=True):
            key = st.text_input("Owner key", type="password", max_chars=128, autocomplete="off")
            if st.form_submit_button("Unlock owner controls", type="primary"):
                st.session_state[_GRANT] = store.authorize(key)
                st.rerun()
        return
    if st.button("Lock owner controls"):
        st.session_state.pop(_GRANT, None)
        st.rerun()
    try:
        members = store.subscriptions(grant)
    except AccessError:
        st.session_state.pop(_GRANT, None)
        raise
    st.button("Refresh requests")
    if not members:
        st.info("No pending requests or active Pro memberships.")
        return
    by_name = {m.username: m for m in members}
    name = st.selectbox("Member", list(by_name), format_func=lambda n: f"{n} · {by_name[n].status}")
    member = by_name[name]
    # Bind every action to the exact account and status shown before this rerun.
    target = f"{member.username}/{member.requested}/{member.pro_until}"
    if member.requested:
        st.caption(f"Requested {_utc(member.requested)}. Approval grants 30 days without billing.")
        if st.button("Approve 30 days", type="primary", key="approve/" + target):
            store.review(grant, member, "approve")
            st.rerun()
        if st.button("Decline request", key="decline/" + target):
            store.review(grant, member, "decline")
            st.rerun()
    elif member.pro:
        st.caption(f"Pro until {_utc(member.pro_until)}. Revocation returns this member to Free immediately.")
        if st.button("Revoke Pro access", key="revoke/" + target):
            store.review(grant, member, "revoke")
            st.rerun()


def customer_panel(private, reports):
    private = bool(private and private_mode())
    with st.container(border=True):
        st.markdown("### Customer dashboard")
        try:
            dsn = _database_url()
            if not private and not dsn:
                _preview(reports)
                return
            store = _store(_LOCAL if private else None, dsn)
            if private:
                st.caption("Shared customer database" if dsn else "Laptop only · local customer database")
                if not st.session_state.get(_TOKEN):
                    section = st.radio("Dashboard access", ["Customer", "Owner controls"],
                                       horizontal=True, label_visibility="collapsed")
                    if section == "Owner controls":
                        _owner(store)
                        return
            st.session_state.pop(_GRANT, None)
            if st.session_state.pop("_customer_expired", False):
                st.info("Session expired. Sign in again.")
            _customer(store, reports)
        except AccessError as exc:
            st.warning(str(exc))
        except (StoreUnavailable, OSError, Argon2Error):
            st.error("Unable to access customer records. Please try again later.")
