# Customer accounts and subscriptions

The **Customers** page offers username-based accounts and manually approved report access. There is no checkout, automatic renewal or charge. No customer can use a membership to manage the laptop's private paper account.

## Use an account

1. Open **Customers** and choose **Create account**. Pick a username with 3–32 letters, digits, periods, underscores or hyphens. Start with a letter or digit. Usernames are case-insensitive. Store your unique passphrase of 15–128 characters in your password manager. There is no email recovery.
2. **Free** accounts see 30 resolved forecasts in a historical performance report. **Request Pro access** sends a request to the owner queue. Use **Withdraw Pro request** if needed.
3. Once approved, select **Refresh membership**. **Pro** adds 90- and 180-forecast views, monthly breakdowns, model breakdowns when comparing automatic selection, and a downloadable report. The owner grants 30 days per approval. Use **Cancel Pro and return to Free** to give up access immediately. You may request access again after expiry.
4. **Sign out** on shared devices. Customer access lasts at most 30 minutes per sign-in. A browser reload can end the session sooner. Plan changes and expiration are checked on the next page interaction. Previously downloaded reports remain available to their recipients.

## Review requests on the private laptop

Only the launcher bound to the local address 127.0.0.1 can open owner controls. Keep this laptop session private and never expose its port to the internet. The owner key protects membership administration. The entire private application, including the paper account, is intended for the laptop owner only.

1. In **Customers**, sign out of any customer account and choose **Owner controls**. The first visit creates a random key in the project’s `local/customer-owner.key` file. Keep it private. Never send it in chat, commit it or put it on the hosted server.
2. Enter the key in the private app. Check the selected username, then approve or decline the request. To stop an existing membership, select that user and revoke Pro. Approval grants a fresh 30 days measured in UTC. No customer role becomes an administrator.
3. Choose **Lock owner controls**. Owner access also expires after 10 minutes. To rotate the key, close the app, move the key to protected offline storage and reopen **Owner controls** to generate a new one.

## Storage and hosting

With no customer database URL the private app uses `local/customers.sqlite3`. The public app offers a free report preview and collects no credentials. Local accounts stay local. Connecting the laptop to a hosted database switches the active store without migrating or merging earlier accounts.

For hosted accounts, use a dedicated PostgreSQL database. An administrator provisions the four tables in `customer._schema` once. Give the application role schema usage and only the table permissions below. Restrict the role to this database. A separate owner connection is needed to provision tables. The application checks that all four are readable before showing sign-in.

| Table | Required permissions |
| --- | --- |
| astra_members | SELECT, INSERT, UPDATE |
| astra_sessions | SELECT, INSERT, DELETE |
| astra_throttle | SELECT, INSERT, UPDATE, DELETE |
| astra_membership_events | SELECT, INSERT |

Set a top-level `ASTRA_CUSTOMER_DATABASE_URL` with the application connection URL in [Streamlit Cloud secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management). Use the same setting in the laptop's ignored `.streamlit/secrets.toml` file for private approval of hosted accounts. The environment variable of the same name takes precedence. Use a DNS hostname with a publicly trusted certificate. The driver uses [PostgreSQL certificate and hostname verification](https://www.postgresql.org/docs/current/libpq-ssl.html) with the certifi CA bundle. Restart after changing secrets. A configured database outage blocks sign-in and plan changes.

## Operational limits

- The app retains usernames, salted Argon2id password hashes, membership status and an event history of requests and changes. Argon2id uses 32 MiB, three passes and one lane. See [OWASP password storage guidance](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html). No email address, payment information or customer brokerage details are required.
- Session tokens are random and kept in [Streamlit session state](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state). Database rows contain their digests. Expired sessions and rate-limit records are cleaned up on subsequent authentication attempts.
- Rate limits allow five attempts per username per action in a 15-minute window. A successful sign-in clears its username counter. Shared limits of 60 registrations and 300 sign-in attempts per 15 minutes may temporarily block legitimate users during spikes. Use stronger perimeter controls before larger public rollouts.
- This is a manually managed access tier. Before selling subscriptions, establish a billing provider, payment verification, renewal and refund rules, customer support, privacy and retention terms, secure recovery, backups and monitoring.
- Check commercial use and redistribution rights with each data source before offering a paid product. [Bitstamp's API terms](https://www.bitstamp.net/api/) describe its commercial data licensing process.
