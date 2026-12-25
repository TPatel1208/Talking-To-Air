"""
tests/test_connectors_endpoint.py
==================================
The Connectors HTTP surface -- list/set-token/disconnect, each scoped to
the caller via request.state.current_user exactly like every other per-user
endpoint (jobs, sessions, charts).
"""
import importlib.util
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch



TESTS_DIR = os.path.dirname(__file__)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import auth_helpers  # noqa: E402 -- needs the TESTS_DIR insert above


REQUIRED_MODULES = ["fastapi", "httpx", "jwt", "cryptography", "langchain_mcp_adapters", "fastmcp", "uvicorn"]


class _FakeConnectorStore:
    """In-memory stand-in for repositories.user_connector_repository, keyed
    exactly like the real table's UNIQUE (user_id, connector_type) -- lets
    the route tests prove per-user isolation without a live Postgres."""

    def __init__(self):
        self.rows: dict[tuple[str, str], dict] = {}
        self.secrets: dict[tuple[str, str], str] = {}
        self.delete_calls: list[tuple[str, str]] = []

    async def list_connectors_for_user(self, user_id):
        return [row for (uid, _ctype), row in self.rows.items() if uid == user_id]

    async def upsert_connector(self, user_id, connector_type, auth_method, encrypted_secret, expires_at, status="connected"):
        row = {
            "connector_type": connector_type,
            "auth_method": auth_method,
            "expires_at": expires_at,
            "status": status,
            "connected_at": datetime.now(timezone.utc),
            "last_used_at": None,
        }
        self.rows[(user_id, connector_type)] = row
        self.secrets[(user_id, connector_type)] = encrypted_secret
        return dict(row)

    async def delete_connector(self, user_id, connector_type):
        self.delete_calls.append((user_id, connector_type))
        existed = (user_id, connector_type) in self.rows
        self.rows.pop((user_id, connector_type), None)
        self.secrets.pop((user_id, connector_type), None)
        return existed


def _make_edl_token(exp_delta=timedelta(days=60)):
    import jwt

    exp = datetime.now(timezone.utc) + exp_delta
    return jwt.encode({"sub": "urs-user", "exp": int(exp.timestamp())}, "arbitrary-secret", algorithm="HS256")


@unittest.skipIf(
    any(importlib.util.find_spec(m) is None for m in REQUIRED_MODULES),
    "connectors endpoint test dependencies are not installed",
)
class ConnectorsEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import httpx
        import tta_backend.api as api
        from cryptography.fernet import Fernet
        from tta_backend.infrastructure.connector_crypto import build_multi_fernet

        self.httpx = httpx
        self.api = api
        self.store = _FakeConnectorStore()
        self.cipher = build_multi_fernet(Fernet.generate_key().decode())

        self.user1 = auth_helpers.user("user-1", email="one@example.com")
        self.user2 = auth_helpers.user("user-2", email="two@example.com")
        token1 = auth_helpers.make_token(self.user1.id, email=self.user1.email)
        token2 = auth_helpers.make_token(self.user2.id, email=self.user2.email)
        self.auth_headers1 = {"Authorization": f"Bearer {token1}"}
        self.auth_headers2 = {"Authorization": f"Bearer {token2}"}

    def _auth_patches(self):
        return [auth_helpers.patch_verifier()]

    def _repo_patches(self):
        return [
            patch("tta_backend.api.list_connectors_for_user", self.store.list_connectors_for_user),
            patch("tta_backend.api.upsert_connector", self.store.upsert_connector),
            patch("tta_backend.api.delete_connector", self.store.delete_connector),
        ]

    async def _client(self, patches, configured=True):
        cipher_patch = patch("tta_backend.api.get_connector_cipher", return_value=(self.cipher if configured else None))
        for p in patches + [cipher_patch]:
            p.start()
            self.addCleanup(p.stop)
        transport = self.httpx.ASGITransport(app=self.api.app)
        return self.httpx.AsyncClient(transport=transport, base_url="http://testserver")

    async def test_list_connectors_is_registry_driven_and_defaults_to_not_connected(self):
        async with await self._client(self._auth_patches() + self._repo_patches()) as client:
            res = await client.get("/connectors", headers=self.auth_headers1)

        self.assertEqual(res.status_code, 200)
        connectors = res.json()["connectors"]
        self.assertEqual([c["connector_type"] for c in connectors], ["earthdata", "epa_aqs", "airnow", "firms"])
        self.assertEqual([c["auth_method"] for c in connectors], ["token", "email_key", "api_key", "api_key"])
        for connector in connectors:
            self.assertEqual(connector["status"], "not_connected")
            self.assertIn("token_docs_url", connector)
            self.assertTrue(connector["docs_link_label"])

    async def test_set_token_stores_the_expiry_and_the_response_never_contains_the_token(self):
        raw_token = _make_edl_token()
        async with await self._client(self._auth_patches() + self._repo_patches()) as client:
            res = await client.put(
                "/connectors/earthdata/token", json={"token": raw_token}, headers=self.auth_headers1,
            )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "connected")
        self.assertIsNotNone(body["expires_at"])

        raw_body = res.text
        self.assertNotIn(raw_token, raw_body)
        stored_encrypted_secret = self.store.secrets[("user-1", "earthdata")]
        self.assertNotIn(stored_encrypted_secret, raw_body)

    async def test_set_token_rejects_an_expired_token_with_422(self):
        raw_token = _make_edl_token(exp_delta=timedelta(days=-1))
        async with await self._client(self._auth_patches() + self._repo_patches()) as client:
            res = await client.put(
                "/connectors/earthdata/token", json={"token": raw_token}, headers=self.auth_headers1,
            )

        self.assertEqual(res.status_code, 422)
        self.assertIn("expired", res.json()["detail"])
        self.assertNotIn(("user-1", "earthdata"), self.store.rows)

    async def test_set_token_rejects_non_jwt_garbage_with_422(self):
        async with await self._client(self._auth_patches() + self._repo_patches()) as client:
            res = await client.put(
                "/connectors/earthdata/token", json={"token": "definitely-not-a-jwt"}, headers=self.auth_headers1,
            )

        self.assertEqual(res.status_code, 422)

    async def test_set_token_rejects_an_unknown_connector_type(self):
        raw_token = _make_edl_token()
        async with await self._client(self._auth_patches() + self._repo_patches()) as client:
            res = await client.put(
                "/connectors/not-a-real-connector/token", json={"token": raw_token}, headers=self.auth_headers1,
            )

        self.assertEqual(res.status_code, 404)

    async def test_a_row_whose_expiry_has_passed_reports_expired_without_a_stored_status_change(self):
        self.store.rows[("user-1", "earthdata")] = {
            "connector_type": "earthdata",
            "auth_method": "token",
            "expires_at": datetime.now(timezone.utc) - timedelta(days=1),
            "status": "connected",  # stored status is untouched -- derived at read time
            "connected_at": datetime.now(timezone.utc) - timedelta(days=61),
            "last_used_at": None,
        }

        async with await self._client(self._auth_patches() + self._repo_patches()) as client:
            res = await client.get("/connectors", headers=self.auth_headers1)

        connector = res.json()["connectors"][0]
        self.assertEqual(connector["status"], "expired")
        self.assertEqual(self.store.rows[("user-1", "earthdata")]["status"], "connected")

    async def test_disconnect_deletes_only_the_callers_row(self):
        raw_token = _make_edl_token()
        patches = self._auth_patches() + self._repo_patches()
        async with await self._client(patches) as client:
            await client.put("/connectors/earthdata/token", json={"token": raw_token}, headers=self.auth_headers1)
            await client.put("/connectors/earthdata/token", json={"token": raw_token}, headers=self.auth_headers2)

            res = await client.delete("/connectors/earthdata", headers=self.auth_headers1)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "not_connected")
        self.assertEqual(self.store.delete_calls, [("user-1", "earthdata")])
        # user-2's row is untouched by user-1's disconnect.
        self.assertIn(("user-2", "earthdata"), self.store.rows)

    async def test_user_as_connector_never_appears_in_user_bs_list(self):
        raw_token = _make_edl_token()
        patches = self._auth_patches() + self._repo_patches()
        async with await self._client(patches) as client:
            await client.put("/connectors/earthdata/token", json={"token": raw_token}, headers=self.auth_headers1)
            res = await client.get("/connectors", headers=self.auth_headers2)

        self.assertEqual(res.json()["connectors"][0]["status"], "not_connected")

    async def test_all_three_endpoints_answer_a_structured_503_when_unconfigured(self):
        patches = self._auth_patches() + self._repo_patches()
        async with await self._client(patches, configured=False) as client:
            list_res = await client.get("/connectors", headers=self.auth_headers1)
            set_res = await client.put(
                "/connectors/earthdata/token", json={"token": _make_edl_token()}, headers=self.auth_headers1,
            )
            delete_res = await client.delete("/connectors/earthdata", headers=self.auth_headers1)

        for res in (list_res, set_res, delete_res):
            self.assertEqual(res.status_code, 503)
            self.assertIn("not configured", res.json()["detail"])

    async def test_connectors_endpoints_require_authentication(self):
        async with await self._client(self._repo_patches()) as client:
            res = await client.get("/connectors")

        self.assertEqual(res.status_code, 401)

    async def test_set_token_invalidates_the_edl_credential_injector_cache(self):
        """A re-paste must never be shadowed by the injector's
        short-TTL cache of the previous row within the TTL window."""
        raw_token = _make_edl_token()
        invalidate_patch = patch("tta_backend.api.edl_credential_injector.invalidate")
        with invalidate_patch as invalidate:
            async with await self._client(self._auth_patches() + self._repo_patches()) as client:
                await client.put("/connectors/earthdata/token", json={"token": raw_token}, headers=self.auth_headers1)

        invalidate.assert_called_once_with("user-1")

    async def test_disconnect_invalidates_the_edl_credential_injector_cache(self):
        invalidate_patch = patch("tta_backend.api.edl_credential_injector.invalidate")
        with invalidate_patch as invalidate:
            async with await self._client(self._auth_patches() + self._repo_patches()) as client:
                await client.delete("/connectors/earthdata", headers=self.auth_headers1)

        invalidate.assert_called_once_with("user-1")

    # -- epa_aqs: an email + key pair, checked live against EPA ------------

    def _validator_patch(self, side_effect=None):
        from unittest.mock import AsyncMock

        self.validator = AsyncMock(side_effect=side_effect)
        return [patch("tta_backend.api.validate_aqs_credentials", self.validator)]

    async def _put_aqs(self, client, email="  me@lab.edu ", key=" my-aqs-key  ", headers=None):
        return await client.put(
            "/connectors/epa_aqs/credentials",
            json={"email": email, "key": key},
            headers=headers or self.auth_headers1,
        )

    async def test_set_aqs_credentials_stores_the_pair_encrypted_with_no_expiry(self):
        import json

        from tta_backend.infrastructure.connector_crypto import decrypt_secret

        patches = self._auth_patches() + self._repo_patches() + self._validator_patch()
        async with await self._client(patches) as client:
            res = await self._put_aqs(client)

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["connector_type"], "epa_aqs")
        self.assertEqual(body["status"], "connected")
        self.assertIsNone(body["expires_at"])
        self.validator.assert_awaited_once_with("me@lab.edu", "my-aqs-key")

        stored = self.store.secrets[("user-1", "epa_aqs")]
        self.assertEqual(json.loads(decrypt_secret(self.cipher, stored)), {"email": "me@lab.edu", "key": "my-aqs-key"})
        self.assertEqual(self.store.rows[("user-1", "epa_aqs")]["auth_method"], "email_key")

    async def test_the_aqs_response_never_contains_the_email_or_key(self):
        patches = self._auth_patches() + self._repo_patches() + self._validator_patch()
        async with await self._client(patches) as client:
            put_res = await self._put_aqs(client)
            list_res = await client.get("/connectors", headers=self.auth_headers1)

        for res in (put_res, list_res):
            self.assertNotIn("my-aqs-key", res.text)
            self.assertNotIn("me@lab.edu", res.text)
            self.assertNotIn(self.store.secrets[("user-1", "epa_aqs")], res.text)

    async def test_a_pair_epa_rejects_is_a_422_and_nothing_is_stored(self):
        from tta_backend.domain.monitors.aqs import AqsCredentialsRejected

        patches = self._auth_patches() + self._repo_patches() + self._validator_patch(AqsCredentialsRejected("no"))
        async with await self._client(patches) as client:
            res = await self._put_aqs(client)

        self.assertEqual(res.status_code, 422)
        self.assertIn("EPA", res.json()["detail"])
        self.assertNotIn(("user-1", "epa_aqs"), self.store.rows)

    async def test_epa_being_unreachable_is_a_502_and_nothing_is_stored(self):
        from tta_backend.domain.monitors.aqs import AqsUnavailable

        patches = self._auth_patches() + self._repo_patches() + self._validator_patch(AqsUnavailable("down"))
        async with await self._client(patches) as client:
            res = await self._put_aqs(client)

        self.assertEqual(res.status_code, 502)
        self.assertNotIn(("user-1", "epa_aqs"), self.store.rows)

    async def test_a_blank_or_malformed_email_is_rejected_before_calling_epa(self):
        patches = self._auth_patches() + self._repo_patches() + self._validator_patch()
        async with await self._client(patches) as client:
            no_at = await self._put_aqs(client, email="not-an-email")
            blank_key = await self._put_aqs(client, key="   ")

        self.assertEqual(no_at.status_code, 422)
        self.assertEqual(blank_key.status_code, 422)
        self.validator.assert_not_awaited()

    async def test_each_auth_method_is_only_accepted_on_its_own_endpoint(self):
        patches = self._auth_patches() + self._repo_patches() + self._validator_patch()
        async with await self._client(patches) as client:
            token_to_aqs = await client.put(
                "/connectors/epa_aqs/token", json={"token": _make_edl_token()}, headers=self.auth_headers1,
            )
            pair_to_earthdata = await client.put(
                "/connectors/earthdata/credentials",
                json={"email": "me@lab.edu", "key": "k"},
                headers=self.auth_headers1,
            )

        self.assertEqual(token_to_aqs.status_code, 422)
        self.assertEqual(pair_to_earthdata.status_code, 422)
        self.assertEqual(self.store.rows, {})
        self.validator.assert_not_awaited()

    async def test_set_aqs_credentials_and_disconnect_invalidate_the_aqs_injector_cache(self):
        patches = self._auth_patches() + self._repo_patches() + self._validator_patch()
        with patch("tta_backend.api.aqs_credential_injector.invalidate") as invalidate:
            async with await self._client(patches) as client:
                await self._put_aqs(client)
                await client.delete("/connectors/epa_aqs", headers=self.auth_headers1)

        self.assertEqual([call.args for call in invalidate.call_args_list], [("user-1",), ("user-1",)])

    async def test_aqs_credentials_answer_a_structured_503_when_unconfigured(self):
        patches = self._auth_patches() + self._repo_patches() + self._validator_patch()
        async with await self._client(patches, configured=False) as client:
            res = await self._put_aqs(client)

        self.assertEqual(res.status_code, 503)
        self.validator.assert_not_awaited()

    # -- airnow: one key, checked live against AirNow ----------------------

    def _airnow_validator_patch(self, side_effect=None):
        from unittest.mock import AsyncMock

        self.airnow_validator = AsyncMock(side_effect=side_effect)
        return [patch("tta_backend.api.validate_airnow_api_key", self.airnow_validator)]

    async def _put_airnow(self, client, key="  my-airnow-key ", headers=None):
        return await client.put("/connectors/airnow/key", json={"key": key}, headers=headers or self.auth_headers1)

    async def test_set_airnow_key_stores_it_encrypted_with_no_expiry(self):
        from tta_backend.infrastructure.connector_crypto import decrypt_secret

        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch()
        async with await self._client(patches) as client:
            res = await self._put_airnow(client)

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["connector_type"], "airnow")
        self.assertEqual(body["status"], "connected")
        self.assertIsNone(body["expires_at"])
        self.airnow_validator.assert_awaited_once_with("my-airnow-key")

        stored = self.store.secrets[("user-1", "airnow")]
        self.assertEqual(decrypt_secret(self.cipher, stored), "my-airnow-key")
        self.assertEqual(self.store.rows[("user-1", "airnow")]["auth_method"], "api_key")

    async def test_the_airnow_responses_never_contain_the_key(self):
        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch()
        async with await self._client(patches) as client:
            put_res = await self._put_airnow(client)
            list_res = await client.get("/connectors", headers=self.auth_headers1)
            delete_res = await client.delete("/connectors/airnow", headers=self.auth_headers1)

        for res in (put_res, list_res, delete_res):
            self.assertNotIn("my-airnow-key", res.text)

    async def test_a_key_airnow_rejects_is_a_422_and_nothing_is_stored(self):
        from tta_backend.domain.monitors.airnow import AirNowKeyRejected

        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch(AirNowKeyRejected("no"))
        async with await self._client(patches) as client:
            res = await self._put_airnow(client)

        self.assertEqual(res.status_code, 422)
        self.assertIn("AirNow didn't accept that key", res.json()["detail"])
        self.assertNotIn("my-airnow-key", res.text)
        self.assertNotIn(("user-1", "airnow"), self.store.rows)

    async def test_a_firms_key_is_checked_against_firms_and_stored_encrypted(self):
        from unittest.mock import AsyncMock

        from tta_backend.domain.fires.firms import FirmsKeyRejected, FirmsUnavailable
        from tta_backend.infrastructure.connector_crypto import decrypt_secret

        for error, status, wording in (
            (FirmsKeyRejected("no"), 422, "NASA FIRMS didn't accept that key"),
            (FirmsUnavailable("down"), 502, "Couldn't reach NASA FIRMS"),
            (None, 200, None),
        ):
            with self.subTest(status=status):
                check = AsyncMock(side_effect=error)
                patches = [
                    *self._auth_patches(), *self._repo_patches(), *self._airnow_validator_patch(),
                    patch("tta_backend.api.validate_firms_map_key", check),
                ]
                async with await self._client(patches) as client:
                    res = await client.put("/connectors/firms/key", json={"key": " my-map-key "}, headers=self.auth_headers1)
                self.assertEqual(res.status_code, status)
                self.assertNotIn("my-map-key", res.text)
                check.assert_awaited_once_with("my-map-key")
                self.airnow_validator.assert_not_awaited()
                if wording is not None:
                    self.assertIn(wording, res.json()["detail"])
                    self.assertNotIn(("user-1", "firms"), self.store.rows)
        self.assertEqual(decrypt_secret(self.cipher, self.store.secrets[("user-1", "firms")]), "my-map-key")

    async def test_airnow_being_unreachable_is_a_502_and_nothing_is_stored(self):
        from tta_backend.domain.monitors.airnow import AirNowUnavailable

        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch(AirNowUnavailable("down"))
        async with await self._client(patches) as client:
            res = await self._put_airnow(client)

        self.assertEqual(res.status_code, 502)
        self.assertIn("Couldn't reach AirNow", res.json()["detail"])
        self.assertNotIn(("user-1", "airnow"), self.store.rows)

    async def test_a_blank_airnow_key_is_rejected_before_calling_airnow(self):
        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch()
        async with await self._client(patches) as client:
            res = await self._put_airnow(client, key="   ")

        self.assertEqual(res.status_code, 422)
        self.airnow_validator.assert_not_awaited()

    async def test_the_key_endpoint_only_serves_api_key_connectors(self):
        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch()
        async with await self._client(patches) as client:
            to_aqs = await client.put("/connectors/epa_aqs/key", json={"key": "k"}, headers=self.auth_headers1)
            token_to_airnow = await client.put(
                "/connectors/airnow/token", json={"token": _make_edl_token()}, headers=self.auth_headers1,
            )

        self.assertEqual(to_aqs.status_code, 422)
        self.assertEqual(token_to_airnow.status_code, 422)
        self.assertEqual(self.store.rows, {})
        self.airnow_validator.assert_not_awaited()

    async def test_set_airnow_key_and_disconnect_invalidate_the_airnow_injector_cache(self):
        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch()
        with patch("tta_backend.api.airnow_key_injector.invalidate") as invalidate:
            async with await self._client(patches) as client:
                await self._put_airnow(client)
                await client.delete("/connectors/airnow", headers=self.auth_headers1)

        self.assertEqual([call.args for call in invalidate.call_args_list], [("user-1",), ("user-1",)])

    async def test_airnow_key_answers_a_structured_503_when_unconfigured(self):
        patches = self._auth_patches() + self._repo_patches() + self._airnow_validator_patch()
        async with await self._client(patches, configured=False) as client:
            res = await self._put_airnow(client)

        self.assertEqual(res.status_code, 503)
        self.airnow_validator.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
