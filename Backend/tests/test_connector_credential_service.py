"""
tests/test_connector_credential_service.py
============================================
EdlCredentialInjector -- the injection-policy resolver bound into
bind_workspace (earthdata_mcp/workspace.py) as edl_injector. Exercises the
policy (connected ∧ unexpired), the short-TTL encrypted-row cache and its
invalidation, and the fire-and-forget/coalesced last_used_at bookkeeping --
independent of any live MCP or Postgres (repository calls are patched, same
seam test_user_connector_repository.py already proves against a fake conn).
"""
import asyncio
import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch


def _settings_with_key():
    from tta_backend.infrastructure.settings import Settings
    from cryptography.fernet import Fernet

    return Settings(connector_encryption_key=Fernet.generate_key().decode())


def _connected_row(*, expires_in=timedelta(days=1), encrypted_secret="x", status="connected"):
    return {
        "encrypted_secret": encrypted_secret,
        "expires_at": datetime.now(timezone.utc) + expires_in,
        "status": status,
    }


class ResolveTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_none_when_the_encryption_key_is_unconfigured(self):
        from tta_backend.infrastructure.settings import Settings
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(Settings(connector_encryption_key=None))

        self.assertIsNone(await injector.resolve("user-1"))

    async def test_returns_none_when_no_connector_row_exists(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=None)):
            self.assertIsNone(await injector.resolve("user-1"))

    async def test_returns_none_when_status_is_not_connected(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        row = _connected_row(status="error")
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            self.assertIsNone(await injector.resolve("user-1"))

    async def test_returns_none_when_expired(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        row = _connected_row(expires_in=timedelta(days=-1))
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            self.assertIsNone(await injector.resolve("user-1"))

    async def test_returns_the_decrypted_token_when_connected_and_unexpired(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector
        from tta_backend.infrastructure.connector_crypto import encrypt_secret, get_connector_cipher

        settings = _settings_with_key()
        encrypted = encrypt_secret(get_connector_cipher(settings), "raw-edl-token")
        row = _connected_row(encrypted_secret=encrypted)

        injector = EdlCredentialInjector(settings)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            token = await injector.resolve("user-1")

        self.assertEqual(token, "raw-edl-token")

    async def test_a_row_undecryptable_under_the_current_key_resolves_to_none_not_a_raised_error(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        row = _connected_row(encrypted_secret="not-actually-fernet-ciphertext")
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            self.assertIsNone(await injector.resolve("user-1"))


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_second_resolve_within_the_ttl_does_not_refetch(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key(), cache_ttl_seconds=60.0)
        fetch = AsyncMock(return_value=None)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch):
            await injector.resolve("user-1")
            await injector.resolve("user-1")

        self.assertEqual(fetch.call_count, 1)

    async def test_invalidate_forces_a_refetch_on_the_next_resolve(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key(), cache_ttl_seconds=60.0)
        fetch = AsyncMock(return_value=None)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch):
            await injector.resolve("user-1")
            injector.invalidate("user-1")
            await injector.resolve("user-1")

        self.assertEqual(fetch.call_count, 2)

    async def test_caching_is_scoped_per_user(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key(), cache_ttl_seconds=60.0)
        fetch = AsyncMock(return_value=None)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch):
            await injector.resolve("user-1")
            await injector.resolve("user-2")

        self.assertEqual(fetch.call_count, 2)


class MarkUsedTests(unittest.IsolatedAsyncioTestCase):
    async def test_coalesces_repeated_calls_for_the_same_user_into_one_write(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        write = AsyncMock()
        with patch("tta_backend.services.connector_credential_service.touch_last_used_at", write):
            injector.mark_used("user-1")
            injector.mark_used("user-1")
            injector.mark_used("user-1")
            await asyncio.sleep(0)  # let the fire-and-forget task(s) run

        write.assert_awaited_once_with("user-1", "earthdata")

    async def test_a_failing_write_is_swallowed_not_raised(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        write = AsyncMock(side_effect=RuntimeError("db down"))
        with patch("tta_backend.services.connector_credential_service.touch_last_used_at", write):
            injector.mark_used("user-1")  # must not raise synchronously
            await asyncio.sleep(0)

        write.assert_awaited()


class MarkInvalidTests(unittest.IsolatedAsyncioTestCase):
    async def test_flips_status_to_error_and_invalidates_the_cache(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key(), cache_ttl_seconds=60.0)
        fetch = AsyncMock(return_value=_connected_row())
        set_status = AsyncMock()
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch), \
                patch("tta_backend.services.connector_credential_service.set_connector_status", set_status):
            await injector.resolve("user-1")
            await injector.mark_invalid("user-1")
            await injector.resolve("user-1")

        set_status.assert_awaited_once_with("user-1", "earthdata", "error")
        self.assertEqual(fetch.call_count, 2)  # the second resolve refetched, not cached

    async def test_a_failing_status_write_is_swallowed_not_raised(self):
        from tta_backend.services.connector_credential_service import EdlCredentialInjector

        injector = EdlCredentialInjector(_settings_with_key())
        set_status = AsyncMock(side_effect=RuntimeError("db down"))
        with patch("tta_backend.services.connector_credential_service.set_connector_status", set_status):
            await injector.mark_invalid("user-1")  # must not raise

        set_status.assert_awaited()


class MarkUsedAcrossConnectorTypesTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_turn_using_both_connectors_records_last_use_for_each(self):
        """Coalescing is per (user, connector): a turn that injects the
        researcher's Earthdata token and their AQS key must bump both rows,
        not let the first write suppress the second."""
        from tta_backend.services.connector_credential_service import (
            AqsCredentialInjector,
            EdlCredentialInjector,
        )

        settings = _settings_with_key()
        write = AsyncMock()
        with patch("tta_backend.services.connector_credential_service.touch_last_used_at", write):
            EdlCredentialInjector(settings).mark_used("user-1")
            AqsCredentialInjector(settings).mark_used("user-1")
            await asyncio.sleep(0)

        self.assertCountEqual(
            [call.args for call in write.await_args_list],
            [("user-1", "earthdata"), ("user-1", "epa_aqs")],
        )


def _aqs_row(settings, *, secret, status="connected", expires_at=None):
    from tta_backend.infrastructure.connector_crypto import encrypt_secret, get_connector_cipher

    return {
        "encrypted_secret": encrypt_secret(get_connector_cipher(settings), secret),
        "expires_at": expires_at,
        "status": status,
    }


class AqsCredentialInjectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolves_the_users_email_and_key_from_their_epa_aqs_row(self):
        from tta_backend.services.connector_credential_service import AqsCredentialInjector

        settings = _settings_with_key()
        row = _aqs_row(settings, secret=json.dumps({"email": "me@lab.edu", "key": "my-key"}))
        fetch = AsyncMock(return_value=row)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch):
            credentials = await AqsCredentialInjector(settings).resolve_credentials("user-1")

        self.assertIsNotNone(credentials)
        assert credentials is not None
        self.assertEqual((credentials.email, credentials.key), ("me@lab.edu", "my-key"))
        fetch.assert_awaited_once_with("user-1", "epa_aqs")

    async def test_an_aqs_row_needs_no_expiry_to_be_live(self):
        """EPA AQS keys never expire, so the row is stored with expires_at
        NULL -- which the Earthdata policy treats as unusable."""
        from tta_backend.services.connector_credential_service import AqsCredentialInjector

        settings = _settings_with_key()
        row = _aqs_row(settings, secret=json.dumps({"email": "me@lab.edu", "key": "my-key"}), expires_at=None)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            self.assertIsNotNone(await AqsCredentialInjector(settings).resolve_credentials("user-1"))

    async def test_an_errored_row_resolves_to_none(self):
        from tta_backend.services.connector_credential_service import AqsCredentialInjector

        settings = _settings_with_key()
        row = _aqs_row(settings, secret=json.dumps({"email": "me@lab.edu", "key": "my-key"}), status="error")
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            self.assertIsNone(await AqsCredentialInjector(settings).resolve_credentials("user-1"))

    async def test_a_secret_that_is_not_an_email_key_pair_resolves_to_none(self):
        from tta_backend.services.connector_credential_service import AqsCredentialInjector

        settings = _settings_with_key()
        for secret in ("not json", json.dumps({"email": "me@lab.edu"}), json.dumps(["a", "b"])):
            row = _aqs_row(settings, secret=secret)
            injector = AqsCredentialInjector(settings)
            with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
                self.assertIsNone(await injector.resolve_credentials("user-1"), secret)

    async def test_mark_invalid_flips_the_epa_aqs_row_not_the_earthdata_one(self):
        from tta_backend.services.connector_credential_service import AqsCredentialInjector

        set_status = AsyncMock()
        with patch("tta_backend.services.connector_credential_service.set_connector_status", set_status):
            await AqsCredentialInjector(_settings_with_key()).mark_invalid("user-1")

        set_status.assert_awaited_once_with("user-1", "epa_aqs", "error")


class FirmsKeyInjectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_key_comes_from_the_users_firms_row_and_a_rejected_one_flips_it(self):
        from tta_backend.services.connector_credential_service import FirmsKeyInjector

        settings = _settings_with_key()
        fetch = AsyncMock(return_value=_aqs_row(settings, secret="my-map-key"))
        set_status = AsyncMock()
        module = "tta_backend.services.connector_credential_service"
        with patch(f"{module}.get_connector_secret_row", fetch), patch(f"{module}.set_connector_status", set_status):
            injector = FirmsKeyInjector(settings)
            self.assertEqual(await injector.resolve_key("user-1"), "my-map-key")
            await injector.mark_invalid("user-1")

        fetch.assert_awaited_once_with("user-1", "firms")
        set_status.assert_awaited_once_with("user-1", "firms", "error")


class AirNowKeyInjectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolves_the_users_bare_key_from_their_airnow_row(self):
        from tta_backend.services.connector_credential_service import AirNowKeyInjector

        settings = _settings_with_key()
        fetch = AsyncMock(return_value=_aqs_row(settings, secret="my-airnow-key"))
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch):
            key = await AirNowKeyInjector(settings).resolve_key("user-1")

        self.assertEqual(key, "my-airnow-key")
        fetch.assert_awaited_once_with("user-1", "airnow")

    async def test_a_row_without_expiry_is_live(self):
        from tta_backend.services.connector_credential_service import AirNowKeyInjector

        settings = _settings_with_key()
        row = _aqs_row(settings, secret="k", expires_at=None)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
            self.assertEqual(await AirNowKeyInjector(settings).resolve_key("user-1"), "k")

    async def test_no_row_or_an_errored_row_resolves_to_none(self):
        from tta_backend.services.connector_credential_service import AirNowKeyInjector

        settings = _settings_with_key()
        errored = _aqs_row(settings, secret="k", status="error")
        for row in (None, errored):
            with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", AsyncMock(return_value=row)):
                self.assertIsNone(await AirNowKeyInjector(settings).resolve_key("user-1"))

    async def test_invalidate_drops_the_cached_row(self):
        from tta_backend.services.connector_credential_service import AirNowKeyInjector

        settings = _settings_with_key()
        fetch = AsyncMock(side_effect=[_aqs_row(settings, secret="old"), None])
        injector = AirNowKeyInjector(settings)
        with patch("tta_backend.services.connector_credential_service.get_connector_secret_row", fetch):
            self.assertEqual(await injector.resolve_key("user-1"), "old")
            self.assertEqual(await injector.resolve_key("user-1"), "old")
            injector.invalidate("user-1")
            self.assertIsNone(await injector.resolve_key("user-1"))

        self.assertEqual(fetch.await_count, 2)

    async def test_mark_invalid_flips_the_airnow_row(self):
        from tta_backend.services.connector_credential_service import AirNowKeyInjector

        set_status = AsyncMock()
        with patch("tta_backend.services.connector_credential_service.set_connector_status", set_status):
            await AirNowKeyInjector(_settings_with_key()).mark_invalid("user-1")

        set_status.assert_awaited_once_with("user-1", "airnow", "error")


if __name__ == "__main__":
    unittest.main()
