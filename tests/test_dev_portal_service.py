"""Tests for DeveloperPortalService — identity CRUD, prepare/apply, diff, validation."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from keboola_agent_cli.errors import ErrorCode, KeboolaApiError
from keboola_agent_cli.models import DeveloperPortalIdentity
from keboola_agent_cli.services.dev_portal_service import DeveloperPortalService


@pytest.fixture
def fake_client():
    mock = MagicMock()
    # Make the mock a self-returning context manager so that
    # `with factory(ident) as client:` binds `client` to the same object
    # we configure side_effects on, not to a child MagicMock.
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


@pytest.fixture
def service(config_store, fake_client):
    def factory(identity):
        return fake_client

    return DeveloperPortalService(config_store=config_store, client_factory=factory)


class TestIdentityCrud:
    def test_add_and_list(self, service, fake_client):
        # add_identity also runs verify (login probe).
        fake_client.list_apps.return_value = []
        ident = DeveloperPortalIdentity(username="u", password="p")
        service.add_identity("alpha", ident)
        result = service.list_identities()
        assert "alpha" in result
        assert result["alpha"].username == "u"

    def test_add_verify_failure_does_not_persist(self, service, fake_client, config_store):
        fake_client._ensure_authenticated.side_effect = KeboolaApiError(
            message="bad creds",
            error_code=ErrorCode.DP_LOGIN_FAILED,
        )
        ident = DeveloperPortalIdentity(username="u", password="bad")
        with pytest.raises(KeboolaApiError) as exc:
            service.add_identity("alpha", ident)
        assert exc.value.error_code == ErrorCode.DP_LOGIN_FAILED
        assert config_store.load().dev_portal_identities == {}

    def test_use_sets_default(self, service, fake_client, config_store):
        fake_client._ensure_authenticated.return_value = None
        ident = DeveloperPortalIdentity(username="u", password="p")
        service.add_identity("alpha", ident)
        service.add_identity("beta", ident)
        service.use_identity("beta")
        assert config_store.load().default_dev_portal_identity == "beta"

    def test_remove(self, service, fake_client, config_store):
        fake_client._ensure_authenticated.return_value = None
        ident = DeveloperPortalIdentity(username="u", password="p")
        service.add_identity("alpha", ident)
        service.remove_identity("alpha")
        assert "alpha" not in config_store.load().dev_portal_identities


class TestReadsAndPrepareApply:
    def _setup(self, service, fake_client):
        fake_client._ensure_authenticated.return_value = None
        ident = DeveloperPortalIdentity(username="u", password="p")
        service.add_identity("alpha", ident)

    def test_list_apps(self, service, fake_client):
        self._setup(service, fake_client)
        fake_client.list_apps.return_value = [{"id": "ex-a"}]
        assert service.list_apps("alpha", "keboola") == [{"id": "ex-a"}]
        fake_client.list_apps.assert_called_with("keboola")

    def test_get_app(self, service, fake_client):
        self._setup(service, fake_client)
        fake_client.get_app.return_value = {"id": "ex-a", "name": "Hello"}
        assert service.get_app("alpha", "keboola", "keboola.ex-a")["name"] == "Hello"

    def test_prepare_create_requires_id_name_type(self, service, fake_client):
        self._setup(service, fake_client)
        with pytest.raises(KeboolaApiError, match="payload must include 'id'"):
            service.prepare_create("alpha", "keboola", {"name": "F", "type": "extractor"})

    def test_prepare_create_rejects_banned_words_in_name(self, service, fake_client):
        self._setup(service, fake_client)
        with pytest.raises(KeboolaApiError, match="must not contain"):
            service.prepare_create(
                "alpha",
                "keboola",
                {"id": "x", "name": "Foo extractor", "type": "extractor"},
            )

    def test_prepare_patch_diff(self, service, fake_client):
        self._setup(service, fake_client)
        fake_client.get_app.return_value = {
            "id": "ex-a",
            "name": "Old",
            "shortDescription": "same",
        }
        pending = service.prepare_patch(
            "alpha",
            "keboola",
            "keboola.ex-a",
            {"name": "New", "shortDescription": "same"},
        )
        keys = {d.key for d in pending.diff}
        assert keys == {"name"}  # shortDescription unchanged is filtered out
        assert pending.diff[0].current == "Old"
        assert pending.diff[0].new == "New"

    def test_apply_patch_calls_client(self, service, fake_client):
        self._setup(service, fake_client)
        fake_client.get_app.return_value = {"id": "ex-a", "name": "Old"}
        fake_client.patch_app.return_value = {"id": "ex-a", "name": "New"}
        pending = service.prepare_patch("alpha", "keboola", "keboola.ex-a", {"name": "New"})
        result = service.apply(pending)
        assert result["name"] == "New"
        fake_client.patch_app.assert_called_with("keboola", "keboola.ex-a", {"name": "New"})

    def test_bearer_cached_across_prepare_and_apply(self, service, fake_client, config_store):
        """prepare_patch + apply must NOT re-trigger login (and therefore MFA).

        Regression guard: a previous version opened a fresh client for each
        operation, so MFA-protected identities prompted the user for the code
        twice -- once for the diff fetch, once for the actual PATCH. The
        bearer cache on the service primes the apply-stage client so login
        runs only once per kbagent invocation per identity.
        """
        # Identity with a fresh fake client; bearer initially None.
        from unittest.mock import MagicMock

        from keboola_agent_cli.models import DeveloperPortalIdentity

        ident = DeveloperPortalIdentity(username="u", password="p")
        # Make a NEW service so bearer cache starts empty.
        client1 = MagicMock()
        client1.__enter__ = MagicMock(return_value=client1)
        client1.__exit__ = MagicMock(return_value=None)
        client1.bearer = "Bearer-after-login"
        client1.get_app.return_value = {"id": "ex-a", "name": "Old"}

        client2 = MagicMock()
        client2.__enter__ = MagicMock(return_value=client2)
        client2.__exit__ = MagicMock(return_value=None)
        # client2 starts un-primed; we expect prime_bearer to be called on it.
        client2.bearer = "Bearer-after-login"
        client2.patch_app.return_value = {"id": "ex-a", "name": "New"}

        clients = iter([client1, client2])
        from keboola_agent_cli.services.dev_portal_service import DeveloperPortalService

        svc = DeveloperPortalService(
            config_store=config_store, client_factory=lambda _i: next(clients)
        )
        # Manually persist identity (skip verify-on-add).
        config_store.add_dev_portal_identity("alpha", ident)

        pending = svc.prepare_patch("alpha", "keboola", "keboola.ex-a", {"name": "New"})
        svc.apply(pending)

        # The second client must have been primed with the bearer obtained
        # by the first -- proving no re-login (and so no second MFA prompt).
        client2.prime_bearer.assert_called_once_with("Bearer-after-login")

    def test_prepare_patch_vendor_role_rejects_admin_only_fields(
        self, service, fake_client, config_store
    ):
        """Vendor-role identity + admin-only field => fail-fast with switch-to-admin guidance."""
        fake_client._ensure_authenticated.return_value = None
        ident = DeveloperPortalIdentity(username="u", password="p", role_hint="vendor")
        service.add_identity("vendor-alpha", ident)
        with pytest.raises(KeboolaApiError) as exc:
            service.prepare_patch(
                "vendor-alpha",
                "keboola",
                "keboola.ex-a",
                {"name": "New", "complexity": "easy", "categories": ["x"]},
            )
        assert exc.value.error_code == ErrorCode.VALIDATION_ERROR
        # Names every offending field so user knows what to remove or switch over.
        assert "complexity" in str(exc.value)
        assert "categories" in str(exc.value)
        # Tells the user how to fix it.
        assert "admin" in str(exc.value).lower()
        # No portal call happened (we failed before get_app).
        fake_client.get_app.assert_not_called()

    def test_prepare_patch_admin_role_allows_admin_only_fields(
        self, service, fake_client, config_store
    ):
        """Admin-role identity bypasses the preflight; the client routes to /admin/apps."""
        fake_client._ensure_authenticated.return_value = None
        ident = DeveloperPortalIdentity(username="a", password="p", role_hint="admin")
        service.add_identity("admin-bob", ident)
        fake_client.get_app.return_value = {"id": "ex-a", "complexity": None}
        pending = service.prepare_patch(
            "admin-bob", "keboola", "keboola.ex-a", {"complexity": "easy"}
        )
        # Diff was computed (preflight didn't raise).
        keys = {d.key for d in pending.diff}
        assert keys == {"complexity"}

    def test_prepare_publish_missing_fields(self, service, fake_client):
        self._setup(service, fake_client)
        fake_client.get_app.return_value = {
            "id": "ex-a",
            "name": "Foo",
            "type": "extractor",
            # missing icon, repository, descriptions, license, docs
        }
        with pytest.raises(KeboolaApiError) as exc:
            service.prepare_publish("alpha", "keboola", "keboola.ex-a")
        assert exc.value.error_code == ErrorCode.DP_PUBLISH_REQUIREMENTS_MISSING
        assert "icon" in str(exc.value)
