import ipaddress
import json
from typing import Any
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken

from core.settings import settings
from exceptions.app_exception import BadRequestException, InternalServerException

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
    }
)


def _parse_allowed_hosts(raw_allowlist: str | None) -> tuple[set[str], list[Any]]:
    raw = (
        raw_allowlist
        if raw_allowlist is not None
        else settings.MCP_SSRF_ALLOWED_HOSTS
    )
    hostnames: set[str] = set()
    networks: list[Any] = []
    for entry in (raw or "").split(","):
        cleaned = entry.strip().lower()
        if not cleaned:
            continue
        try:
            networks.append(ipaddress.ip_network(cleaned, strict=False))
        except ValueError:
            hostnames.add(cleaned)
    return hostnames, networks


def validate_mcp_endpoint_url(
    endpoint_url: str,
    *,
    allowed_hosts_raw: str | None = None,
) -> str:
    """Validate an MCP server endpoint URL against SSRF to localhost/private/metadata networks.

    Raises ``BadRequestException(error_code="SSRF_BLOCKED")`` if the target host or IP is
    unsafe and not explicitly allowlisted via ``MCP_SSRF_ALLOWED_HOSTS``.
    """
    cleaned = (endpoint_url or "").strip()
    if not cleaned:
        raise BadRequestException(
            message="endpoint_url is required for remote MCP servers.",
            error_code="INVALID_MCP_ENDPOINT",
        )

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise BadRequestException(
            message="MCP endpoint_url must use http or https scheme.",
            error_code="INVALID_MCP_ENDPOINT",
        )
    if not parsed.hostname:
        raise BadRequestException(
            message="MCP endpoint_url must include a valid hostname.",
            error_code="INVALID_MCP_ENDPOINT",
        )
    if parsed.username or parsed.password:
        raise BadRequestException(
            message="MCP endpoint_url must not embed inline credentials.",
            error_code="INVALID_MCP_ENDPOINT",
        )

    hostname = parsed.hostname.strip().lower().rstrip(".")
    allowed_hostnames, allowed_networks = _parse_allowed_hosts(allowed_hosts_raw)

    if hostname in allowed_hostnames:
        return cleaned

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if any(ip_obj in net for net in allowed_networks):
            return cleaned
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
        ):
            raise BadRequestException(
                message="Target MCP endpoint IP is blocked by SSRF policy.",
                error_code="SSRF_BLOCKED",
            )
        return cleaned

    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise BadRequestException(
            message="Target MCP endpoint hostname is blocked by SSRF policy.",
            error_code="SSRF_BLOCKED",
        )

    return cleaned


class MCPCredentialCipher:
    """Authenticated Fernet (AES-CBC + HMAC-SHA256) cipher for user MCP credentials at rest."""

    def __init__(
        self,
        *,
        encryption_key: str | None = None,
        key_version: str | None = None,
    ) -> None:
        raw_key = (
            encryption_key
            if encryption_key is not None
            else settings.get_secret(settings.MCP_CREDENTIAL_ENCRYPTION_KEY)
        )
        self.key_version = (
            key_version
            if key_version is not None
            else (settings.MCP_CREDENTIAL_KEY_VERSION or "v1")
        )
        self._raw_key = raw_key

    def _get_fernet(self) -> Fernet:
        if not self._raw_key:
            raise InternalServerException(
                message="MCP_CREDENTIAL_ENCRYPTION_KEY is not configured.",
                error_code="MCP_ENCRYPTION_KEY_MISSING",
            )
        try:
            return Fernet(self._raw_key.encode("utf-8"))
        except Exception as exc:
            raise InternalServerException(
                message="Invalid MCP_CREDENTIAL_ENCRYPTION_KEY format (expected Fernet base64 key).",
                error_code="MCP_ENCRYPTION_KEY_INVALID",
            ) from exc

    def encrypt_credentials(self, payload: dict[str, Any]) -> tuple[bytes, str]:
        """Serialize and encrypt a credentials dict, returning `(ciphertext_bytes, key_version)`."""
        fernet = self._get_fernet()
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return fernet.encrypt(serialized), self.key_version

    def decrypt_credentials(self, ciphertext: bytes) -> dict[str, Any]:
        """Decrypt credentials strictly in-memory for server-side outbound MCP calls."""
        fernet = self._get_fernet()
        try:
            plaintext = fernet.decrypt(ciphertext)
            data = json.loads(plaintext.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Decrypted credential payload is not a JSON object.")
            return data
        except InvalidToken as exc:
            raise InternalServerException(
                message="Failed to decrypt stored MCP credentials (key mismatch or tampered ciphertext).",
                error_code="MCP_CREDENTIAL_DECRYPT_FAILED",
            ) from exc


__all__ = ["MCPCredentialCipher", "validate_mcp_endpoint_url"]
