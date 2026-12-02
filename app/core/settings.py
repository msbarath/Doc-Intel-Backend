from __future__ import annotations

import ipaddress
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    PostgresDsn,
    RedisDsn,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


def parse_trusted_proxies(raw: str) -> list[str]:
    """Validate the ``APP__TRUSTED_PROXIES`` allowlist.

    Args:
        raw: Comma-separated IPs or CIDRs (empty means trust none).

    Returns:
        Cleaned list of entries (``"*"`` passes through only when it is the
        sole entry and the operator explicitly opts into trusting any proxy).

    Raises:
        ValueError: If any entry is not a valid IP/CIDR.
    """
    entries = [part.strip() for part in (raw or "").split(",") if part.strip()]
    if entries == ["*"]:
        return entries
    for entry in entries:
        if entry == "*":
            raise ValueError(
                "APP__TRUSTED_PROXIES mixes '*' with specific entries; "
                "use '*' alone or an explicit IP/CIDR list"
            )
        try:
            ipaddress.ip_network(entry, strict=False)
        except ValueError as exc:
            raise ValueError(f"Invalid trusted proxy entry {entry!r}: not an IP/CIDR") from exc
    return entries


class Environment(StrEnum):
    LOCAL = "local"
    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Algorithm(StrEnum):
    HS256 = "HS256"
    HS384 = "HS384"
    HS512 = "HS512"


class AppConfig(BaseModel):
    app_name: str = Field(
        default="Intelligent Document Intelligence & Research Assistant",
        description="Human-readable application name displayed in logs and metadata.",
    )
    env: Environment = Field(
        default=Environment.LOCAL,
        description="Deployment environment. Controls security strictness and debug behavior.",
    )
    debug: bool = Field(
        default=False,
        description=(
            "Enable debug mode (tracebacks in responses, verbose logging). Forbidden in production."
        ),
    )
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Minimum severity level for log records to be emitted.",
    )
    api_v1_prefix: str = Field(
        default="/api/v1",
        description="URL prefix for all v1 API routes.",
        pattern=r"^/[a-zA-Z0-9/_-]*$",
    )
    host: str = Field(
        default="0.0.0.0",  # noqa: S104 - containers must bind all interfaces; external access is gated by infra/nginx + firewall, not the bind address.
        description="Network interface the API server binds to.",
    )
    port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        description="TCP port the API server listens on.",
    )
    standalone: bool = Field(
        default=False,
        description=(
            "Zero-dependency single-process mode: SQLite + file-based Qdrant + "
            "filesystem object storage + in-process background jobs. Enabled by "
            "the one-click launcher; docker-compose deployments leave this false."
        ),
    )
    data_dir: str = Field(
        default="./data",
        min_length=1,
        description=(
            "Filesystem root for standalone mode (SQLite file, Qdrant data, "
            "object files). Ignored unless standalone is true."
        ),
    )
    frontend_url: str | None = Field(
        default=None,
        description=(
            "Public frontend origin (e.g. https://app.example.com) used for "
            "OAuth redirects on split hosting. Unset means same-origin "
            "(standalone serves UI + API together)."
        ),
    )

    @field_validator("frontend_url")
    @classmethod
    def _validate_frontend_url(cls, v: str | None) -> str | None:
        """Require an absolute http(s) origin when the frontend URL is set."""
        if v is None:
            return None
        clean = v.strip().rstrip("/")
        if not (clean.startswith("http://") or clean.startswith("https://")):
            raise ValueError("app.frontend_url must be an absolute http(s) URL")
        return clean

    trusted_proxies: str = Field(
        default="",
        description=(
            "Comma-separated IPs/CIDRs trusted to supply X-Forwarded-For/Proto "
            "proxy headers (e.g. '10.0.0.0/8,172.16.0.0/12'). Empty (default) "
            "trusts NO proxy headers: client IPs come from the direct TCP "
            "peer, so clients cannot spoof rate-limit identity or audit logs. "
            "Set explicitly on hosted deployments behind a known reverse "
            "proxy (Render); standalone loopback needs no entry."
        ),
    )

    @field_validator("trusted_proxies")
    @classmethod
    def _validate_trusted_proxies(cls, v: str) -> str:
        """Fail fast on malformed proxy allowlists (typos fail closed)."""
        parse_trusted_proxies(v or "")
        return (v or "").strip()


class PostgresConfig(BaseModel):
    dsn: PostgresDsn = Field(
        ...,
        description="Full PostgreSQL connection DSN of the form postgresql+asyncpg://user:pass@host:port/db.",
    )
    min_pool_size: int = Field(
        default=5,
        ge=0,
        le=100,
        description="Minimum number of persistent connections kept in the pool.",
    )
    max_pool_size: int = Field(
        default=20,
        ge=1,
        le=500,
        description="Maximum number of concurrent connections allowed in the pool.",
    )
    pool_timeout: int = Field(
        default=30,
        ge=1,
        le=600,
        description="Seconds to wait for a pool connection before raising TimeoutError.",
    )

    @field_validator("max_pool_size")
    @classmethod
    def _max_ge_min(cls, v: int, info: Any) -> int:
        min_val = info.data.get("min_pool_size", 0)
        if v < min_val:
            raise ValueError(f"max_pool_size ({v}) must be >= min_pool_size ({min_val})")
        return v


class RedisConfig(BaseModel):
    dsn: RedisDsn = Field(
        ...,
        description="Full Redis connection DSN of the form redis://[:password@]host:port/db.",
    )
    pool_size: int = Field(
        default=50,
        ge=1,
        le=1000,
        description="Maximum number of concurrent Redis connections in the pool.",
    )


class QdrantConfig(BaseModel):
    host: str = Field(
        ...,
        min_length=1,
        description="Hostname or IP address of the Qdrant vector database server.",
    )
    port: int = Field(
        default=6333,
        ge=1,
        le=65535,
        description="TCP port the Qdrant gRPC/HTTP server listens on.",
    )
    collection_prefix: str = Field(
        default="",
        description=(
            "Optional prefix prepended to every Qdrant collection name for multi-tenant isolation."
        ),
    )
    https: bool = Field(
        default=False,
        description="Whether to use TLS (HTTPS) when connecting to Qdrant.",
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="Optional API key for authenticating with a managed Qdrant cluster.",
    )


class S3Config(BaseModel):
    endpoint: str = Field(
        ...,
        min_length=1,
        description=(
            "S3-compatible endpoint host (e.g., minio.example.com:9000). "
            "Scheme is derived from S3__SECURE."
        ),
    )
    access_key: SecretStr = Field(
        ...,
        description="Access key ID for authenticating with the S3-compatible service.",
    )
    secret_key: SecretStr = Field(
        ...,
        description="Secret access key for authenticating with the S3-compatible service.",
    )
    secure: bool = Field(
        default=False,
        description="Whether to use TLS (HTTPS) for S3 connections.",
    )
    bucket_name: str = Field(
        ...,
        min_length=3,
        max_length=63,
        description="Name of the S3 bucket where documents and artifacts are stored.",
        pattern=r"^[a-z0-9][a-z0-9.-]*[a-z0-9]$",
    )
    region: str | None = Field(
        default=None,
        description="Optional AWS region. Required for AWS S3, typically unused for MinIO.",
    )


class AuthConfig(BaseModel):
    jwt_secret: SecretStr = Field(
        ...,
        min_length=32,
        description=(
            "Symmetric key used to sign and verify JWT tokens. MUST be at least 32 random bytes."
        ),
    )
    access_token_expire_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description="Lifetime of short-lived access tokens, in minutes.",
    )
    refresh_token_expire_days: int = Field(
        default=7,
        ge=1,
        le=365,
        description=(
            "Lifetime of long-lived refresh tokens, in days, when Remember Me "
            "is checked (persistent login)."
        ),
    )
    refresh_token_expire_days_session: int = Field(
        default=1,
        ge=1,
        le=365,
        description=(
            "Lifetime of refresh tokens, in days, when Remember Me is NOT "
            "checked. Must be <= refresh_token_expire_days. The cookie is "
            "additionally issued as a browser session cookie (no Max-Age) so "
            "closing the browser ends the session; the JWT expiry is the "
            "server-side backstop."
        ),
    )
    password_reset_expire_minutes: int = Field(
        default=60,
        ge=15,
        le=1440,
        description=("Lifetime of single-use password-reset tokens, in minutes."),
    )
    algorithm: Algorithm = Field(
        default=Algorithm.HS256,
        description="JWT signing algorithm. HS256 (HMAC-SHA256) by default for symmetric signing.",
    )
    argon2_time_cost: int = Field(
        default=2,
        ge=1,
        description="Argon2id time cost parameter (iterations). Higher = slower but more secure.",
    )
    argon2_memory_cost_kib: int = Field(
        default=19456,
        ge=8192,
        description="Argon2id memory cost in KiB. Default ~19 MiB.",
    )
    argon2_parallelism: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Argon2id parallelism factor (lanes/threads).",
    )
    refresh_cookie_name: str = Field(
        default="docintel_refresh",
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="httpOnly refresh-cookie name. Refresh JWT lives here, never in JS.",
    )
    cookie_samesite: Literal["lax", "strict", "none"] = Field(
        default="lax",
        description=(
            "SameSite mode for the refresh cookie. 'lax' for same-origin "
            "(standalone); 'none' (requires Secure/HTTPS) for split hosting "
            "where the UI and API are cross-site (Netlify + Render)."
        ),
    )
    cookie_secure: bool | None = Field(
        default=None,
        description=(
            "Secure flag for the refresh cookie. None (default) auto-resolves: "
            "True in staging/prod (HTTPS), False in local/dev (plain HTTP)."
        ),
    )
    cookie_domain: str | None = Field(
        default=None,
        min_length=1,
        description="Optional cookie Domain (e.g. example.com for subdomains). None = host-only.",
    )

    @field_validator("cookie_samesite", mode="before")
    @classmethod
    def _normalize_samesite(cls, v: object) -> object:
        """Accept any case for the SameSite mode ('Lax' -> 'lax')."""
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @model_validator(mode="after")
    def _session_ttl_lte_remember_ttl(self) -> AuthConfig:
        """The unchecked (session) TTL must never exceed the Remember-Me TTL."""
        if self.refresh_token_expire_days_session > self.refresh_token_expire_days:
            raise ValueError(
                "auth.refresh_token_expire_days_session must be <= auth.refresh_token_expire_days"
            )
        return self

    @field_validator("jwt_secret")
    @classmethod
    def _reject_placeholder_secret(cls, v: SecretStr) -> SecretStr:
        """Refuse obvious placeholder secrets (not just short ones)."""
        raw = v.get_secret_value()
        lowered = raw.strip().lower()
        markers = (
            "change_me",
            "changeme",
            "change-me",
            "placeholder",
            "replace_me",
            "replace-me",
            "your_secret",
            "your-secret",
            "insecure",
            "password123",
            "secret123",
            "todo",
        )
        if any(marker in lowered for marker in markers):
            raise ValueError(
                "auth.jwt_secret looks like a placeholder; generate a random "
                'value with: python -c "import secrets; print(secrets.token_hex(32))"'
            )
        return v


class CORSConfig(BaseModel):
    allowed_origins: list[str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://localhost:8080",
            "http://localhost:8000",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:8080",
            "http://127.0.0.1:8000",
        ],
        description="Explicit list of origins permitted by CORS. Wildcards are discouraged.",
    )

    @field_validator("allowed_origins")
    @classmethod
    def _no_wildcard_default_origin(cls, v: list[str]) -> list[str]:
        if "*" in v and len(v) > 1:
            raise ValueError(
                "allowed_origins contains '*' alongside specific origins; "
                "use either '*' alone or an explicit list"
            )
        if "*" in v:
            raise ValueError(
                "allowed_origins must not contain '*': enumerate explicit origins "
                "instead (wildcard origins are incompatible with credentialed CORS)"
            )
        return v


class RateLimitConfig(BaseModel):
    default_requests_per_minute: int = Field(
        default=60,
        ge=1,
        le=10000,
        description="Default per-client requests per minute for non-specialized routes.",
    )
    upload_requests_per_minute: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Per-client requests per minute for document upload endpoints.",
    )
    auth_requests_per_minute: int = Field(
        default=5,
        ge=1,
        le=1000,
        description="Per-client requests per minute for login/token endpoints.",
    )


class FileUploadConfig(BaseModel):
    max_upload_size_mb: int = Field(
        default=2048,
        ge=1,
        le=20480,
        description=(
            "Maximum permitted upload size per file, in megabytes. Default 2048 MB (2 GB); "
            "cap 20480 MB (20 GB). Direct uploads stream to disk (no RAM buffering); "
            "huge files should use presigned S3 PUT (POST /documents/presign) so the API "
            "never proxies bytes. Raise FILE_UPLOAD__MAX_UPLOAD_SIZE_MB only with host "
            "disk/RAM and reverse-proxy limits in mind."
        ),
    )
    allowed_extensions: list[str] = Field(
        default=[
            "pdf",
            "docx",
            "txt",
            "png",
            "jpg",
            "jpeg",
            "tiff",
            "tif",
        ],
        description="Lowercase file extensions (without leading dot) accepted for upload.",
    )
    presigned_url_expires_seconds: int = Field(
        default=3600,
        ge=60,
        le=7200,
        description=(
            "Lifetime of presigned S3 PUT URLs issued by POST /documents/presign, "
            "in seconds. The Complete step re-validates size/magic regardless."
        ),
    )

    @field_validator("allowed_extensions")
    @classmethod
    def _normalize_extensions(cls, v: list[str]) -> list[str]:
        normalized = []
        for ext in v:
            clean = ext.lower().lstrip(".")
            if not clean:
                raise ValueError("allowed_extensions contains an empty entry")
            normalized.append(clean)
        seen: set[str] = set()
        for ext in normalized:
            if ext in seen:
                raise ValueError(f"Duplicate extension in allowed_extensions: {ext}")
            seen.add(ext)
        return normalized


class LLMConfig(BaseModel):
    provider: str = Field(
        default="groq",
        description="LLM backend name. Supported: 'groq' only.",
    )
    model: str = Field(
        default="openai/gpt-oss-120b",
        min_length=1,
        description="Groq model identifier for grounded answering.",
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="Groq API key (gsk_...). When unset, grounded answering is unavailable.",
    )
    base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        min_length=1,
        description="Base URL for the Groq OpenAI-compatible endpoint.",
    )
    timeout_seconds: float = Field(
        default=60.0,
        ge=5.0,
        le=300.0,
        description="HTTP timeout for LLM API calls, in seconds.",
    )
    max_tokens: int = Field(
        default=1024,
        ge=64,
        le=8192,
        description="Maximum completion tokens per grounded answer.",
    )

    @field_validator("provider")
    @classmethod
    def _normalize_provider(cls, v: str) -> str:
        """Normalize and validate the LLM backend name."""
        clean = v.strip().lower()
        if clean != "groq":
            raise ValueError("llm.provider must be 'groq'")
        return clean

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, v: str) -> str:
        """Strip trailing slashes so URL joining is predictable."""
        clean = v.strip().rstrip("/")
        if not clean:
            raise ValueError("llm.base_url must be non-empty")
        return clean


class MailConfig(BaseModel):
    provider: Literal["dev-inbox", "smtp", "none"] = Field(
        default="dev-inbox",
        description=(
            "Password-reset mail delivery backend. 'dev-inbox' writes the "
            "reset artifact to a server-side development inbox file "
            "(standalone/dev only — staging/prod refuse to start with it). "
            "'smtp' sends real email via SMTP__* credentials. 'none' "
            "disables password reset (endpoints return 503)."
        ),
    )
    reset_url_base: str = Field(
        default="http://localhost:5173/reset-password",
        min_length=1,
        description=(
            "Absolute frontend URL of the reset-password page (without query "
            "string); the reset token is appended as ?token=...."
        ),
    )
    smtp_host: str | None = Field(
        default=None,
        description="SMTP server hostname (required when provider is 'smtp').",
    )
    smtp_port: int = Field(
        default=587,
        ge=1,
        le=65535,
        description="SMTP server port (587 submission with STARTTLS by default).",
    )
    smtp_username: str | None = Field(
        default=None,
        description="SMTP auth username (optional; unset means no auth).",
    )
    smtp_password: SecretStr | None = Field(
        default=None,
        description="SMTP auth password (optional; unset means no auth).",
    )
    smtp_from: str | None = Field(
        default=None,
        description="Envelope From address for reset mail (required for 'smtp').",
    )
    smtp_use_tls: bool = Field(
        default=True,
        description="Upgrade the SMTP connection with STARTTLS before auth.",
    )

    @field_validator("reset_url_base")
    @classmethod
    def _validate_reset_url_base(cls, v: str) -> str:
        """Require an absolute http(s) page URL for reset links."""
        clean = v.strip().rstrip("/")
        if not (clean.startswith("http://") or clean.startswith("https://")):
            raise ValueError("mail.reset_url_base must be an absolute http(s) URL")
        return clean

    @model_validator(mode="after")
    def _smtp_requires_host_and_from(self) -> MailConfig:
        if self.provider == "smtp" and (not self.smtp_host or not self.smtp_from):
            raise ValueError("mail.provider='smtp' requires mail.smtp_host and mail.smtp_from")
        return self


class GoogleOAuthConfig(BaseModel):
    client_id: str | None = Field(
        default=None,
        description="Google OAuth2 client ID (unset disables Google sign-in).",
    )
    client_secret: SecretStr | None = Field(
        default=None,
        description="Google OAuth2 client secret (unset disables Google sign-in).",
    )
    redirect_uri: str | None = Field(
        default=None,
        description=(
            "Absolute backend callback URL registered in Google Cloud "
            "console, e.g. https://api.example.com/api/v1/auth/google/callback."
        ),
    )
    post_login_redirect: str = Field(
        default="/",
        description=(
            "Where the backend redirects after a successful Google sign-in. "
            "Must be a same-origin path (OAuth callback validates it)."
        ),
    )

    @field_validator("redirect_uri")
    @classmethod
    def _validate_redirect_uri(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not (clean.startswith("https://") or clean.startswith("http://localhost")):
            raise ValueError(
                "google.redirect_uri must be https (http allowed for localhost dev only)"
            )
        return clean

    @field_validator("post_login_redirect")
    @classmethod
    def _validate_post_login_redirect(cls, v: str) -> str:
        clean = v.strip() or "/"
        if not clean.startswith("/") or clean.startswith("//"):
            raise ValueError("google.post_login_redirect must be a same-origin path")
        return clean

    @property
    def enabled(self) -> bool:
        """True only when all Google credentials are configured."""
        return bool(self.client_id and self.client_secret and self.redirect_uri)


class MetricsConfig(BaseModel):
    require_auth_in_prod: bool = Field(
        default=True,
        description=(
            "When true (default), GET /metrics requires an admin bearer token "
            "in staging/prod so request counters are not publicly exposed. "
            "Local/dev and standalone single-node mode keep it public for "
            "zero-config scraping. Reverse proxies should additionally "
            "allowlist scraper IPs."
        ),
    )


class Settings(BaseSettings):
    """Root application settings loaded from environment variables and .env file.

    All values are validated at import time; a missing or invalid required
    variable raises a ValidationError and prevents the application from
    starting. Field docstrings describe runtime behaviour for operators.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_nested_delimiter="__",
        # ignore (not forbid): hosted platforms inject unrelated vars
        # (PORT, RENDER_*, etc.) which must not fail startup.
        extra="ignore",
    )

    app: AppConfig = Field(default_factory=AppConfig)
    postgres: PostgresConfig
    redis: RedisConfig
    qdrant: QdrantConfig
    s3: S3Config
    auth: AuthConfig
    cors: CORSConfig = Field(default_factory=CORSConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    file_upload: FileUploadConfig = Field(default_factory=FileUploadConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    mail: MailConfig = Field(default_factory=MailConfig)
    google: GoogleOAuthConfig = Field(default_factory=GoogleOAuthConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    @model_validator(mode="after")
    def _forbid_debug_in_production(self) -> Settings:
        if self.app.env == Environment.PROD and self.app.debug:
            raise ValueError("app.debug must be False when app.env is 'prod'")
        return self

    @model_validator(mode="after")
    def _reject_placeholder_secrets_in_prod(self) -> Settings:
        """Refuse staging/prod startup when secrets still carry placeholders."""
        if self.app.env not in (Environment.STAGING, Environment.PROD):
            return self
        candidates = {
            "auth.jwt_secret": self.auth.jwt_secret.get_secret_value(),
            "s3.secret_key": self.s3.secret_key.get_secret_value(),
            "s3.access_key": self.s3.access_key.get_secret_value(),
            "postgres.dsn": str(self.postgres.dsn),
            "redis.dsn": str(self.redis.dsn),
        }
        for name, value in candidates.items():
            if "change_me" in value.strip().lower():
                raise ValueError(
                    f"{name} still contains a 'change_me' placeholder; refusing "
                    f"to start in {self.app.env.value}"
                )
        return self

    @model_validator(mode="after")
    def _cors_restrictions_for_non_prod(self) -> Settings:
        if self.app.env in (Environment.STAGING, Environment.PROD):
            for origin in self.cors.allowed_origins:
                normalized = origin.strip().rstrip("/")
                if normalized == "*":
                    raise ValueError(
                        "cors.allowed_origins must not contain '*' wildcard in "
                        f"{self.app.env.value}: enumerate explicit origins instead"
                    )
                if "localhost" in origin or "127.0.0.1" in origin:
                    raise ValueError(
                        "cors.allowed_origins contains localhost/127.0.0.1 origin "
                        f"'{origin}' which is forbidden in {self.app.env.value}"
                    )
        return self

    @model_validator(mode="after")
    def _dev_mail_forbidden_outside_local(self) -> Settings:
        if self.app.env in (Environment.STAGING, Environment.PROD):
            if self.mail.provider == "dev-inbox":
                raise ValueError(
                    f"mail.provider='dev-inbox' is forbidden in {self.app.env.value}: "
                    "use 'smtp' (with SMTP__* credentials) or 'none'"
                )
        return self

    @model_validator(mode="after")
    def _cookie_samesite_requires_secure(self) -> Settings:
        from .cookies import cookie_secure_effective

        if self.auth.cookie_samesite == "none" and not cookie_secure_effective(self):
            raise ValueError(
                "auth.cookie_samesite='none' requires a Secure cookie: set "
                "auth.cookie_secure=true (and serve over HTTPS)"
            )
        return self

    @property
    def is_production(self) -> bool:
        return self.app.env == Environment.PROD

    @property
    def is_local(self) -> bool:
        return self.app.env == Environment.LOCAL


def get_settings() -> Settings:
    """Load and validate application settings from the environment.

    Raises:
        SystemExit: If any required variable is missing or invalid. The
            application must refuse to start rather than fail later at
            request time.
    """
    try:
        # Pydantic-settings populates required nested models from the
        # environment; mypy cannot see that, hence the ignore.
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise SystemExit(f"Invalid application settings: {exc}") from None


_cached_settings: Settings | None = None


def get_settings_cached() -> Settings:
    """Return a process-wide cached :class:`Settings` instance."""
    global _cached_settings
    if _cached_settings is None:
        _cached_settings = get_settings()
    return _cached_settings


__all__ = ["Environment", "LogLevel", "Settings", "get_settings", "get_settings_cached"]
