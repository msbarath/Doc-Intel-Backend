"""Object helpers for document bytes (S3/MinIO or standalone filesystem)."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from ..core.exceptions import DependencyError
from ..core.settings import Settings
from ..db.session import get_s3_client, standalone_data_dir

logger = logging.getLogger(__name__)


def _objects_dir(settings: Settings) -> Path:
    """Filesystem object-store root for standalone mode (created on demand)."""
    objects_dir = standalone_data_dir(settings) / "objects"
    objects_dir.mkdir(parents=True, exist_ok=True)
    return objects_dir


def _local_path(settings: Settings, key: str) -> Path:
    """Resolve a storage key to a filesystem path, contained in the store root."""
    root = _objects_dir(settings)
    candidate = (root / key).resolve()
    if candidate != root and root not in candidate.parents:
        raise DependencyError(message="Invalid object key")
    return candidate


def build_object_key(*, extension: str) -> str:
    """Build a randomized, extension-preserving S3 object key.

    Args:
        extension: Lowercase extension without a leading dot.

    Returns:
        Key of the form ``documents/<uuid4>.<ext>``.
    """
    return f"documents/{uuid.uuid4().hex}.{extension}"


def ensure_bucket(settings: Settings) -> None:
    """Create the configured bucket if it does not exist.

    In standalone mode this creates the filesystem store directory instead.

    Raises:
        DependencyError: If S3/MinIO is unreachable.
    """
    if settings.app.standalone:
        try:
            _objects_dir(settings)
            return
        except DependencyError:
            raise
        except Exception as exc:
            raise DependencyError(message="Object storage is unavailable") from exc
    try:
        client = get_s3_client(settings)
        try:
            client.head_bucket(Bucket=settings.s3.bucket_name)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchBucket", "NotFound"}:
                client.create_bucket(Bucket=settings.s3.bucket_name)
            else:
                raise
    except DependencyError:
        raise
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 bucket check failed", exc_info=exc)
        raise DependencyError(message="Object storage is unavailable") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during bucket check", exc_info=exc)
        raise DependencyError(message="Object storage is unavailable") from exc


def put_bytes(settings: Settings, *, key: str, data: bytes, content_type: str) -> None:
    """Upload raw bytes to the configured bucket (or standalone store).

    S3 writes use SSE-S3 at rest. For huge objects prefer :func:`put_file`
    (streams from disk, no RAM buffering).

    Raises:
        DependencyError: If the upload fails.
    """
    if settings.app.standalone:
        try:
            path = _local_path(settings, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return
        except DependencyError:
            raise
        except Exception as exc:
            logger.warning("Filesystem store write failed", exc_info=exc)
            raise DependencyError(message="Object storage upload failed") from exc
    try:
        client = get_s3_client(settings)
        client.put_object(
            Bucket=settings.s3.bucket_name,
            Key=key,
            Body=data,
            ContentType=content_type,
            ServerSideEncryption="AES256",
        )
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 upload failed", exc_info=exc)
        raise DependencyError(message="Object storage upload failed") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during upload", exc_info=exc)
        raise DependencyError(message="Object storage upload failed") from exc


def put_file(settings: Settings, *, key: str, path: str, content_type: str) -> None:
    """Stream a local file to the object store without loading it into RAM.

    Args:
        settings: Validated app settings.
        key: Destination object key.
        path: Local source file path.
        content_type: MIME type to store.

    Raises:
        DependencyError: If the upload fails.
    """
    if settings.app.standalone:
        try:
            dest = _local_path(settings, key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            with open(path, "rb") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            return
        except DependencyError:
            raise
        except Exception as exc:
            logger.warning("Filesystem store file copy failed", exc_info=exc)
            raise DependencyError(message="Object storage upload failed") from exc
    try:
        client = get_s3_client(settings)
        extra = {"ContentType": content_type, "ServerSideEncryption": "AES256"}
        client.upload_file(path, settings.s3.bucket_name, key, ExtraArgs=extra)
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 file upload failed", exc_info=exc)
        raise DependencyError(message="Object storage upload failed") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during file upload", exc_info=exc)
        raise DependencyError(message="Object storage upload failed") from exc


def presign_put(settings: Settings, *, key: str, content_type: str, expires_in: int = 3600) -> str:
    """Issue a presigned S3 PUT URL so browsers upload huge files direct.

    The API never proxies bytes: the client PUTs to S3, then calls
    POST /documents/complete. SSE-S3 is enforced on the PUT.

    Raises:
        DependencyError: If presigning fails or standalone mode has no S3.
    """
    if settings.app.standalone:
        raise DependencyError(message="Presigned upload requires S3; use direct upload locally")
    try:
        from typing import cast

        client = get_s3_client(settings)
        url = client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": settings.s3.bucket_name,
                "Key": key,
                "ContentType": content_type,
                "ServerSideEncryption": "AES256",
            },
            ExpiresIn=max(60, min(expires_in, 7200)),
            HttpMethod="PUT",
        )
        return cast(str, url)
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 presign failed", exc_info=exc)
        raise DependencyError(message="Could not issue upload URL") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during presign", exc_info=exc)
        raise DependencyError(message="Could not issue upload URL") from exc


def head_object(settings: Settings, *, key: str) -> dict[str, object]:
    """HEAD an object: size + existence check for presigned-complete.

    Returns:
        Dict with size_bytes and content_type.

    Raises:
        DependencyError: If the object is missing or unreadable.
    """
    if settings.app.standalone:
        try:
            p = _local_path(settings, key)
            st = p.stat()
            return {"size_bytes": int(st.st_size), "content_type": ""}
        except FileNotFoundError as exc:
            raise DependencyError(message="Stored object not found") from exc
        except DependencyError:
            raise
        except Exception as exc:
            logger.warning("Filesystem store stat failed", exc_info=exc)
            raise DependencyError(message="Object storage read failed") from exc
    try:
        head = get_s3_client(settings).head_object(Bucket=settings.s3.bucket_name, Key=key)
        return {
            "size_bytes": int(head.get("ContentLength", 0)),
            "content_type": str(head.get("ContentType", "") or ""),
        }
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 HEAD failed", exc_info=exc)
        raise DependencyError(message="Uploaded object not found") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during HEAD", exc_info=exc)
        raise DependencyError(message="Uploaded object not found") from exc


def get_range(settings: Settings, *, key: str, length: int = 65536) -> bytes:
    """Fetch the first bytes of an object for magic-byte validation.

    Args:
        settings: Validated app settings.
        key: Object key.
        length: Max leading bytes to fetch.

    Returns:
        Leading bytes (may be shorter than requested).

    Raises:
        DependencyError: If the read fails.
    """
    if settings.app.standalone:
        try:
            with open(_local_path(settings, key), "rb") as f:
                return f.read(length)
        except FileNotFoundError as exc:
            raise DependencyError(message="Stored object not found") from exc
        except DependencyError:
            raise
        except Exception as exc:
            logger.warning("Filesystem store range read failed", exc_info=exc)
            raise DependencyError(message="Object storage read failed") from exc
    try:
        obj = get_s3_client(settings).get_object(
            Bucket=settings.s3.bucket_name, Key=key, Range=f"bytes=0-{length - 1}"
        )
        body = obj["Body"]
        data = body.read() if hasattr(body, "read") else bytes(body)
        return bytes(data)
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 range GET failed", exc_info=exc)
        raise DependencyError(message="Object storage read failed") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during range GET", exc_info=exc)
        raise DependencyError(message="Object storage read failed") from exc


def get_bytes(settings: Settings, *, key: str) -> bytes:
    """Fetch raw bytes for a storage key from either backend.

    Raises:
        DependencyError: If the object is missing or unreadable.
    """
    if settings.app.standalone:
        try:
            return _local_path(settings, key).read_bytes()
        except DependencyError:
            raise
        except FileNotFoundError as exc:
            raise DependencyError(message="Stored object not found") from exc
        except Exception as exc:
            logger.warning("Filesystem store read failed", exc_info=exc)
            raise DependencyError(message="Object storage read failed") from exc
    try:
        obj = get_s3_client(settings).get_object(Bucket=settings.s3.bucket_name, Key=key)
        body = obj["Body"]
        return body.read() if hasattr(body, "read") else bytes(body)
    except (ClientError, BotoCoreError) as exc:
        logger.warning("S3 download failed", exc_info=exc)
        raise DependencyError(message="Object storage read failed") from exc
    except Exception as exc:
        logger.warning("Unexpected S3 error during download", exc_info=exc)
        raise DependencyError(message="Object storage read failed") from exc


def delete_bytes(settings: Settings, *, key: str) -> None:
    """Best-effort removal of a stored object (orphan cleanup).

    Never raises: logs warnings and returns normally when the backend is
    unavailable or the key is already gone.
    """
    try:
        if settings.app.standalone:
            try:
                _local_path(settings, key).unlink(missing_ok=True)
            except DependencyError as exc:
                logger.warning("Local orphan cleanup skipped (invalid key)", exc_info=exc)
            return
        try:
            get_s3_client(settings).delete_object(Bucket=settings.s3.bucket_name, Key=key)
        except (ClientError, BotoCoreError) as exc:
            logger.warning("S3 delete failed during cleanup", exc_info=exc)
    except Exception as exc:
        logger.warning("Object cleanup failed", exc_info=exc)


__all__ = [
    "build_object_key",
    "ensure_bucket",
    "put_bytes",
    "put_file",
    "presign_put",
    "head_object",
    "get_range",
    "get_bytes",
    "delete_bytes",
]
