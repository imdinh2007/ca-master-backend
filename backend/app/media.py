"""Media URL resolution (local ./media in dev, Firebase Storage / GCS in prod)."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from .config import Settings


class MediaResolver:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._gcs_client = None

    def _get_gcs_client(self):
        if self._gcs_client is None:
            from google.cloud import storage

            self._gcs_client = storage.Client()
        return self._gcs_client

    def resolve_url(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        mode = self.settings.media_mode
        if mode == "url_prefix" and self.settings.media_base_url:
            base = self.settings.media_base_url.rstrip("/")
            return f"{base}/{quote(clean, safe='/')}"
        if mode == "local" or not self.settings.gcs_bucket:
            return f"/media/{quote(clean, safe='/')}"
        if mode == "gcs_public":
            return f"https://storage.googleapis.com/{self.settings.gcs_bucket}/{quote(clean, safe='/')}"
        if mode == "gcs_signed":
            client = self._get_gcs_client()
            bucket = client.bucket(self.settings.gcs_bucket)
            blob = bucket.blob(clean)
            return blob.generate_signed_url(
                version="v4",
                expiration=timedelta(seconds=self.settings.gcs_signed_url_ttl_sec),
                method="GET",
            )
        return f"/media/{quote(clean, safe='/')}"

    def resolve_local_file(self, rel_path: str) -> Optional[Path]:
        base = self.settings.resolved_media_dir.resolve()
        candidate = (base / rel_path.lstrip("/")).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            return None
        if not candidate.is_file():
            return None
        return candidate
