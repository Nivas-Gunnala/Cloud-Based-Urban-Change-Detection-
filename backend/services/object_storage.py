"""Optional S3 persistence for generated analysis images.

When S3_BUCKET_NAME is unset, the application remains local-only and does not
create an AWS client. In AWS, the SDK uses the pod's temporary IAM role
credentials from the normal boto3 credential chain.
"""

from __future__ import annotations

import io
from pathlib import Path


class ResultObjectStore:
    def __init__(self, bucket: str | None, region: str | None = None, client=None) -> None:
        self.bucket = bucket.strip() if bucket and bucket.strip() else None
        self.client = client
        if self.bucket and self.client is None:
            import boto3

            self.client = boto3.client("s3", region_name=region or None)

    @property
    def enabled(self) -> bool:
        return bool(self.bucket and self.client)

    def save_result_files(self, image_id: str, directory: Path, filenames: list[str]) -> None:
        if not self.enabled:
            return
        for filename in filenames:
            path = directory / filename
            with path.open("rb") as body:
                self.client.put_object(
                    Bucket=self.bucket,
                    Key=f"results/{image_id}/{filename}",
                    Body=body,
                    ContentType="image/png",
                    ServerSideEncryption="AES256",
                )

    def get_result(self, image_id: str, filename: str) -> bytes | None:
        if not self.enabled:
            return None
        try:
            response = self.client.get_object(
                Bucket=self.bucket,
                Key=f"results/{image_id}/{filename}",
            )
        except Exception as error:
            # A missing S3 object is a normal not-found result. Other SDK errors
            # should propagate so the caller can log the failure.
            code = getattr(error, "response", {}).get("Error", {}).get("Code")
            if code in {"NoSuchKey", "NotFound", "404"}:
                return None
            raise
        body = response.get("Body")
        if body is None:
            return None
        try:
            return body.read()
        finally:
            body.close()
