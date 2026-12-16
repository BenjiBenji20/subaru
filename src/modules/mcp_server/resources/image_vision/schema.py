from pydantic import BaseModel, Field

from core.settings import settings


class ValidatedVisionParams(BaseModel):
    """Sanitized and scope-verified inputs for image inspection."""

    asset_key: str = Field(description="Validated S3 asset URI (s3://bucket/object_key).")
    object_key: str = Field(description="Extracted S3 object key within the bucket.")
    question: str = Field(description="Cleaned visual inspection prompt.")


class InspectImageResponse(BaseModel):
    """Visual analysis produced by inspecting an ingested S3 image asset with a VLM."""

    asset_key: str = Field(
        description="S3 asset URI (s3://bucket/object_key) that was inspected.",
    )
    question: str = Field(
        description="Visual inspection question answered by the vision model.",
    )
    analysis: str = Field(
        description="Grounded visual findings observed directly in the image.",
    )
    model_name: str = Field(
        default_factory=lambda: settings.VLM_MODEL_NAME,
        description="Vision-language model used to inspect the image.",
    )
