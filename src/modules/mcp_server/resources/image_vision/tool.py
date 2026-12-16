from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.resources.image_vision.schema import InspectImageResponse
from modules.mcp_server.resources.image_vision.service import (
    ImageVisionService,
    get_vision_service,
)

image_vision_mcp = FastMCP("image-vision-tools")


@image_vision_mcp.tool(
    version="0.1",
    title="Inspect Image Asset",
    name="inspect_image",
    description=(
        "Visually inspect an ingested S3 image, chart, graph, architecture diagram, screenshot, "
        "or scanned figure using a vision-language model (VLM) to read fine text, labels, "
        "visual flows, or data values when the text caption is insufficient."
    ),
    output_schema=InspectImageResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def inspect_image_tool(
    asset_key: Annotated[
        str,
        Field(description="S3 asset URI (s3://bucket/object_key) from a retrieved image chunk."),
    ],
    question: Annotated[
        str,
        Field(description="Specific visual question to verify or extract from the image."),
    ],
    service: ImageVisionService = Depends(get_vision_service),
) -> InspectImageResponse:
    return await service.inspect_image(
        asset_key=asset_key,
        question=question,
    )
