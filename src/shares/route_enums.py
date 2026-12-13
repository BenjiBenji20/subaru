from enum import Enum


class PipelineRoute(str, Enum):
    """Four-tier conversational router pipeline routes."""

    SNAPSHOT = "snapshot"
    SINGLE_STEP = "single_step"
    MULTI_STEP = "multi_step"
    AGENTIC = "agentic"
