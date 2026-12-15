from fastapi import APIRouter, Depends, BackgroundTasks
from dependencies.current_user import get_current_user_id
from modules.rag.ingestion_pipeline.schema import (
    UploadUrlResponse, UploadUrlRequest,
    DocumentResponse, ConfirmUploadRequest
)
from modules.rag.ingestion_pipeline.service import IngestionPipelineService
from uuid import UUID

router = APIRouter(
    prefix="/api",
    tags=[
        "Generate signed upload URLs",
        "Confirm upload files",
        "Run ingestion pipeline in background",    
    ]
)


@router.post(
    "/public/signed-upload-urls",
    response_model=list[UploadUrlResponse],
    status_code=201,
    description=(
        "Generate upload URL's using S3 service"
        "Generating upload URLs early. Skipping database save."
    ),
)
async def bulk_generate_upload_urls(
    request: list[UploadUrlRequest],
    service: IngestionPipelineService = Depends()
):
    return await service.bulk_generate_upload_urls(uploads=request)


@router.post(
    "/private/confirm-uploads",
    response_model=list[DocumentResponse],
    status_code=201,
    description=(
        "Confirm uploaded files in S3 and persist Document records in Postgres."
    ),
)
async def bulk_confirm_uploads(
    request: list[ConfirmUploadRequest],
    background_task: BackgroundTasks,
    user_id: UUID = Depends(get_current_user_id),
    service: IngestionPipelineService = Depends()
):
    confirmed = await service.bulk_confirm_uploads(uploads=request, user_id=user_id)

    if len(confirmed) < 1:
        return []
    
    background_task.add_task(
        service.run_ingestion_pipeline,
        documents=confirmed,
        user_id=user_id,
    )
    
    return confirmed
