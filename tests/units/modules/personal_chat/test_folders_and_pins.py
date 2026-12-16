from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from fastapi import FastAPI

from core.settings import settings
from exceptions.app_exception import ConflictException, NotFoundException
from modules.personal_chat.chat.model import Visibility
from modules.personal_chat.chat.router import router as chat_router
from modules.personal_chat.chat.schema import EffectiveChatContext
from modules.personal_chat.chat.service import ChatService
from modules.personal_chat.folders.router import router as folders_router
from modules.personal_chat.folders.schema import (
    CreateFolderRequest,
    PinDocumentRequest,
    UpdateFolderRequest,
)
from modules.personal_chat.folders.service import FolderService
from modules.rag.ingestion_pipeline.model import IngestionStatus


def _make_doc(user_id, doc_id=None, filename="handbook.pdf"):
    return SimpleNamespace(
        id=doc_id or uuid4(),
        user_id=user_id,
        filename=filename,
        file_type="pdf",
        mime_type="application/pdf",
        file_size_bytes=2048,
        status=IngestionStatus.COMPLETED,
    )


def _make_folder(user_id, *, folder_id=None, name="HR Policies", pinned=None):
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=folder_id or uuid4(),
        owner_user_id=user_id,
        name=name,
        description="HR docs",
        custom_instructions="Always cite policy section numbers.",
        default_model="gpt-4o",
        visibility=Visibility.PRIVATE,
        is_archived=False,
        pinned_documents=pinned or [],
        created_at=now,
        updated_at=now,
    )


def _make_folder_repo_mock():
    db = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
        refresh=AsyncMock(),
    )
    return SimpleNamespace(
        db=db,
        get_folder_by_id=AsyncMock(return_value=None),
        get_folder_by_name=AsyncMock(return_value=None),
        list_folders=AsyncMock(return_value=[]),
        create_folder=AsyncMock(),
        update_folder=AsyncMock(),
        delete_folder=AsyncMock(),
        get_owned_document=AsyncMock(return_value=None),
        get_folder_pin=AsyncMock(return_value=None),
        list_folder_pins=AsyncMock(return_value=[]),
        pin_document_to_folder=AsyncMock(),
        unpin_document_from_folder=AsyncMock(return_value=True),
    )


def _make_chat_repo_mock():
    db = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
    )
    return SimpleNamespace(
        db=db,
        get_conversation_by_id=AsyncMock(return_value=None),
        get_conversation_with_effective_context=AsyncMock(return_value=None),
        get_owned_document=AsyncMock(return_value=None),
        get_conversation_pin=AsyncMock(return_value=None),
        list_conversation_pins=AsyncMock(return_value=[]),
        pin_document_to_conversation=AsyncMock(),
        unpin_document_from_conversation=AsyncMock(return_value=True),
    )


def test_base_schema_camelcase_aliases_and_routes_mounted() -> None:
    req = CreateFolderRequest.model_validate(
        {
            "name": "  Finance Q4  ",
            "customInstructions": "Use USD currency.",
            "defaultModel": "gpt-4o-mini",
        }
    )
    assert req.name == "Finance Q4"
    assert req.custom_instructions == "Use USD currency."
    assert req.default_model == "gpt-4o-mini"

    pin_req = PinDocumentRequest.model_validate({"documentId": str(uuid4())})
    dumped = pin_req.model_dump(by_alias=True)
    assert "documentId" in dumped

    ctx = EffectiveChatContext(
        conversation_id=uuid4(),
        effective_model="gpt-4o-mini",
        pinned_document_ids=None,
    )
    ctx_json = ctx.model_dump(by_alias=True)
    assert {"conversationId", "effectiveModel", "pinnedDocumentIds"}.issubset(
        ctx_json.keys()
    )

    test_app = FastAPI()
    test_app.include_router(folders_router)
    test_app.include_router(chat_router)
    mounted_paths = set(test_app.openapi()["paths"].keys())
    assert "/api/private/chat/folders" in mounted_paths
    assert "/api/private/chat/folders/{folder_id}" in mounted_paths
    assert "/api/private/chat/folders/{folder_id}/documents" in mounted_paths
    assert "/api/private/chat/folders/{folder_id}/documents/{document_id}" in mounted_paths
    assert "/api/private/chat/conversations/{conversation_id}/documents" in mounted_paths
    assert (
        "/api/private/chat/conversations/{conversation_id}/documents/{document_id}"
        in mounted_paths
    )


@pytest.mark.anyio
async def test_folder_crud_and_duplicate_name_conflict() -> None:
    user_id = uuid4()
    repo = _make_folder_repo_mock()
    folder_orm = _make_folder(user_id, name="Operations")
    repo.create_folder.return_value = folder_orm

    service = FolderService(repo=repo)
    created = await service.create_folder(
        owner_user_id=user_id,
        payload=CreateFolderRequest(name="Operations", custom_instructions="Be brief."),
    )
    assert created.folder.name == "Operations"
    assert created.response_details.status is True
    repo.db.commit.assert_awaited_once()

    # Duplicate folder name -> HTTP 409 ConflictException
    repo.get_folder_by_name.return_value = folder_orm
    with pytest.raises(ConflictException) as exc_info:
        await service.create_folder(
            owner_user_id=user_id,
            payload=CreateFolderRequest(name="Operations"),
        )
    assert exc_info.value.status_code == 409

    # Update & delete
    repo.get_folder_by_id.return_value = folder_orm
    repo.get_folder_by_name.return_value = None
    updated_orm = _make_folder(user_id, folder_id=folder_orm.id, name="Ops v2")
    repo.update_folder.return_value = updated_orm
    updated = await service.update_folder(
        owner_user_id=user_id,
        folder_id=folder_orm.id,
        payload=UpdateFolderRequest(name="Ops v2", is_archived=True),
    )
    assert updated.folder.name == "Ops v2"

    deleted = await service.delete_folder(
        owner_user_id=user_id,
        folder_id=folder_orm.id,
    )
    assert deleted.deleted is True
    assert deleted.resource_id == folder_orm.id


@pytest.mark.anyio
async def test_folder_pin_enforces_cross_tenant_document_ownership_and_dedup() -> None:
    user_id = uuid4()
    folder_id = uuid4()
    doc_id = uuid4()
    repo = _make_folder_repo_mock()
    repo.get_folder_by_id.return_value = _make_folder(user_id, folder_id=folder_id)

    service = FolderService(repo=repo)

    # Cross-tenant / non-owned document -> 404 NotFoundException
    repo.get_owned_document.return_value = None
    with pytest.raises(NotFoundException) as nf_exc:
        await service.pin_document(
            owner_user_id=user_id,
            folder_id=folder_id,
            payload=PinDocumentRequest(document_id=doc_id),
        )
    assert nf_exc.value.status_code == 404
    repo.pin_document_to_folder.assert_not_awaited()

    # Owned document succeeds
    doc = _make_doc(user_id, doc_id=doc_id)
    repo.get_owned_document.return_value = doc
    repo.pin_document_to_folder.return_value = SimpleNamespace(
        folder_id=folder_id,
        document_id=doc_id,
        created_at=datetime.now(timezone.utc),
    )
    pinned = await service.pin_document(
        owner_user_id=user_id,
        folder_id=folder_id,
        payload=PinDocumentRequest(document_id=doc_id),
    )
    assert pinned.pinned_document.document_id == doc_id
    assert pinned.pinned_document.filename == "handbook.pdf"

    # Duplicate pin -> 409 ConflictException
    repo.get_folder_pin.return_value = SimpleNamespace(document_id=doc_id)
    with pytest.raises(ConflictException) as cf_exc:
        await service.pin_document(
            owner_user_id=user_id,
            folder_id=folder_id,
            payload=PinDocumentRequest(document_id=doc_id),
        )
    assert cf_exc.value.status_code == 409


@pytest.mark.anyio
async def test_conversation_pin_guard_and_resolve_effective_context() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    folder_id = uuid4()
    doc_shared = uuid4()
    doc_folder_only = uuid4()
    doc_conv_only = uuid4()

    repo = _make_chat_repo_mock()
    service = ChatService(repo=repo)

    # 1. Cross-tenant document pin blocked with 404
    repo.get_conversation_by_id.return_value = SimpleNamespace(
        id=conv_id, owner_user_id=user_id
    )
    repo.get_owned_document.return_value = None
    with pytest.raises(NotFoundException):
        await service.pin_document(
            owner_user_id=user_id,
            conversation_id=conv_id,
            payload=PinDocumentRequest(document_id=doc_conv_only),
        )

    # 2. Owned document pin + unpin
    doc_obj = _make_doc(user_id, doc_id=doc_conv_only, filename="q4_budget.xlsx")
    repo.get_owned_document.return_value = doc_obj
    repo.pin_document_to_conversation.return_value = SimpleNamespace(
        conversation_id=conv_id,
        document_id=doc_conv_only,
        created_at=datetime.now(timezone.utc),
    )
    res = await service.pin_document(
        owner_user_id=user_id,
        conversation_id=conv_id,
        payload=PinDocumentRequest(document_id=doc_conv_only),
    )
    assert res.pinned_document.document_id == doc_conv_only
    unpin_res = await service.unpin_document(
        owner_user_id=user_id,
        conversation_id=conv_id,
        document_id=doc_conv_only,
    )
    assert unpin_res.deleted is True

    # 3. resolve_effective_context merges folder + conversation instructions, model, & deduped pins
    folder_orm = SimpleNamespace(
        id=folder_id,
        custom_instructions="Folder rule: cite sections.",
        default_model="gpt-4o",
        pinned_documents=[
            SimpleNamespace(document_id=doc_folder_only),
            SimpleNamespace(document_id=doc_shared),
        ],
    )
    conv_orm = SimpleNamespace(
        id=conv_id,
        folder_id=folder_id,
        folder=folder_orm,
        custom_instructions="Chat rule: keep replies concise.",
        model_override=None,
        pinned_documents=[
            SimpleNamespace(document_id=doc_shared),  # duplicate with folder pin
            SimpleNamespace(document_id=doc_conv_only),
        ],
    )
    repo.get_conversation_with_effective_context.return_value = conv_orm

    ctx = await service.resolve_effective_context(
        owner_user_id=user_id,
        conversation_id=conv_id,
    )
    assert ctx.folder_id == folder_id
    assert ctx.custom_instructions == (
        "Folder rule: cite sections.\n\nChat rule: keep replies concise."
    )
    assert ctx.effective_model == "gpt-4o"
    assert ctx.pinned_document_ids == [doc_folder_only, doc_shared, doc_conv_only]

    # 4. Zero pins -> pinned_document_ids is None; no overrides -> MAIN_LLM_MODEL_NAME
    bare_conv = SimpleNamespace(
        id=conv_id,
        folder_id=None,
        folder=None,
        custom_instructions="   ",
        model_override=None,
        pinned_documents=[],
    )
    repo.get_conversation_with_effective_context.return_value = bare_conv
    bare_ctx = await service.resolve_effective_context(
        owner_user_id=user_id,
        conversation_id=conv_id,
    )
    assert bare_ctx.custom_instructions is None
    assert bare_ctx.effective_model == settings.MAIN_LLM_MODEL_NAME
    assert bare_ctx.pinned_document_ids is None
