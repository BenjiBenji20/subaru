from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from fastapi import FastAPI
import pytest

from exceptions.app_exception import NotFoundException
from modules.personal_chat.chat.model import (
    CitationType,
    ConversationStatus,
    MessageRole,
    MessageStatus,
    Visibility,
)
from modules.personal_chat.chat.router import router as chat_router
from modules.personal_chat.chat.schema import (
    CreateConversationRequest,
    ForkConversationRequest,
    SwitchBranchRequest,
    UpdateConversationRequest,
)
from modules.personal_chat.chat.service import ChatService


def _make_conv(
    user_id,
    *,
    conv_id=None,
    folder_id=None,
    title="Q4 Planning",
    active_leaf=None,
    forked_from_conv=None,
    forked_from_msg=None,
    turn_count=0,
):
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=conv_id or uuid4(),
        owner_user_id=user_id,
        folder_id=folder_id,
        title=title,
        custom_instructions=None,
        model_override=None,
        visibility=Visibility.PRIVATE,
        status=ConversationStatus.ACTIVE,
        active_leaf_message_id=active_leaf,
        forked_from_conversation_id=forked_from_conv,
        forked_from_message_id=forked_from_msg,
        turn_count=turn_count,
        last_message_at=now,
        created_at=now,
        updated_at=now,
    )


def _make_msg(
    conv_id,
    user_id,
    *,
    msg_id=None,
    parent_id=None,
    turn_index=1,
    role=MessageRole.USER,
    content="Hello",
    citations=None,
    offset_sec=0,
):
    return SimpleNamespace(
        id=msg_id or uuid4(),
        conversation_id=conv_id,
        owner_user_id=user_id,
        parent_message_id=parent_id,
        turn_index=turn_index,
        role=role,
        content=content,
        status=MessageStatus.COMPLETED,
        model_name="gpt-4o-mini" if role == MessageRole.ASSISTANT else None,
        token_count=20,
        metadata_json={},
        citations=citations or [],
        created_at=datetime.now(timezone.utc) + timedelta(seconds=offset_sec),
    )


def _make_repo_mock():
    db = SimpleNamespace(
        commit=AsyncMock(),
        rollback=AsyncMock(),
        refresh=AsyncMock(),
    )
    return SimpleNamespace(
        db=db,
        get_owned_folder=AsyncMock(return_value=None),
        get_conversation_by_id=AsyncMock(return_value=None),
        list_conversations=AsyncMock(return_value=[]),
        create_conversation=AsyncMock(),
        update_conversation=AsyncMock(),
        delete_conversation=AsyncMock(),
        list_active_branch_messages_page=AsyncMock(return_value=([], {}, False)),
        list_conversation_messages_with_citations=AsyncMock(return_value=[]),
        copy_on_fork=AsyncMock(),
    )


def _make_memory_mock():
    return SimpleNamespace(
        on_branch_switch=AsyncMock(return_value=([], [])),
        on_conversation_fork=AsyncMock(return_value=([], [])),
    )


def test_conversation_routes_openapi_and_base_schema_camelcase() -> None:
    req = CreateConversationRequest.model_validate(
        {
            "title": "  Product Launch  ",
            "folderId": str(uuid4()),
            "customInstructions": "Use bullet points.",
            "modelOverride": "gpt-4o",
        }
    )
    assert req.title == "Product Launch"
    assert req.custom_instructions == "Use bullet points."
    assert req.model_override == "gpt-4o"

    test_app = FastAPI()
    test_app.include_router(chat_router)
    paths = set(test_app.openapi()["paths"].keys())
    assert "/api/private/chat/conversations" in paths
    assert "/api/private/chat/conversations/{conversation_id}" in paths
    assert "/api/private/chat/conversations/{conversation_id}/messages" in paths
    assert "/api/private/chat/conversations/{conversation_id}/branches/switch" in paths
    assert "/api/private/chat/conversations/{conversation_id}/fork" in paths
    assert "/api/private/chat/conversations/{conversation_id}/documents" in paths


@pytest.mark.anyio
async def test_conversation_crud_verifies_folder_ownership() -> None:
    user_id = uuid4()
    foreign_folder_id = uuid4()
    owned_folder_id = uuid4()

    repo = _make_repo_mock()
    service = ChatService(repo=repo, memory_service=_make_memory_mock(), s3_service=None)

    # Creating inside non-owned folder -> 404
    repo.get_owned_folder.return_value = None
    with pytest.raises(NotFoundException):
        await service.create_conversation(
            owner_user_id=user_id,
            payload=CreateConversationRequest(title="Secret", folder_id=foreign_folder_id),
        )

    # Creating inside owned folder succeeds
    repo.get_owned_folder.return_value = SimpleNamespace(id=owned_folder_id)
    conv_orm = _make_conv(user_id, folder_id=owned_folder_id, title="Owned Chat")
    repo.create_conversation.return_value = conv_orm
    created = await service.create_conversation(
        owner_user_id=user_id,
        payload=CreateConversationRequest(title="Owned Chat", folder_id=owned_folder_id),
    )
    assert created.conversation.folder_id == owned_folder_id
    repo.db.commit.assert_awaited_once()

    # Updating title
    repo.get_conversation_by_id.return_value = conv_orm
    updated_orm = _make_conv(user_id, conv_id=conv_orm.id, title="Renamed")
    repo.update_conversation.return_value = updated_orm
    updated = await service.update_conversation(
        owner_user_id=user_id,
        conversation_id=conv_orm.id,
        payload=UpdateConversationRequest(title="Renamed"),
    )
    assert updated.conversation.title == "Renamed"


@pytest.mark.anyio
async def test_list_messages_returns_active_branch_siblings_and_hydrated_citations() -> None:
    user_id = uuid4()
    conv_id = uuid4()
    doc_id = uuid4()

    # Tree: u1 -> a1_v1 (inactive) and a1_v2 (active, has citations) -> u2 -> a2
    u1 = _make_msg(conv_id, user_id, role=MessageRole.USER, turn_index=1, content="Q1", offset_sec=1)
    a1_v1 = _make_msg(
        conv_id,
        user_id,
        parent_id=u1.id,
        role=MessageRole.ASSISTANT,
        turn_index=1,
        content="Old A1",
        offset_sec=2,
    )
    cit_text = SimpleNamespace(
        id=uuid4(),
        citation_index=1,
        citation_type=CitationType.TEXT_CHUNK,
        document_id=doc_id,
        document=SimpleNamespace(filename="policy.pdf"),
        chunk_asset_id=None,
        chunk_asset=None,
        tabular_table_id=None,
        tabular_table=None,
        qdrant_chunk_id=uuid4(),
        page_number=3,
        relevance_score=Decimal("0.91250"),
        excerpt="Remote work up to 3 days.",
    )
    cit_img = SimpleNamespace(
        id=uuid4(),
        citation_index=2,
        citation_type=CitationType.IMAGE_ASSET,
        document_id=doc_id,
        document=SimpleNamespace(filename="policy.pdf"),
        chunk_asset_id=uuid4(),
        chunk_asset=SimpleNamespace(storage_key="assets/chart1.png"),
        tabular_table_id=None,
        tabular_table=None,
        qdrant_chunk_id=None,
        page_number=4,
        relevance_score=Decimal("0.84000"),
        excerpt="Chart showing Q4 trend.",
    )
    a1_v2 = _make_msg(
        conv_id,
        user_id,
        parent_id=u1.id,
        role=MessageRole.ASSISTANT,
        turn_index=1,
        content="Better A1",
        citations=[cit_img, cit_text],  # intentionally unsorted to verify citation_index sort
        offset_sec=3,
    )
    u2 = _make_msg(conv_id, user_id, parent_id=a1_v2.id, role=MessageRole.USER, turn_index=2, content="Q2", offset_sec=4)
    a2 = _make_msg(conv_id, user_id, parent_id=u2.id, role=MessageRole.ASSISTANT, turn_index=2, content="A2", offset_sec=5)

    repo = _make_repo_mock()
    repo.get_conversation_by_id.return_value = _make_conv(
        user_id, conv_id=conv_id, active_leaf=a2.id, turn_count=2
    )
    repo.list_active_branch_messages_page.return_value = (
        [u1, a1_v2, u2, a2],
        {
            None: [u1.id],
            u1.id: [a1_v1.id, a1_v2.id],
            a1_v2.id: [u2.id],
            u2.id: [a2.id],
        },
        True,
    )
    mock_s3 = SimpleNamespace(
        generate_download_url=AsyncMock(return_value="https://s3.example/chart1.png?sig=1")
    )

    service = ChatService(repo=repo, memory_service=_make_memory_mock(), s3_service=mock_s3)
    res = await service.list_messages(owner_user_id=user_id, conversation_id=conv_id)

    assert [m.id for m in res.messages] == [u1.id, a1_v2.id, u2.id, a2.id]
    assert res.has_more is True
    assert res.next_cursor is not None
    # a1_v2 is branch 2 of 2 sharing parent u1
    a1_item = res.messages[1]
    assert a1_item.branch_index == 2
    assert a1_item.branch_count == 2
    assert a1_item.sibling_ids == [a1_v1.id, a1_v2.id]

    # Citations sorted by citation_index, exact Decimal preserved, S3 URL hydrated
    assert [c.citation_index for c in a1_item.citations] == [1, 2]
    assert a1_item.citations[0].relevance_score == Decimal("0.91250")
    assert a1_item.citations[0].document_filename == "policy.pdf"
    assert a1_item.citations[1].image_url == "https://s3.example/chart1.png?sig=1"


@pytest.mark.anyio
async def test_switch_branch_resolves_downward_leaf_and_calls_memory_hook() -> None:
    user_id = uuid4()
    conv_id = uuid4()

    # Branch A: u1 -> a1_a -> u2_a -> a2_a
    # Branch B: u1 -> a1_b (currently active)
    u1 = _make_msg(conv_id, user_id, role=MessageRole.USER, turn_index=1, content="Q1", offset_sec=1)
    a1_a = _make_msg(conv_id, user_id, parent_id=u1.id, role=MessageRole.ASSISTANT, turn_index=1, content="A1-A", offset_sec=2)
    u2_a = _make_msg(conv_id, user_id, parent_id=a1_a.id, role=MessageRole.USER, turn_index=2, content="Q2-A", offset_sec=3)
    a2_a = _make_msg(conv_id, user_id, parent_id=u2_a.id, role=MessageRole.ASSISTANT, turn_index=2, content="A2-A", offset_sec=4)
    a1_b = _make_msg(conv_id, user_id, parent_id=u1.id, role=MessageRole.ASSISTANT, turn_index=1, content="A1-B", offset_sec=5)

    repo = _make_repo_mock()
    conv_orm = _make_conv(user_id, conv_id=conv_id, active_leaf=a1_b.id, turn_count=1)
    repo.get_conversation_by_id.return_value = conv_orm
    repo.list_conversation_messages_with_citations.return_value = [u1, a1_a, u2_a, a2_a, a1_b]
    memory_svc = _make_memory_mock()

    service = ChatService(repo=repo, memory_service=memory_svc, s3_service=None)

    # User clicks sibling a1_a mid-thread -> resolves downward to leaf a2_a!
    res = await service.switch_branch(
        owner_user_id=user_id,
        conversation_id=conv_id,
        payload=SwitchBranchRequest(target_message_id=a1_a.id),
    )

    assert res.previous_leaf_message_id == a1_b.id
    assert res.active_leaf_message_id == a2_a.id
    assert [m.id for m in res.messages] == [u1.id, a1_a.id, u2_a.id, a2_a.id]
    repo.db.commit.assert_awaited_once()
    memory_svc.on_branch_switch.assert_awaited_once_with(
        user_id=user_id,
        conversation_id=conv_id,
        active_assistant_message_ids=[a1_a.id, a2_a.id],
    )


@pytest.mark.anyio
async def test_fork_conversation_copies_linear_path_and_calls_memory_fork_hook() -> None:
    user_id = uuid4()
    src_conv_id = uuid4()
    tgt_conv_id = uuid4()

    u1 = _make_msg(src_conv_id, user_id, role=MessageRole.USER, turn_index=1, content="Q1", offset_sec=1)
    a1 = _make_msg(src_conv_id, user_id, parent_id=u1.id, role=MessageRole.ASSISTANT, turn_index=1, content="A1", offset_sec=2)
    u2 = _make_msg(src_conv_id, user_id, parent_id=a1.id, role=MessageRole.USER, turn_index=2, content="Q2", offset_sec=3)

    copied_map = {u1.id: uuid4(), a1.id: uuid4()}
    src_conv = _make_conv(user_id, conv_id=src_conv_id, title="Main Thread", active_leaf=u2.id)
    forked_conv = _make_conv(
        user_id,
        conv_id=tgt_conv_id,
        title="Fork of Main Thread",
        active_leaf=copied_map[a1.id],
        forked_from_conv=src_conv_id,
        forked_from_msg=a1.id,
        turn_count=1,
    )

    repo = _make_repo_mock()
    repo.get_conversation_by_id.return_value = src_conv
    repo.list_conversation_messages_with_citations.return_value = [u1, a1, u2]
    repo.copy_on_fork.return_value = (forked_conv, copied_map)
    memory_svc = _make_memory_mock()

    service = ChatService(repo=repo, memory_service=memory_svc, s3_service=None)
    res = await service.fork_conversation(
        owner_user_id=user_id,
        conversation_id=src_conv_id,
        payload=ForkConversationRequest(source_message_id=a1.id),
    )

    assert res.conversation.id == tgt_conv_id
    assert res.conversation.forked_from_conversation_id == src_conv_id
    assert res.conversation.forked_from_message_id == a1.id
    assert res.copied_message_count == 2

    # Only linear path [u1, a1] was passed to copy_on_fork (u2 excluded)
    fork_kwargs = repo.copy_on_fork.call_args.kwargs
    assert [m.id for m in fork_kwargs["linear_messages"]] == [u1.id, a1.id]

    repo.db.commit.assert_awaited_once()
    memory_svc.on_conversation_fork.assert_awaited_once_with(
        user_id=user_id,
        source_conversation_id=src_conv_id,
        target_conversation_id=tgt_conv_id,
        copied_message_id_map=copied_map,
    )
