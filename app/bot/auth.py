"""Authorization, user tracking, and ban enforcement middleware."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from aiogram import BaseMiddleware
from aiogram.types import Update

from app.logging_setup import log_event
from app.storage.db import Database

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Actor:
    user_id: int
    is_bot: bool
    chat_id: int
    chat_type: str
    username: str | None = None
    update_kind: Literal["message", "channel_post", "callback_query"] = "message"


def extract_actor(update: Update) -> Actor | None:
    """Who sent this update and from which chat; None for update types we never serve."""
    if update.message is not None:
        m = update.message
        if m.from_user is None:
            return None
        return Actor(
            m.from_user.id,
            bool(m.from_user.is_bot),
            m.chat.id,
            str(m.chat.type),
            m.from_user.username,
            update_kind="message",
        )
    channel_post = getattr(update, "channel_post", None)
    if channel_post is not None:
        if str(channel_post.chat.type) != "channel" or channel_post.chat.id >= 0:
            return None
        if channel_post.from_user is not None and channel_post.from_user.is_bot:
            return None
        return Actor(
            channel_post.chat.id,
            False,
            channel_post.chat.id,
            "channel",
            getattr(channel_post.chat, "username", None),
            update_kind="channel_post",
        )
    if update.callback_query is not None:
        cq = update.callback_query
        if cq.message is None:
            if not getattr(cq, "inline_message_id", None):
                return None
            return Actor(cq.from_user.id, bool(cq.from_user.is_bot), cq.from_user.id, "inline", cq.from_user.username)
        return Actor(
            cq.from_user.id,
            bool(cq.from_user.is_bot),
            cq.message.chat.id,
            str(cq.message.chat.type),
            cq.from_user.username,
            update_kind="callback_query",
        )
    iq = getattr(update, "inline_query", None)
    if iq is not None:
        return Actor(iq.from_user.id, bool(iq.from_user.is_bot), iq.from_user.id, "inline", iq.from_user.username)
    cir = getattr(update, "chosen_inline_result", None)
    if cir is not None:
        return Actor(cir.from_user.id, bool(cir.from_user.is_bot), cir.from_user.id, "inline", cir.from_user.username)
    return None


class AuthMiddleware(BaseMiddleware):
    def __init__(
        self,
        allowed_user_ids: Iterable[int],
        *,
        admin_user_ids: Iterable[int] = (),
        private_only: bool = True,
        public_access: bool = True,
        db: Database | None = None,
    ) -> None:
        self._allowed = frozenset(allowed_user_ids)
        self._admins = frozenset(admin_user_ids) | (self._allowed if not admin_user_ids else frozenset())
        self._public_access = public_access
        self._private_only = private_only
        self._db = db
        self._warned: set[int] = set()

    def is_authorized(self, actor: Actor) -> bool:
        if actor.is_bot:
            return False
        if actor.update_kind == "channel_post":
            if self._private_only or actor.chat_type != "channel" or actor.chat_id >= 0:
                return False
            if not self._public_access:
                return actor.chat_id in self._allowed or actor.chat_id in self._admins
            return True
        if actor.user_id <= 0:
            return False
        if not self._public_access and actor.user_id not in self._allowed and actor.user_id not in self._admins:
            return False
        if self._private_only:
            return actor.chat_type == "private" and actor.chat_id == actor.user_id
        if actor.update_kind == "callback_query":
            return actor.chat_type in {"private", "group", "supergroup", "channel", "inline"}
        return actor.chat_type in {"private", "group", "supergroup", "inline"}

    async def __call__(
        self,
        handler: Callable[[Update, dict[str, Any]], Awaitable[Any]],
        event: Update,
        data: dict[str, Any],
    ) -> Any:
        actor = extract_actor(event)
        if actor is None or not self.is_authorized(actor):
            uid = actor.user_id if actor else None
            if uid is not None and uid not in self._warned and len(self._warned) < 1000:
                self._warned.add(uid)
                log_event(
                    log,
                    logging.WARNING,
                    "rejected update from unauthorized sender",
                    user_id=uid,
                    chat_type=actor.chat_type if actor else None,
                )
            return None

        is_admin = actor.update_kind != "channel_post" and actor.user_id in self._admins
        lang: str | None = None
        if self._db is not None:
            try:
                if not is_admin and await self._db.is_user_banned(actor.user_id):
                    return None
                if actor.chat_type == "channel" and actor.chat_id != actor.user_id and not is_admin:
                    if await self._db.is_user_banned(actor.chat_id):
                        return None
                banned = await self._db.touch_user(actor.user_id, actor.username)
                if banned and not is_admin:
                    return None
                lang_owner = actor.chat_id if actor.chat_type == "channel" else actor.user_id
                lang = await self._db.get_language(lang_owner)
            except Exception as exc:
                log_event(log, logging.WARNING, "user tracking/ban check failed", error_type=type(exc).__name__)

        data["owner_id"] = actor.user_id
        data["is_admin"] = is_admin
        data["lang"] = lang
        return await handler(event, data)
