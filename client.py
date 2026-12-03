"""Typed OpenEnv client for the support desk environment."""

from __future__ import annotations

import os
from typing import Any, Optional

try:
    from .compat import EnvClient, State, StepResult
    from .models import SupportDeskAction, SupportDeskObservation, SupportDeskState
except ImportError:  # pragma: no cover - source-tree fallback
    from compat import EnvClient, State, StepResult
    from models import SupportDeskAction, SupportDeskObservation, SupportDeskState


class SupportDeskEnv(EnvClient[SupportDeskAction, SupportDeskObservation, SupportDeskState]):
    """WebSocket client for a running SupportDesk OpenEnv server.

    Pass ``api_token`` (or set ``SUPPORTDESK_API_TOKEN``) when the server
    requires a token; it is sent as an ``Authorization: Bearer`` header.
    """

    def __init__(self, *args: Any, api_token: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        token = api_token if api_token is not None else os.getenv("SUPPORTDESK_API_TOKEN")
        self._api_token = (token or "").strip() or None

    async def connect(self) -> "SupportDeskEnv":
        if self._api_token is None:
            await super().connect()
            return self
        if self._ws is not None:
            return self
        from websockets.asyncio.client import connect as ws_connect

        try:
            self._ws = await ws_connect(
                self._ws_url,
                open_timeout=self._connect_timeout,
                max_size=self._max_message_size,
                additional_headers={"Authorization": f"Bearer {self._api_token}"},
            )
        except Exception as exc:
            raise ConnectionError(f"Failed to connect to {self._ws_url}: {exc}") from exc
        return self

    def _step_payload(self, action: SupportDeskAction) -> dict[str, Any]:
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[SupportDeskObservation]:
        observation_payload = payload.get("observation", payload)
        obs_data = dict(observation_payload)
        if "reward" not in obs_data and "reward" in payload:
            obs_data["reward"] = payload.get("reward")
        if "done" not in obs_data and "done" in payload:
            obs_data["done"] = payload.get("done")
        observation = SupportDeskObservation.model_validate(obs_data)
        return StepResult(
            observation=observation,
            reward=payload.get("reward", observation.reward),
            done=payload.get("done", observation.done),
        )

    def _parse_state(self, payload: dict[str, Any]) -> State:
        return SupportDeskState.model_validate(payload)
