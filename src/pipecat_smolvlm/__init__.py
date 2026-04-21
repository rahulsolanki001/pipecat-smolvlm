"""pipecat-smolvlm — SmolVLM vision service for Pipecat.

A community integration that brings HuggingFace SmolVLM models into
Pipecat pipelines for local, on-device image understanding.

Quickstart::

    from pipecat_smolvlm import SmolVlmService

    service = SmolVlmService()
"""

from pipecat_smolvlm.smolvlm_service import (
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    SMOLVLM_MODELS,
    SmolVlmService,
    SmolVlmSettings,
    detect_device,
)

__all__ = [
    "SmolVlmService",
    "SmolVlmSettings",
    "SMOLVLM_MODELS",
    "DEFAULT_MODEL",
    "DEFAULT_PROMPT",
    "detect_device",
]