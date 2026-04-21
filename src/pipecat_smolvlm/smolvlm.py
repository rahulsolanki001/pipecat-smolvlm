"""SmolVLM vision service implementation.

This module provides integration with the SmolVLM vision-language model
for image analysis and description generation within Pipecat pipelines.

SmolVLM is a compact but capable vision-language model from HuggingFace,
suitable for on-device or self-hosted deployments where low latency and
resource efficiency matter.
"""

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

from loguru import logger
from PIL import Image

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    UserImageRawFrame,
    VisionFullResponseEndFrame,
    VisionFullResponseStartFrame,
    VisionTextFrame,
)
from pipecat.services.vision_service import VisionService

try:
    from pipecat.services.settings import VisionSettings
except ImportError:
    # Fallback for older pipecat versions
    from dataclasses import dataclass as VisionSettings  # type: ignore[assignment]

try:
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        "In order to use SmolVLM, you need to `pip install pipecat-smolvlm`."
    )
    raise


# ---------------------------------------------------------------------------
# Supported model identifiers (non-exhaustive — any HF SmolVLM checkpoint works)
# ---------------------------------------------------------------------------
SMOLVLM_MODELS = {
    "256M": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "500M": "HuggingFaceTB/SmolVLM-500M-Instruct",
    "2B": "HuggingFaceTB/SmolVLM-2B-Instruct",
}

DEFAULT_MODEL = SMOLVLM_MODELS["256M"]
DEFAULT_PROMPT = "Describe the given image."


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def detect_device() -> tuple["torch.device", "torch.dtype"]:
    """Detect the best available device and dtype for inference.

    Checks for Intel XPU, CUDA, and Apple MPS in that order, falling
    back to CPU if none are available.

    Returns:
        Tuple of (torch.device, torch.dtype) optimised for the platform.
    """
    try:
        import intel_extension_for_pytorch  # noqa: F401

        if torch.xpu.is_available():
            logger.debug("SmolVLM: Intel XPU detected")
            return torch.device("xpu"), torch.float32
    except ImportError:
        pass

    if torch.cuda.is_available():
        logger.debug(f"SmolVLM: CUDA detected — {torch.cuda.get_device_name(0)}")
        return torch.device("cuda"), torch.bfloat16

    if torch.backends.mps.is_available():
        logger.debug("SmolVLM: Apple MPS detected")
        return torch.device("mps"), torch.bfloat16

    logger.debug("SmolVLM: No GPU detected — using CPU")
    return torch.device("cpu"), torch.float32


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class SmolVlmSettings(VisionSettings):
    """Runtime-configurable settings for :class:`SmolVlmService`.

    Attributes:
        model: HuggingFace model identifier. Use one of the keys from
            :data:`SMOLVLM_MODELS` or any compatible checkpoint path.
        max_new_tokens: Maximum number of tokens the model may generate
            per image. Lower values reduce latency; higher values allow
            longer descriptions.
        default_prompt: Fallback prompt used when the incoming
            :class:`~pipecat.frames.frames.UserImageRawFrame` carries no text.
        temperature: Sampling temperature. Set to ``None`` to use greedy
            decoding (deterministic, faster).
        do_sample: Whether to use sampling. Automatically set to ``True``
            when ``temperature`` is provided.
    """

    model: str = DEFAULT_MODEL
    max_new_tokens: int = 500
    default_prompt: str = DEFAULT_PROMPT
    temperature: float | None = None
    do_sample: bool = False


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class SmolVlmService(VisionService):
    """Pipecat vision service backed by a local SmolVLM model.

    Loads the model once at construction time and runs inference
    asynchronously in a thread pool so the event loop is never blocked.
    Supports CUDA, Apple MPS, Intel XPU, and CPU out of the box.

    Example — minimal usage::

        service = SmolVlmService()

    Example — custom model and generation settings::

        service = SmolVlmService(
            settings=SmolVlmService.Settings(
                model="HuggingFaceTB/SmolVLM-500M-Instruct",
                max_new_tokens=256,
                temperature=0.3,
                do_sample=True,
            )
        )

    Example — force CPU (useful for Docker environments without GPU)::

        service = SmolVlmService(use_cpu=True)

    Pipeline integration::

        pipeline = Pipeline([
            transport.input(),
            image_capture_processor,
            SmolVlmService(),
            tts_service,
            transport.output(),
        ])
    """

    Settings = SmolVlmSettings

    def __init__(
        self,
        *,
        model: str | None = None,
        use_cpu: bool = False,
        settings: SmolVlmSettings | None = None,
        **kwargs,
    ):
        """Initialise the SmolVLM service and load model weights.

        Args:
            model: *(Deprecated)* HuggingFace model identifier.
                Prefer ``settings=SmolVlmService.Settings(model=...)``.
            use_cpu: Force CPU execution even when a GPU is available.
                Useful for reproducibility or constrained environments.
            settings: Service settings. Values here take precedence over
                the deprecated ``model`` argument.
            **kwargs: Forwarded to :class:`~pipecat.services.vision_service.VisionService`.
        """
        default_settings = SmolVlmSettings()

        if model is not None:
            logger.warning(
                "SmolVlmService: the `model` constructor argument is deprecated. "
                "Pass settings=SmolVlmService.Settings(model=...) instead."
            )
            default_settings.model = model

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        # ------------------------------------------------------------------
        # Device selection
        # ------------------------------------------------------------------
        if use_cpu:
            self._device = torch.device("cpu")
            dtype = torch.float32
        else:
            self._device, dtype = detect_device()

        logger.info(f"SmolVLM — device: {self._device}, dtype: {dtype}")

        # ------------------------------------------------------------------
        # Model loading
        # ------------------------------------------------------------------
        logger.info(f"SmolVLM — loading processor from '{self._settings.model}' …")
        self._processor: AutoProcessor = AutoProcessor.from_pretrained(
            self._settings.model
        )
        logger.info("SmolVLM — processor ready")

        attn_impl = (
            "flash_attention_2" if self._device.type == "cuda" else "eager"
        )
        logger.info(
            f"SmolVLM — loading model (attention: {attn_impl}) …"
        )
        self._model: AutoModelForVision2Seq = (
            AutoModelForVision2Seq.from_pretrained(
                self._settings.model,
                torch_dtype=dtype,
                _attn_implementation=attn_impl,
            ).to(self._device)
        )
        self._model.eval()
        logger.info("SmolVLM — model ready ✓")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompt(self, text: str | None) -> str:
        """Return the effective prompt for a given frame.

        Args:
            text: Raw text from the incoming frame (may be ``None`` or blank).

        Returns:
            Stripped frame text if non-empty, otherwise the configured
            :attr:`~SmolVlmSettings.default_prompt`.
        """
        stripped = (text or "").strip()
        return stripped if stripped else self._settings.default_prompt

    def _build_generation_kwargs(self) -> dict:
        """Assemble ``generate()`` keyword arguments from current settings."""
        kwargs: dict = {"max_new_tokens": self._settings.max_new_tokens}
        if self._settings.temperature is not None:
            kwargs["temperature"] = self._settings.temperature
            kwargs["do_sample"] = True
        else:
            kwargs["do_sample"] = self._settings.do_sample
        return kwargs

    def _extract_assistant_reply(self, raw: str) -> str:
        """Strip the chat template preamble from generated text.

        Different model checkpoints may use slightly different separator
        tokens.  This method tries several known patterns before falling
        back to the full decoded string.

        Args:
            raw: Raw decoded output from ``batch_decode``.

        Returns:
            The assistant reply, stripped of leading/trailing whitespace.
        """
        for separator in ("Assistant:", "ASSISTANT:", "<assistant>"):
            if separator in raw:
                return raw.split(separator, maxsplit=1)[1].strip()
        return raw.strip()

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def _run_inference(self, image_bytes: bytes, fmt: str, size: tuple[int, int], text: str | None) -> str:
        """Synchronous inference — intended to run in a thread pool.

        Args:
            image_bytes: Raw pixel bytes from the frame.
            fmt: PIL image mode string (e.g. ``"RGB"``, ``"RGBA"``).
            size: ``(width, height)`` tuple matching ``image_bytes``.
            text: Optional prompt text from the frame.

        Returns:
            The model's generated description.
        """
        image = Image.frombytes(fmt, size, image_bytes)

        # Ensure RGB — SmolVLM does not accept RGBA or palette images
        if image.mode != "RGB":
            image = image.convert("RGB")

        prompt_text = self._build_prompt(text)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self._processor(
            text=prompt, images=[image], return_tensors="pt"
        ).to(self._device)

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs, **self._build_generation_kwargs()
            )

        decoded = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )
        return self._extract_assistant_reply(decoded[0])

    async def run_vision(self, frame: UserImageRawFrame) -> AsyncGenerator[Frame, None]:
        """Process an image frame and stream description frames.

        Runs model inference in a thread pool to keep the asyncio event
        loop unblocked.

        Args:
            frame: Incoming image frame.  ``frame.text`` is used as the
                prompt when present.

        Yields:
            :class:`~pipecat.frames.frames.VisionFullResponseStartFrame`,
            one :class:`~pipecat.frames.frames.VisionTextFrame` containing
            the description, then
            :class:`~pipecat.frames.frames.VisionFullResponseEndFrame`.
            On failure, yields a single
            :class:`~pipecat.frames.frames.ErrorFrame`.
        """
        if self._processor is None:
            yield ErrorFrame("SmolVLM processor not initialised")
            return
        if self._model is None:
            yield ErrorFrame("SmolVLM model not initialised")
            return

        logger.debug(
            f"SmolVLM — analysing image "
            f"(size={frame.size}, format={frame.format}, bytes={len(frame.image)})"
        )

        try:
            description = await asyncio.to_thread(
                self._run_inference,
                frame.image,
                frame.format,
                frame.size,
                frame.text,
            )
        except Exception as exc:
            logger.exception(f"SmolVLM inference error: {exc}")
            yield ErrorFrame(f"SmolVLM inference failed: {exc}")
            return

        logger.debug(f"SmolVLM — description: {description[:120]}…")

        yield VisionFullResponseStartFrame()
        yield VisionTextFrame(text=description)
        yield VisionFullResponseEndFrame()