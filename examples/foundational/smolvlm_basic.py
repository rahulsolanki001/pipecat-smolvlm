"""examples/foundational/smolvlm_basic.py

Foundational example: describe images captured from a WebRTC participant
and speak the description aloud using a TTS service.

Architecture
------------

    WebRTC participant (camera + mic)
        │
        ├─ video frames ──▶ UserImageRawFrame
        │                        │
        │                   SmolVlmService        ← local vision model
        │                        │
        │               VisionTextFrame("A person…")
        │                        │
        │                  CartesiaTTSService      ← swap for any TTS
        │                        │
        └─ audio frames ◀────────┘

Usage
-----

    # 1. Install dependencies
    pip install pipecat-smolvlm "pipecat-ai[daily,cartesia,silero]"

    # 2. Set required env vars
    export DAILY_API_KEY=<your-daily-api-key>
    export CARTESIA_API_KEY=<your-cartesia-api-key>

    # 3. Run
    python examples/foundational/smolvlm_basic.py \
        --room-url https://yourapp.daily.co/room-name

    # Optional flags
    #   --model 500M          use the 500M parameter model
    #   --max-tokens 256      shorten / lengthen descriptions
    #   --use-cpu             force CPU inference
    #   --prompt "What objects are in the frame?"  custom vision prompt
"""

import argparse
import asyncio
import os

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    Frame,
    TextFrame,
    TranscriptionFrame,
    UserImageRawFrame,
    VisionTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia import CartesiaTTSService
from pipecat.transports.services.daily import DailyParams, DailyTransport

from pipecat_smolvlm import SMOLVLM_MODELS, SmolVlmService


# ---------------------------------------------------------------------------
# Helper processor: forward latest camera frame on each transcript trigger
# ---------------------------------------------------------------------------

class ImageCaptureProcessor(FrameProcessor):
    """Holds the most recent camera frame and re-emits it when the user
    finishes speaking (i.e. when a :class:`TranscriptionFrame` arrives).

    This creates a simple "look at what I'm showing you" interaction
    without requiring a separate capture button.
    """

    def __init__(self, prompt: str | None = None):
        super().__init__()
        self._latest_image: UserImageRawFrame | None = None
        self._prompt = prompt

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserImageRawFrame):
            # Store the latest frame but don't push it downstream yet
            self._latest_image = frame
            return

        if isinstance(frame, TranscriptionFrame) and self._latest_image is not None:
            # User said something — describe the current camera frame
            image_frame = self._latest_image
            if self._prompt:
                image_frame = UserImageRawFrame(
                    image=image_frame.image,
                    size=image_frame.size,
                    format=image_frame.format,
                    text=self._prompt,
                )
            logger.debug("ImageCaptureProcessor: forwarding camera frame for analysis")
            await self.push_frame(image_frame, direction)
            return

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Helper processor: convert VisionTextFrame → TextFrame for TTS
# ---------------------------------------------------------------------------

class VisionToSpeechProcessor(FrameProcessor):
    """Converts :class:`VisionTextFrame` to :class:`TextFrame` so that
    downstream TTS services receive speakable text.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, VisionTextFrame):
            logger.info(f"Vision description: {frame.text}")
            await self.push_frame(TextFrame(text=frame.text), direction)
            return

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main(args: argparse.Namespace):
    transport = DailyTransport(
        room_url=args.room_url,
        token=None,
        bot_name="SmolVLM Bot",
        params=DailyParams(
            audio_out_enabled=True,
            camera_out_enabled=False,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            transcription_enabled=True,
        ),
    )

    model_id = SMOLVLM_MODELS.get(args.model, args.model)

    vision_service = SmolVlmService(
        settings=SmolVlmService.Settings(
            model=model_id,
            max_new_tokens=args.max_tokens,
            default_prompt=args.prompt or "Describe this image concisely in one or two sentences.",
        ),
        use_cpu=args.use_cpu,
    )

    tts_service = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        voice_id="a0e99841-438c-4a64-b679-ae501e7d6091",  # Barbershop Man
    )

    pipeline = Pipeline(
        [
            transport.input(),
            ImageCaptureProcessor(prompt=args.prompt),
            vision_service,
            VisionToSpeechProcessor(),
            tts_service,
            transport.output(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(allow_interruptions=True),
    )

    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(transport, participant):
        logger.info(f"Participant joined: {participant['id']}")
        await transport.capture_participant_video(
            participant["id"], framerate=1, video_source="camera"
        )
        await task.queue_frames(
            [
                TextFrame(
                    "Hello! I can see your camera. Say anything and I'll describe what I see."
                )
            ]
        )

    @transport.event_handler("on_participant_left")
    async def on_participant_left(transport, participant, reason):
        logger.info(f"Participant left — stopping pipeline")
        await task.cancel()

    runner = PipelineRunner()
    await runner.run(task)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SmolVLM basic example — describe camera frames via voice"
    )
    parser.add_argument(
        "--room-url",
        required=True,
        help="Daily.co room URL, e.g. https://yourapp.daily.co/my-room",
    )
    parser.add_argument(
        "--model",
        default="256M",
        choices=list(SMOLVLM_MODELS.keys()),
        help="SmolVLM model size (default: 256M)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum tokens for vision description (default: 200)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Fixed prompt sent with every image. Overrides the default.",
    )
    parser.add_argument(
        "--use-cpu",
        action="store_true",
        help="Force CPU inference (no GPU required)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))