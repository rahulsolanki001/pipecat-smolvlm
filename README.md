# pipecat-smolvlm

A community integration that brings [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) vision-language models into [Pipecat](https://github.com/pipecat-ai/pipecat) voice agent pipelines.

SmolVLM is a family of compact, instruction-tuned vision-language models from HuggingFace that run entirely on your own hardware — no external API calls, no per-image billing, no data leaving your infrastructure.

---

## Models

| Key | HuggingFace ID | VRAM (fp32 CPU) | Notes |
|-----|---------------|-----------------|-------|
| `256M` | `HuggingFaceTB/SmolVLM-256M-Instruct` | ~1 GB | Default. Fastest, lowest VRAM. |
| `500M` | `HuggingFaceTB/SmolVLM-500M-Instruct` | ~2 GB | Better scene understanding. |
| `2B`   | `HuggingFaceTB/SmolVLM-2B-Instruct`   | ~8 GB | Highest quality. Needs GPU. |

All three checkpoints are interchangeable via the `model` setting.

---

## Installation

```bash
# Core install
pip install pipecat-smolvlm

# With Flash Attention 2 (CUDA only — significant speedup)
pip install "pipecat-smolvlm[flash-attn]"

# Intel XPU support
pip install "pipecat-smolvlm[xpu]"
```

Model weights are downloaded from HuggingFace on first use and cached in `~/.cache/huggingface/`.

---

## Quick start

```python
from pipecat_smolvlm import SmolVlmService

# Default: SmolVLM-256M-Instruct, auto device detection
service = SmolVlmService()

# Custom model and generation settings
service = SmolVlmService(
    settings=SmolVlmService.Settings(
        model="HuggingFaceTB/SmolVLM-500M-Instruct",
        max_new_tokens=256,
        default_prompt="What objects can you see?",
        temperature=0.3,
        do_sample=True,
    )
)

# Force CPU (no GPU required)
service = SmolVlmService(use_cpu=True)
```

Drop `SmolVlmService` into any Pipecat `Pipeline` wherever a `VisionService` is expected:

```python
pipeline = Pipeline([
    transport.input(),
    image_capture_processor,   # converts camera frames → UserImageRawFrame
    SmolVlmService(),
    vision_to_speech,          # VisionTextFrame → TextFrame
    tts_service,
    transport.output(),
])
```

---

## Settings reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `model` | `str` | `HuggingFaceTB/SmolVLM-256M-Instruct` | HuggingFace model ID or local path |
| `max_new_tokens` | `int` | `500` | Maximum tokens to generate per image |
| `default_prompt` | `str` | `"Describe the given image."` | Fallback prompt when frame carries no text |
| `temperature` | `float \| None` | `None` | Sampling temperature. `None` = greedy decoding |
| `do_sample` | `bool` | `False` | Enable sampling without a fixed temperature |

---

## Per-image prompts

Pass a custom prompt in the `text` field of `UserImageRawFrame`:

```python
frame = UserImageRawFrame(
    image=raw_bytes,
    size=(width, height),
    format="RGB",
    text="Is there a person in this image? Answer yes or no.",
)
```

If `frame.text` is empty or `None`, the service falls back to `settings.default_prompt`.

---

## Device selection

The service automatically picks the best available device:

| Priority | Device | dtype |
|----------|--------|-------|
| 1 | Intel XPU (if `intel-extension-for-pytorch` installed) | float32 |
| 2 | CUDA GPU | bfloat16 |
| 3 | Apple MPS (M-series) | bfloat16 |
| 4 | CPU (fallback) | float32 |

Pass `use_cpu=True` to the constructor to override this and force CPU.

---

## Examples

### Foundational — camera description over voice

Describes whatever a WebRTC participant's camera sees each time they speak.

```bash
export DAILY_API_KEY=...
export CARTESIA_API_KEY=...

python examples/foundational/smolvlm_basic.py \
    --room-url https://yourapp.daily.co/my-room \
    --model 500M \
    --prompt "Describe what you see in one sentence."
```

See [`examples/foundational/smolvlm_basic.py`](examples/foundational/smolvlm_basic.py) for the full source.

---

## Architecture notes

### Thread safety

`SmolVlmService.run_vision` runs the synchronous HuggingFace inference in `asyncio.to_thread`, so the event loop is never blocked. Each call holds the GIL only during the actual `model.generate()` call.

### Frame flow

```
UserImageRawFrame
        │
  SmolVlmService.run_vision()
        │
  ├─ VisionFullResponseStartFrame
  ├─ VisionTextFrame(text="…")
  └─ VisionFullResponseEndFrame
```

On error a single `ErrorFrame` is yielded instead.

### Image format handling

Incoming frames are converted to `RGB` before processing so the service handles `RGBA`, `L`, and palette-mode images transparently.

---

## Development

```bash
git clone https://github.com/pipecat-ai/pipecat-community
cd pipecat-community/integrations/smolvlm

pip install -e ".[dev]"

# Lint
ruff check .

# Type check
mypy pipecat_smolvlm

# Tests
pytest
```

---

## License

BSD 2-Clause. See [LICENSE](LICENSE) for details.

The SmolVLM model weights are released by HuggingFace under the Apache 2.0 license.