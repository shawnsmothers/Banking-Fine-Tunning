"""
FastAPI runtime for the Banking Compliance Policy Interpreter.

Important project idea:
- Fine-tuning happens in Colab.
- Colab saves a small LoRA adapter folder.
- This local FastAPI app loads the original pretrained base model plus that adapter.
- The app is adapter-only: no OpenAI fallback and no rule-based fallback.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Load local environment variables from .env if present.
# Example values: BASE_MODEL, HF_TOKEN.
load_dotenv()

# Project root is one level above this app/ folder.
ROOT_DIR = Path(__file__).resolve().parents[1]

# This must contain the downloaded adapter files from Colab.
# Expected files include adapter_config.json and adapter_model.safetensors.
ADAPTER_DIR = ROOT_DIR / "trained_models" / "banking-compliance-lora"

# The base model must be the same model used during LoRA training.
# The LoRA adapter only stores the delta/adaptation weights, not the full model.
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

# Optional Hugging Face token for gated/private models or rate limits.
HF_TOKEN = os.getenv("HF_TOKEN")

# Create the FastAPI application object.
app = FastAPI(title="Banking Compliance Policy Interpreter")

# Cache model objects globally so they are loaded once, not on every request.
# Loading a transformer model can be slow, so caching is important for API latency.
MODEL_CACHE: dict[str, Any] = {
    "tokenizer": None,
    "model": None,
    "device": None,
    "load_error": None,
}


class InterpretRequest(BaseModel):
    """Request body expected by POST /interpret."""

    # Pydantic validates that policy_text exists and is at least 10 characters.
    policy_text: str = Field(..., min_length=10)


class InterpretResponse(BaseModel):
    """Response shape returned by POST /interpret."""

    # Always local_adapter because this application is adapter-only.
    backend_used: str

    # Time taken for model inference and parsing.
    latency_ms: float

    # Parsed JSON output or raw model output with a parse warning.
    result: dict[str, Any]

    # Human-readable note for the UI.
    notes: str | None = None


def build_prompt(policy_text: str) -> str:
    """Build the same schema prompt used during notebook training.

    The adapter was trained on prompt + JSON answer examples. At inference time,
    we provide the same prompt format and ask the model to complete the JSON.
    """

    # This schema is included in the prompt so the model sees the exact output contract.
    schema = {
        "rules": [
            {
                "compliance_area": "AML | KYC | Sanctions | Recordkeeping | Transaction Monitoring | Reporting",
                "obligated_entity": "bank | financial institution",
                "customer_type": "individual | business | legal entity | any",
                "trigger_condition": "text condition that activates the rule",
                "required_action": "action the bank must perform",
                "deadline": "deadline or null",
                "threshold": "amount or null",
                "exception": "exception or null",
                "evidence_required": "record, report, or artifact needed for audit",
                "control_type": "preventive | detective | corrective",
                "risk_level": "low | medium | high",
            }
        ]
    }

    # Keep this format aligned with the notebook's short_prompt function.
    return (
        "Convert the banking compliance text into structured compliance-control JSON.\n"
        "Return only valid JSON matching this schema:\n"
        f"{json.dumps(schema)}\n\n"
        f"Text:\n{policy_text}\n\nJSON:"
    )


def load_local_adapter() -> None:
    """Load tokenizer, pretrained base model, and local LoRA adapter.

    LoRA inference is a two-part load:
    1. Load pretrained base model weights from Hugging Face.
    2. Attach the trained adapter weights downloaded from Colab.
    """

    # If the model is already loaded, do not reload it.
    # If loading already failed, keep the error until the server restarts.
    if MODEL_CACHE["model"] is not None or MODEL_CACHE["load_error"] is not None:
        return

    # The adapter folder must exist locally.
    if not ADAPTER_DIR.exists():
        MODEL_CACHE["load_error"] = f"Adapter folder not found: {ADAPTER_DIR}"
        return

    # This check catches the common Colab zip issue where files are nested too deeply.
    if not (ADAPTER_DIR / "adapter_config.json").exists():
        MODEL_CACHE["load_error"] = (
            "adapter_config.json not found directly inside "
            f"{ADAPTER_DIR}. If you downloaded a zip from Colab, move the inner "
            "banking-compliance-lora files up into this folder."
        )
        return

    try:
        # torch runs model computation and checks whether CUDA is available.
        import torch

        # PeftModel attaches LoRA adapter weights to the base model.
        from peft import PeftModel

        # AutoTokenizer converts text to token IDs; AutoModelForCausalLM loads the generator model.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Load tokenizer for the base model.
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=HF_TOKEN)

        # Some decoder-only models do not have pad_token defined.
        # Reusing eos_token is a common fix for batching/generation.
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Model loading arguments.
        # torch_dtype=float16 is faster and lighter on GPU.
        # torch_dtype=float32 is safer on CPU.
        model_kwargs = {
            "token": HF_TOKEN,
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        }

        # On GPU, let Transformers place model layers automatically.
        # On CPU, avoid low_cpu_mem_usage/meta tensor loading because it can break adapter copying.
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["low_cpu_mem_usage"] = False

        # Load pretrained base model weights.
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            **model_kwargs,
        )

        # Attach local LoRA adapter weights to the base model.
        model = PeftModel.from_pretrained(
            base_model,
            str(ADAPTER_DIR),
            low_cpu_mem_usage=False,
        )

        # eval() disables dropout and marks the model for inference.
        model.eval()

        # Store loaded objects in memory for future requests.
        MODEL_CACHE["tokenizer"] = tokenizer
        MODEL_CACHE["model"] = model
        MODEL_CACHE["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception as exc:
        # Save the error so /health can show the exact adapter/model loading problem.
        MODEL_CACHE["load_error"] = str(exc)


def extract_json(text: str) -> dict[str, Any]:
    """Parse model output into JSON.

    Models sometimes return extra text around JSON. This function first tries strict
    JSON parsing, then attempts to recover the first JSON object from the text.
    """

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # DOTALL allows the regex to match JSON spanning multiple lines.
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def local_adapter_interpret(policy_text: str) -> dict[str, Any]:
    """Generate compliance-control JSON using the local LoRA adapter."""

    # Ensure model/tokenizer/adapter are loaded before inference.
    load_local_adapter()
    if MODEL_CACHE["model"] is None:
        raise RuntimeError(MODEL_CACHE["load_error"] or "Local adapter unavailable")

    import torch

    tokenizer = MODEL_CACHE["tokenizer"]
    model = MODEL_CACHE["model"]

    # Build the same prompt format used during fine-tuning.
    prompt = build_prompt(policy_text)

    # Convert prompt text into model input tensors and move them to the model device.
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # no_grad disables gradient tracking because this is inference, not training.
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            # Maximum number of new tokens the model may generate for the answer.
            max_new_tokens=450,
            # Greedy decoding gives deterministic, repeatable demo output.
            do_sample=False,
            # Use EOS token as padding during generation if needed.
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode generated token IDs back into text.
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Causal models often return prompt + answer; remove prompt prefix when present.
    completion = decoded[len(prompt) :] if decoded.startswith(prompt) else decoded

    try:
        return extract_json(completion)
    except Exception:
        # Do not fail the UI if JSON parsing fails. Show raw output so the demo can explain quality limits.
        return {
            "rules": [],
            "raw_model_output": completion.strip(),
            "parse_warning": "The adapter responded, but the output was not valid JSON. This usually means the adapter needs more training steps or cleaner training examples.",
        }


@app.get("/health")
def health() -> dict[str, Any]:
    """Health endpoint showing model and adapter loading status."""

    load_local_adapter()
    return {
        "status": "ok" if MODEL_CACHE["model"] is not None else "adapter_not_loaded",
        "base_model": BASE_MODEL,
        "adapter_path": str(ADAPTER_DIR),
        "adapter_loaded": MODEL_CACHE["model"] is not None,
        "adapter_error": MODEL_CACHE["load_error"],
        "device": MODEL_CACHE["device"],
    }


@app.post("/interpret", response_model=InterpretResponse)
def interpret(request: InterpretRequest) -> InterpretResponse:
    """Adapter-only inference endpoint used by the Streamlit UI."""

    started = time.perf_counter()

    try:
        result = local_adapter_interpret(request.policy_text)
    except Exception as exc:
        # 503 means the service is running, but the model dependency is unavailable.
        raise HTTPException(
            status_code=503,
            detail=f"Fine-tuned LoRA adapter could not be used: {exc}",
        ) from exc

    return InterpretResponse(
        backend_used="local_adapter",
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        result=result,
        notes="Used local fine-tuned LoRA adapter only.",
    )
