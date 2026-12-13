"""One-time: merge the fine-tuned LoRA adapter into whisper-large-v2 and save it.

    set PYTHONPATH=src
    python scripts/merge_whisper_lora.py                       # -> WHISPER_MODEL_DIR (default models/whisper_merged)
    python scripts/merge_whisper_lora.py --out D:\\models\\whisper_merged

Downloads the base model (~6 GB) and the adapter from Hugging Face, merges them
on the CPU in float32 (more stable than half precision), and writes sharded
safetensors plus the processor files. Run it once; the app then just loads the
result. (The legacy app did this automatically at startup, and because its
"is the model there?" check missed 4-shard layouts it re-ran the merge on every
start.)

Needs requirements/ml.txt. HF_TOKEN is read from the environment / .env if the
adapter is private. NOT exercised in the migration tests: it needs the large
downloads, so run it deliberately.
"""

import argparse
import gc
import logging
import sys
from pathlib import Path

from quickserve.core.config import get_settings
from quickserve.services.asr.local_whisper import has_model_weights

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("merge_whisper_lora")


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(settings.whisper_model_dir))
    parser.add_argument("--base", default=settings.whisper_base_model)
    parser.add_argument("--adapter", default=settings.whisper_adapter_model)
    parser.add_argument("--force", action="store_true", help="overwrite an existing merged model")
    args = parser.parse_args()

    if has_model_weights(args.out) and not args.force:
        print(f"A merged model already exists in {args.out}. Use --force to overwrite.")
        return 0

    try:
        import torch
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError as exc:
        print(f"Missing ML dependency ({exc.name}). Install requirements/ml.txt first.", file=sys.stderr)
        return 1

    token = settings.hf_token.get_secret_value() if settings.hf_token else None
    args.out.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processor from %s", args.adapter)
    processor = WhisperProcessor.from_pretrained(args.adapter, token=token)

    logger.info("Loading base model %s (float32, CPU)", args.base)
    base = WhisperForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.float32, low_cpu_mem_usage=True, device_map="cpu", token=token
    )

    logger.info("Applying LoRA adapter %s", args.adapter)
    with_adapter = PeftModel.from_pretrained(
        base, args.adapter, torch_dtype=torch.float32, device_map="cpu", token=token
    )

    logger.info("Merging adapter weights into the base model")
    merged = with_adapter.merge_and_unload()

    logger.info("Saving merged model to %s", args.out)
    merged.save_pretrained(args.out, safe_serialization=True, max_shard_size="2GB")
    processor.save_pretrained(args.out)

    del base, with_adapter, merged
    gc.collect()
    logger.info("Done. Set WHISPER_MODEL_DIR=%s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
