"""Console logging for the CLIs, with third-party chatter filtered out."""

from __future__ import annotations

import logging
import os
import warnings

NOISY = ("httpx", "httpcore", "huggingface_hub", "transformers", "sentence_transformers",
         "trafilatura", "urllib3", "torch")


def setup_logging(verbose: bool = False) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if verbose:
        return
    warnings.filterwarnings("ignore", module="urllib3")
    warnings.filterwarnings("ignore", message=".*SOCKS.*")
    # Some libraries reset their own logger levels, so filter at the handler as well.

    def quiet(record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not record.name.startswith(NOISY)

    def no_hf_token_nag(record: logging.LogRecord) -> bool:
        return "HF_TOKEN" not in record.getMessage()

    for h in logging.getLogger().handlers:
        h.addFilter(quiet)
        h.addFilter(no_hf_token_nag)
    logging.getLogger("trafilatura").setLevel(logging.ERROR)
