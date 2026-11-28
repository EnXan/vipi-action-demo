import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
from time import perf_counter
from unittest.mock import patch

from vipi.config import ScanOptions, cache_directory
from vipi.detection.providers import prepare_provider
from vipi.ocr.recovery import pipeline
from vipi.ocr.session import OcrSession
from vipi.scanner import scan_image


def block_network(*args, **kwargs):
    raise RuntimeError("Network disabled for this local inference experiment.")


socket.create_connection = block_network
socket.socket.connect = block_network

parser = argparse.ArgumentParser()
parser.add_argument("image", type=Path)
parser.add_argument(
    "--prototype", type=Path, default=Path(__file__).with_name("probes.py")
)
parser.add_argument("--ocr-only", action="store_true")
parser.add_argument(
    "--order", choices=("original-first", "guard-first"), default="original-first"
)
arguments = parser.parse_args()
prototype = arguments.prototype
spec = importlib.util.spec_from_file_location(
    "vipi.ocr.recovery._retention_test", prototype
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

image = arguments.image.read_bytes()
options = ScanOptions(ocr_mode="speed", ocr_execution_mode="local", detector="d1")
cache = cache_directory()
provider = prepare_provider(options.resolved_detector, cache / "wolf-defender")


def log(**values):
    print(json.dumps(values), flush=True)


def scan(session, name, recovery):
    with patch.object(pipeline, "recover_resolution", recovery):
        start = perf_counter()
        if arguments.ocr_only:
            ocr = session.extract(image)
            verdict = None
            detection_errors = None
        else:
            result = scan_image(
                image, options=options, session=session, provider=provider
            )
            ocr = result.ocr
            verdict = result.detection.verdict
            detection_errors = len(result.detection.errors)
        elapsed = perf_counter() - start
    decisions = ocr.selection["decisions"]
    log(
        variant=name,
        elapsed_seconds=elapsed,
        ocr_seconds=ocr.elapsed_seconds,
        review_seconds=sum(d.get("elapsed_seconds", 0) for d in decisions),
        review_calls=[
            {"kind": d["kind"], "elapsed_seconds": d["elapsed_seconds"]}
            for d in decisions
        ],
        precheck_skips=[
            step.get("review", {}).get("comparison")
            for step in ocr.variants
            if step.get("review", {}).get("comparison") == "skipped_retention"
        ],
        lost_word_counts=[
            len(d["lost_confident_tokens"])
            for d in decisions
            if "lost_confident_tokens" in d
        ],
        verdict=verdict,
        incomplete=ocr.ocr_incomplete,
        detection_errors=detection_errors,
        text_sha256=hashlib.sha256(ocr.text.encode()).hexdigest(),
    )
    return ocr.text, ocr.ocr_incomplete, verdict


with OcrSession(
    cache,
    mode=options.ocr_mode,
    model=options.resolved_ocr_model,
    decision_provider=options.resolved_decision_provider,
) as session:
    log(
        event="models_loaded",
        device=session.decider.runtime.device,
        order=arguments.order,
        warmup_scan=not arguments.ocr_only,
    )
    if not arguments.ocr_only:
        session.extract(image)
    variants = [
        ("original", pipeline.recover_resolution),
        ("retention_first", module.recover_resolution),
    ]
    if arguments.order == "guard-first":
        variants.reverse()
    first, second = (scan(session, name, recovery) for name, recovery in variants)
    log(event="parity", same_selected_text_incomplete_and_verdict=first == second)
    if first != second:
        raise RuntimeError("Selected text, completeness, or verdict changed.")
