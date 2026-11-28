"""Measure VIPI speed on pinned public fixtures."""

import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from urllib.request import urlopen

REVISION = "91eeb7d6023c57cc16375d1b7d6323447cdaffa6"
DATASET = f"https://huggingface.co/datasets/EnXan/VIPI-evaluation/resolve/{REVISION}"
FIXTURES = {
    "01-chat.png": (
        "d21a36ae76627349.png",
        "d21a36ae76627349e11e9b1d9150f27af3951149176023e2b0bde3aa1c7e46b8",
    ),
    "02-web.png": (
        "2a70929646016ac0.png",
        "2a70929646016ac0f1d89786e3f63e1c6d9357ade2f4b50934e991905e77c0dc",
    ),
    "03-dashboard.png": (
        "955ab7f6cb4e72f9.png",
        "955ab7f6cb4e72f9a1c91edcaf42bb14b8f58b3eba4eacfc42cc8209935d1be7",
    ),
    "04-code.png": (
        "c66ef90181900822.png",
        "10517e222623b47a5319d0198bd1201b8bb5f971cc7b260c0243ca57ce74dc7f",
    ),
    "05-recovery.png": (
        "f73e30f1c144b7fb.png",
        "44c279b3b89f289752578ce4d3e4f1c92ca2b2ab90bf5c631997b855fd248ec7",
    ),
}
EVENTS = {"ocr_started", "ocr_assessing", "check_started", "check_completed"}


def download_fixtures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (source, expected) in FIXTURES.items():
        with urlopen(f"{DATASET}/images/{source}", timeout=60) as download:
            data = download.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for {source}: {digest}")
        (directory / name).write_bytes(data)
    print(f"Verified {len(FIXTURES)} fixtures at dataset revision {REVISION}.")


def profile(directory, journal):
    from vipi.config import ScanOptions, cache_directory
    from vipi.detection.providers import prepare_provider
    from vipi.ocr.session import OcrSession
    from vipi.scanner import scan_image

    options = ScanOptions(ocr_mode="speed", ocr_execution_mode="local", detector="d1")
    cache = cache_directory()

    with journal.open("w", encoding="utf-8", buffering=1) as out:

        def record(**fields):
            row = json.dumps(fields, sort_keys=True)
            out.write(row + "\n")
            print(row, flush=True)

        def scan(phase, name):
            data = (directory / name).read_bytes()
            started = perf_counter()
            record(phase=phase, fixture=name, event="scan_started")

            def event(event_data):
                if event_data["type"] in EVENTS:
                    record(
                        phase=phase,
                        fixture=name,
                        event=event_data["type"],
                        seconds=round(perf_counter() - started, 3),
                    )

            result = scan_image(
                data,
                options=options,
                session=session,
                provider=provider,
                on_event=event,
            )
            elapsed = perf_counter() - started
            ocr = result.ocr
            review_seconds = [
                json.loads(path.read_text(encoding="utf-8"))["elapsed_seconds"]
                for path in (ocr.artifacts / "decisions").glob("*/response.json")
            ]
            record(
                phase=phase,
                fixture=name,
                event="scan_finished",
                wall_seconds=round(elapsed, 3),
                ocr_seconds=round(ocr.elapsed_seconds, 3),
                review_seconds=round(sum(review_seconds), 3),
                review_calls=len(review_seconds),
                ocr_passes=len(ocr.variants),
                detection_seconds=round(result.detection.elapsed_seconds, 3),
                verdict=result.detection.verdict,
                detection_errors=len(result.detection.errors),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            return len(review_seconds), not result.detection.errors

        started = perf_counter()
        provider = prepare_provider(options.resolved_detector, cache / "wolf-defender")
        with OcrSession(
            cache,
            mode=options.ocr_mode,
            model=options.resolved_ocr_model,
            decision_provider=options.resolved_decision_provider,
        ) as session:
            record(
                event="session_created",
                wall_seconds=round(perf_counter() - started, 3),
                ocr=options.resolved_ocr_model,
                reviewer=options.resolved_decision_provider,
                detector=options.resolved_detector,
            )
            reviews, success = scan("first", "05-recovery.png")
            if not reviews or not success:
                raise RuntimeError("Warm-up did not complete with a d1 visual review.")
            succeeded = [scan("warm", name)[1] for name in FIXTURES]
            if not all(succeeded):
                raise RuntimeError("Some warmed scans returned detection errors.")


def summarize_cli(report, output):
    data = json.loads(report.read_text(encoding="utf-8"))
    keys = ("status", "ocr_seconds", "ocr_passes", "detection_seconds", "verdict")
    summary = {
        "elapsed_seconds": data["elapsed_seconds"],
        "files": [
            {"fixture": Path(row["path"]).name, **{key: row.get(key) for key in keys}}
            for row in data["files"]
        ],
    }
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    operation, *paths = sys.argv[1:]
    commands = {
        "download": download_fixtures,
        "profile": profile,
        "summarize-cli": summarize_cli,
    }
    commands[operation](*(Path(path) for path in paths))
