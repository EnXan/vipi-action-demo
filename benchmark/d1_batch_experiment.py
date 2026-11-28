"""Compare real d1 scores for the same production text jobs, one at a time or batched."""

import argparse
import json
from pathlib import Path
import resource
import socket
from statistics import median
from time import perf_counter

from vipi.config import ScanOptions, cache_directory
from vipi.detection.policy import INSTRUCTIONS, QUESTION_ID, state
from vipi.detection.providers import prepare_provider
from vipi.detection.verdict import probability
from vipi.ocr.session import OcrSession
from vipi.scanner import scan_image


def block_network(*args, **kwargs):
    raise RuntimeError("Network disabled for this local inference experiment.")


class CollectJobs:
    """Return placeholders so the real scanner persists its production jobs."""

    model = "batch-experiment"
    identity = {}

    def check(self, evidence):
        return {"status": "completed", "probability": 0.0}


def collect_jobs(path, options, cache):
    with OcrSession(
        cache,
        mode=options.ocr_mode,
        model=options.resolved_ocr_model,
        decision_provider=options.resolved_decision_provider,
    ) as session:
        scan = scan_image(
            path, session=session, options=options, provider=CollectJobs()
        )
    if scan.detection.errors or scan.ocr.selection["decisions"]:
        raise RuntimeError(
            "The timing fixture must provide text jobs without visual review."
        )
    directory = scan.ocr.artifacts / "detection" / scan.detection.check_id
    return json.loads((directory / "inputs.json").read_text())["jobs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--rounds", type=int, default=1)
    arguments = parser.parse_args()
    socket.create_connection = block_network
    socket.socket.connect = block_network
    options = ScanOptions(ocr_mode="speed", ocr_execution_mode="local", detector="d1")
    cache = cache_directory()
    jobs = collect_jobs(arguments.image, options, cache)
    states = [state(job["evidence"]) for job in jobs]
    if len(states) <= 1:
        raise RuntimeError("Expected a fixture with multiple production text checks.")
    provider = prepare_provider(options.resolved_detector, cache / "wolf-defender")
    model, _, _, torch, lock = provider.runtime._runtime()
    device = next(model.parameters()).device.type
    questions = {QUESTION_ID: {"type": "noul", "instructions": INSTRUCTIONS}}
    threshold = options.detection_options()["thresholds"]["signals"]["d1"]["threshold"]

    def serial():
        return [provider.check(item)["probability"] for item in states]

    def batch():
        with lock, torch.inference_mode():
            try:
                responses = model.system_one_batch(
                    [(item, questions) for item in states]
                )
            finally:
                if device == "mps":
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
        return [
            probability(response["answers"][QUESTION_ID]["noul"])
            for response in responses
        ]

    def log(**values):
        print(json.dumps(values), flush=True)

    log(
        event="warming_up",
        device=device,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        job_kinds=[job["kind"] for job in jobs],
        threshold=threshold,
    )
    provider.check(state({"text": "The meeting begins at ten."}))

    timings = {"serial": [], "batch": []}
    for index in range(arguments.rounds):
        values = {}
        methods = [("serial", serial), ("batch", batch)]
        if index % 2:
            methods.reverse()
        for name, method in methods:
            start = perf_counter()
            values[name] = method()
            seconds = perf_counter() - start
            timings[name].append(seconds)
            log(
                event="measurement",
                method=name,
                round=index + 1,
                seconds=seconds,
                probabilities=values[name],
                cumulative_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        before, after = values["serial"], values["batch"]
        if len(before) != len(after):
            raise RuntimeError("The batch changed the number of answers.")
        log(
            event="parity",
            round=index + 1,
            maximum_absolute_delta=max(abs(a - b) for a, b in zip(before, after)),
            matching_threshold_decisions=all(
                (a >= threshold) == (b >= threshold) for a, b in zip(before, after)
            ),
        )

    old, new = median(timings["serial"]), median(timings["batch"])
    log(
        event="summary",
        device=device,
        serial_median_seconds=old,
        batch_median_seconds=new,
        serial_over_batch=old / new,
    )


if __name__ == "__main__":
    main()
