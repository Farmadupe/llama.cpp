#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["openai", "av", "matplotlib"]
# ///
"""Benchmark llama.cpp image-resize implementations during prompt preprocessing.

For each resize algo, spawn a fresh llama-server with the algo forced via
LLAMACPP_RESIZE_ALGO_OVERRIDE, send ONE chat request carrying N JPEG frames, and
read the {preprocessing_time_ns, image_resize_time_ns, algo, src_x, src_y,
dst_x, dst_y} line the server prints to stdout (and then exits on) at the first
image-encoder call.

The server is one-shot by design: it exits at the start of clip_image_batch_encode,
so the OpenAI request errors out mid-flight (expected) and the result comes from
the server's stdout, not the HTTP response.

Frames come from a source video: ffmpeg stretches each frame to a square and emits
the first N as an mjpeg-in-NUT stream on a pipe; PyAV demuxes clean per-frame
packets, so we only ever hold the (small) compressed frames, never raw framebuffers.
"""
import argparse
import base64
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass
from math import isqrt
from pathlib import Path

import av
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from openai import OpenAI

# full enum names, matching the C++ override values
ALL_ALGOS = [
    "RESIZE_ALGO_BILINEAR",
    "RESIZE_ALGO_BILINEAR_SIMD",
    "RESIZE_ALGO_BICUBIC",
    "RESIZE_ALGO_BICUBIC_SIMD",
    "RESIZE_ALGO_BICUBIC_PILLOW",
]

REPEATS = 3


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def extract_frames(video: Path, edge: int, n: int) -> list[dict]:
    """Stretch each frame to edge x edge (aspect ignored) and return the first n as
    OpenAI chat content: a text part, then one base64 JPEG image_url part per frame.

    ffmpeg emits an mjpeg-in-NUT stream; PyAV demuxes clean per-frame packets, so we
    never scan a concatenated bytestream or assume the JPEG marker layout.
    """
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-an", "-sn",
        "-i", str(video),
        "-filter:v", f"scale={edge}:{edge}:force_original_aspect_ratio=disable,setsar=1",
        "-frames:v", str(n),
        "-f", "nut", "-codec:v", "mjpeg", "-qscale:v", "3",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        jpegs: list[bytes] = []
        with av.open(proc.stdout, format="nut") as container:
            for packet in container.demux(container.streams.video[0]):
                data = bytes(packet)
                if data:  # demux emits a trailing empty flush packet
                    jpegs.append(data)
    if len(jpegs) != n:  # authoritative count, no separate ffprobe needed
        raise SystemExit(f"expected {n} frames but got {len(jpegs)} (source video too short?)")
    content: list[dict] = [{"type": "text", "text": "describe the frames"}]
    for j in jpegs:
        b64 = base64.b64encode(j).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return content


class Server:
    """A llama-server child, ready for requests for the duration of the `with` block.

    Owns its own bind address and a free port (appended to the command on launch), so
    callers never thread host/port around. Enters once /health is green; terminates on
    exit. stderr flows to the console so server logs stay visible; stdout is captured,
    since the instrumented build prints its stats line there before exiting at the first
    image encode.
    """
    HOST = "127.0.0.1"

    def __init__(self, server_cmd: list[str], env: dict | None = None):
        self.port = free_port()
        self.env = env
        self.server_cmd = [*server_cmd, "--host", self.HOST, "--port", str(self.port)]

    def __enter__(self) -> "Server":
        self.proc = subprocess.Popen(self.server_cmd, env=self.env, stdout=subprocess.PIPE)
        self._wait_for_health()
        return self

    def __exit__(self, *exc) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.__exit__(*exc)  # close streams, wait

    def _url(self, path: str) -> str:
        return f"http://{self.HOST}:{self.port}{path}"

    def _wait_for_health(self) -> None:
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"server exited (code {self.proc.returncode}) before becoming ready")
            try:
                with urllib.request.urlopen(self._url("/health")) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.5)

    def v1_chat_completions(self, content) -> None:
        client = OpenAI(base_url=self._url("/v1"), api_key="sk-noauth", max_retries=0)
        client.chat.completions.create(
            model="local",
            messages=[{"role": "user", "content": content}],
            max_tokens=1,
        )


def prefetch_model(server_cmd: list[str]) -> None:
    """Load the server once so the -hf download happens here; benchmark runs then hit cache."""
    with Server(server_cmd):
        pass  # health reached => model downloaded and loaded; discard the instance


def run_algo(algo: str, server_cmd: list[str], content: list[dict]) -> dict:
    env = {**os.environ, "LLAMACPP_RESIZE_ALGO_OVERRIDE": algo}
    with Server(server_cmd, env) as server:
        try:
            server.v1_chat_completions(content)
        except Exception:
            pass  # server prints its stats line and exits mid-request
        out = server.proc.stdout.read()
    for line in out.splitlines():
        s = line.decode("utf-8", "ignore").strip()
        if s.startswith("{") and "preprocessing_time_ns" in s:
            return json.loads(s)
    raise SystemExit(f"[{algo}] no stats line from server (is this the instrumented build?)")


def format_results(results: dict) -> dict:
    """Convert each algo's raw per-run server stats to float seconds, dropping the _ns suffix."""
    formatted = {}
    for algo, runs in results.items():
        formatted[algo] = [{
            "preprocessing_time": d["preprocessing_time_ns"] / 1e9,
            "image_resize_time": d["image_resizing_time_ns"] / 1e9,
            # should hold steady across algos: only resize varies, so this isolates the rest
            "other_preprocessing_time": (d["preprocessing_time_ns"] - d["image_resizing_time_ns"]) / 1e9,
        } for d in runs]
    return formatted


def average_results(formatted: dict) -> dict:
    """Mean across repeats, collapsing each algo's run list to the single dict the plot expects."""
    return {algo: {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}
            for algo, runs in formatted.items()}


def plot_results(formatted: dict, config: dict, out_path: Path) -> None:
    """Stacked bars per algo (pillow dropped), linear scale: other_preprocessing_time
    (blue, the ~constant baseline) on the bottom, with image_resize_time (orange) stacked
    on top, so total bar height is the total preprocessing time. A 20% gap separates the
    bilinear group from the bicubic group for gestalt."""
    algos = [a for a in ALL_ALGOS if a in formatted and "PILLOW" not in a]
    labels = [a.replace("RESIZE_ALGO_", "").lower() for a in algos]
    resize = [formatted[a]["image_resize_time"] for a in algos]
    other = [formatted[a]["other_preprocessing_time"] for a in algos]

    # open a 20%-of-unit-spacing gap once, when the bicubic group starts
    positions = []
    shift = 0.0
    for i, a in enumerate(algos):
        if "BICUBIC" in a and shift == 0.0:
            shift = 0.2
        positions.append(i + shift)

    width = 0.8
    # constrained_layout (unlike tight_layout) reserves space for the suptitle,
    # so the real title and the secondary title below it don't overlap
    fig, ax = plt.subplots(layout="constrained")
    ax.bar(positions, other, width, label="preprocessing_other_time", color="tab:blue")
    top = ax.bar(positions, resize, width, bottom=other, label="preprocessing_resize_time", color="tab:orange")
    totals = [r + o for r, o in zip(resize, other)]
    # label atop each bar: total time (default color) then the resize-time share in gray.
    # a single Text/bar_label can only be one color, so pack two colored TextAreas inline.
    for x, total, rz in zip(positions, totals, resize):
        label = HPacker(align="center", pad=0, sep=3, children=[
            TextArea(f"{total:.2f}",  textprops=dict(fontsize=8)),
            TextArea(f"({rz:.2f})", textprops=dict(fontsize=8, color="0.5")),
        ])
        ax.add_artist(AnnotationBbox(label, (x, total), xybox=(0, 4), xycoords="data",
                                     boxcoords="offset points", box_alignment=(0.5, 0.0), frameon=False))
    ax.set_ylim(top=max(totals) * 1.12)  # headroom so the bar labels aren't clipped
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("time (s)")
    fig.suptitle(f"Prompt Preprocessing Resize Algo Time: {config['name']}",
                 fontsize=13, fontweight="bold")
    # secondary title, shrunk to sit beneath the real title above
    ax.set_title(f"resize {config['src_x']}x{config['src_y']} to "
                 f"{config['dst_x']}x{config['dst_y']}, "
                 f"{config['num_frames']} frames", fontsize=10, pad=26)
    # smaller subheader underneath, in the gap the title's pad reserves
    # num_frames frames * tokens_per_frame tokens / temporal_merger == num_image_tokens
    ax.text(0.5, 1.0,
            f"{config['temporal_merger']} frame temporal merge, "
            f"{config['tokens_per_frame']} decoder tokens per frame, "
            f"{config['num_image_tokens']} image tokens",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color="0.4")
    legend = ax.legend()
    for text in legend.get_texts():
        if text.get_text() == "preprocessing_resize_time":
            text.set_color("0.5")  # match the gray of the resize time in the bar labels
    fig.savefig(out_path, dpi=200)  # 2x the default 100 dpi: same proportions, double the pixels


@dataclass(frozen=True)
class BenchSettings:
    """One benchmark testcase. These define what is measured (so they live in code as
    constants, not CLI args); only environment knobs (video, model, binary) stay as args."""
    name: str               # testcase id; also the results/<name>/ output subdir
    num_frames: int         # frames sent to the server (preprocessing workload)
    source_edge_len: int    # stretch each source frame to this square edge length
    tokens_per_frame: int   # forced image tokens per frame; must be a square number
    temporal_merger: int    # divides output image tokens, frames preprocessed unchanged
    resize_algos: str       # "all" or comma/space-separated algo enum names


BENCH_RESIZE_GROW = BenchSettings(
    name="grow",
    num_frames=150,
    source_edge_len=400,
    tokens_per_frame=625,
    temporal_merger=1,
    resize_algos="all",
)

BENCH_RESIZE_SHRINK = BenchSettings(
    name="shrink",
    num_frames=150,
    source_edge_len=1920,
    tokens_per_frame=625,
    temporal_merger=1,
    resize_algos="all",
)

BENCHMARKS = [BENCH_RESIZE_GROW, BENCH_RESIZE_SHRINK]


def run_benchmark(settings: BenchSettings, args, results_root: Path) -> None:
    """Run one testcase across its algos and write result.json + result.png under
    results_root/<name>/."""
    if isqrt(settings.tokens_per_frame) ** 2 != settings.tokens_per_frame:
        raise SystemExit(f"[{settings.name}] tokens_per_frame must be a square number, got {settings.tokens_per_frame}")

    if settings.resize_algos.strip() == "all":
        algos = list(ALL_ALGOS)
    else:
        algos = [a for a in settings.resize_algos.replace(",", " ").split() if a]
    unknown = [a for a in algos if a not in ALL_ALGOS]
    if unknown:
        raise SystemExit(f"[{settings.name}] unknown algos {unknown}; choose from {ALL_ALGOS} or 'all'")

    # temporal merging is a token-level compression: every raw frame is still
    # resized, so the preprocessing workload (frames sent) is independent of it.
    # Only the output token count is divided by temporal_merger (see num_image_tokens).
    content = extract_frames(Path(args.video), settings.source_edge_len, settings.num_frames)

    server_cmd = [
        args.server_bin,
        "-hf", args.hf_repo,
        "--no-warmup",
        "--image-min-tokens", str(settings.tokens_per_frame),
        "--image-max-tokens", str(settings.tokens_per_frame),
        "-c", "262144",
    ]

    prefetch_model(server_cmd)
    results = {algo: [] for algo in algos}
    for _ in range(REPEATS):
        for algo in algos:
            results[algo].append(run_algo(algo, server_cmd, content))

    # forced exact per frame via --image-min/max-tokens, so the count is analytic
    num_image_tokens = settings.tokens_per_frame * settings.num_frames // settings.temporal_merger
    # resize dims are identical across algos (the C++ asserts every image resizes the
    # same way), so any algo's result carries the run's src/dst dimensions
    dims = next(iter(results.values()))[0]
    config = {**asdict(settings), "num_image_tokens": num_image_tokens,
              "src_x": dims["src_x"], "src_y": dims["src_y"],
              "dst_x": dims["dst_x"], "dst_y": dims["dst_y"]}
    formatted = format_results(results)

    out_dir = results_root / settings.name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_results(average_results(formatted), config, out_dir / "result.png")
    (out_dir / "result.json").write_text(json.dumps({"config": config, "result": formatted}, indent=2))
    print(f"[{settings.name}] wrote {out_dir / 'result.json'} and {out_dir / 'result.png'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default=str(Path(__file__).resolve().parent / "video.mp4"),
                   help="local source video (downloaded by run.sh)")
    p.add_argument("--hf-repo", default="bartowski/Qwen_Qwen3.5-0.8B-GGUF:Q2_K_L")
    p.add_argument("--server-bin", default=str(Path(__file__).resolve().parent.parent / "build-resize-bm" / "bin" / "llama-server"))
    args = p.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("required tool not found on PATH: ffmpeg")
    if not Path(args.server_bin).exists():
        raise SystemExit(f"server binary not found: {args.server_bin}\nbuild it with resize_algo_bm/compile.sh")
    if not Path(args.video).exists():
        raise SystemExit(f"source video not found: {args.video}\nrun resize_algo_bm/run.sh (it downloads the video), or pass --video")

    results_root = Path(__file__).resolve().parent / "results"
    for settings in BENCHMARKS:
        run_benchmark(settings, args, results_root)


if __name__ == "__main__":
    main()
