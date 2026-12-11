#!/usr/bin/env python3
"""Serial, logged preparation and offline builds of the supported wheel variants.

The CLI selects a matrix; Runner sequences preflight, input preparation, and
builds. Pinned bytes belong to build_inputs; durable commands and run records
belong to build_session; build_report stores and selects reports;
build_progress renders them; build_artifacts discovers wheel outputs from
Bazel events.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import cached_property
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from urllib.parse import urlparse

from build_artifacts import (
    artifact_size_mismatches,
    build_event_artifacts,
    check_wheel_files,
    missing_wheel_targets,
)
from build_inputs import (
    Asset,
    InputStore,
    digest,
    plan_mirrors,
    rules_python_asset_from_mirror,
    selected_assets,
)
from build_progress import Console, plan_text
from build_report import latest_report, report_paths
from build_session import (
    RUN_DIRECTORY,
    BuildSession,
    StageFailure,
    abandon_stale_run,
    disk_cache,
    planned_variants,
    output_base,
)
from build_selection import CUDA_LINES, PACKAGES, TARGETS, TOKENS

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = "preflight"
PREPARATION = "input preparation"
BUILDS = "native builds"
REQUIRED_GIB = 100


def selection(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    lines = list(CUDA_LINES) if args.line == "all" else [args.line]
    profiles = list(PACKAGES) if args.profile == "all" else [args.profile]
    return lines, profiles


def fetch_urls(asset: Asset, mirrors: dict[str, list[str]]) -> Iterator[str]:
    """Choose transport only. Bazel cache IDs still use the original URLs."""
    urls = asset.urls
    if any((urlparse(url).hostname or "").endswith(".invalid") for url in urls):
        urls = (*urls, *mirrors.get(asset.sha256, ()))
    for url in dict.fromkeys(urls):
        # The upstream HTTPS copy was verified against this exact legacy pin.
        if (
            asset.owner == "libedit_native"
            and url == "http://thrysoee.dk/editline/libedit-20251016-3.1.tar.gz"
            and asset.sha256 == "21362b00653bbfc1c71f71a7578da66b5b5203559d43134d2dd7719e313ce041"
        ):
            yield url.replace("http://", "https://", 1)
            continue
        parsed = urlparse(url)
        if (
            parsed.scheme == "https"
            and parsed.hostname
            and not parsed.hostname.endswith(".invalid")
        ):
            yield url


def local_assets(assets: list[Asset], mirrors: dict[str, list[str]]) -> list[Asset]:
    return sorted(
        (asset for asset in assets if not any(fetch_urls(asset, mirrors))),
        key=lambda a: (a.owner, a.sha256),
    )


def archive_name(asset: Asset) -> str:
    return asset.filename or Path(urlparse(asset.urls[0]).path).name


def build_argv(run_id: str, line: str, profile: str) -> list[str]:
    events = f"/vaso/{RUN_DIRECTORY}/{run_id}/{line}-{profile}-events.jsonl"
    return [
        "foundry/run.sh",
        "--bazel-build",
        *TARGETS[profile],
        *TOKENS[profile],
        "--remote_download_outputs=all",
        "--build_event_json_file=" + events,
    ]


def explain(args: argparse.Namespace) -> dict:
    """Read checked-in recipes only. Never open an estate or create a session."""
    lines, profiles = selection(args)
    estate = Path("$VASO_ESTATE_ROOT")
    output = estate / RUN_DIRECTORY / "<run-id>"
    variants = planned_variants(estate, output, lines, profiles, TARGETS)
    for row in variants:
        del row["status"], row["artifacts"]
        line, profile = row["line"], row["profile"]
        row["disk_cache"] = str(disk_cache(estate, line))
        row["build_argv"] = (
            [] if args.prepare_only else build_argv(output.name, line, profile)
        )

    # The Python runtime pin depends on the prepared module mirror. Only
    # repository-declared inputs with no eligible mirror belong in this list.
    assets = selected_assets(ROOT, profiles)
    mirrors = plan_mirrors(ROOT, lines, profiles)
    local_inputs = [
        {"owner": asset.owner, "filename": archive_name(asset), "sha256": asset.sha256}
        for asset in local_assets(assets, mirrors)
    ]
    return {
        "schema_version": 1,
        "mode": "prepare-only" if args.prepare_only else "build",
        "phases": [PREFLIGHT, PREPARATION] + ([] if args.prepare_only else [BUILDS]),
        "required_gib": REQUIRED_GIB,
        "fetch": args.fetch,
        "seed_estate": args.seed_estate is not None,
        "local_inputs": local_inputs,
        "variants": variants,
        **report_paths(output),
    }


class Runner:
    """Apply Foundry build policy using a durable session and verified input store."""

    def __init__(
        self,
        args: argparse.Namespace,
        repo_root: Path = ROOT,
        console: Console | None = None,
        lock_fd: int | None = None,
    ):
        self.args, self.root = args, repo_root
        self.estate = args.estate_root.expanduser().resolve()
        self.lines, self.profiles = selection(args)
        self.run = BuildSession(
            repo_root,
            self.estate,
            self.lines,
            self.profiles,
            TARGETS,
            console=console if console is not None else Console(color=args.color),
            status_interval=args.status_interval,
            lock_fd=lock_fd,
        )
        self.inputs = InputStore(
            self.estate,
            seed_estate=args.seed_estate,
        )

    @cached_property
    def mirrors(self) -> dict[str, list[str]]:
        return plan_mirrors(self.root, self.lines, self.profiles)

    def execute(self):
        self.preflight()
        self.prepare_inputs()
        self.run.check_source()
        if self.args.prepare_only:
            self.run.report["status"] = "prepared"
            return
        self.run.set_phase(BUILDS)
        for line in self.lines:
            for profile in self.profiles:
                self.build_variant(line, profile)
        self.run.report["status"] = "built"

    def prepare_asset(self, asset: Asset, verified: Path | None = None):
        source = verified or self.inputs.find(asset)
        if source is None:
            if not self.args.fetch:
                raise RuntimeError(
                    f"missing pinned input {asset.owner} sha256={asset.sha256}; supply --seed-estate or --fetch"
                )
            downloads = self.estate / "vaso/cache/build-inputs"
            downloads.mkdir(parents=True, exist_ok=True)
            source = downloads / asset.sha256
            partial = downloads / (asset.sha256 + "." + self.run.output.name + ".part")
            for url in fetch_urls(asset, self.mirrors):
                pin_env = ["env", f"INSULA_FETCH_SHA256={asset.sha256}"]
                try:
                    self.run.stage(
                        "acquire-" + asset.sha256[:12],
                        [
                            *pin_env,
                            str(self.root / "insula/run.sh"),
                            "--line",
                            self.lines[0],
                            "--workspace",
                            str(self.root),
                            "--phase",
                            "fetch",
                            "--",
                            "/usr/bin/curl",
                            "-fL",
                            "--proto",
                            "=https",
                            "--tlsv1.2",
                            "--retry",
                            "3",
                            "--connect-timeout",
                            "30",
                            "--max-time",
                            "7200",
                            "-o",
                            "/vaso/cache/build-inputs/" + partial.name,
                            url,
                        ],
                        self.lines[0],
                        self.profiles[0],
                    )
                    actual = digest(partial)
                    if actual == asset.sha256:
                        os.replace(partial, source)
                        break
                    self.run.report.setdefault("integrity_failures", []).append(
                        {
                            "owner": asset.owner,
                            "expected": asset.sha256,
                            "actual": actual,
                        }
                    )
                    self.run.save()
                except StageFailure:
                    pass  # Preserve failed acquisition attempts; try the next declared mirror.
                finally:
                    partial.unlink(missing_ok=True)
            else:
                raise RuntimeError(
                    f"cannot acquire pinned input {asset.owner} sha256={asset.sha256}; curated archives need --seed-estate"
                )
        if not self.inputs.installed(asset, source):
            self.inputs.install(asset, source)
        self.run.report["inputs_prepared"] = (
            self.run.report.get("inputs_prepared", 0) + 1
        )

    def build_variant(self, line: str, profile: str):
        with self.run.variant(line, profile) as variant:
            self.run.stage(
                f"build-{line}-{profile}",
                build_argv(self.run.output.name, line, profile),
                line,
                profile,
            )
            artifacts = build_event_artifacts(
                Path(variant["build_events"]), Path(variant["output_base"])
            )
            variant["artifacts"] = artifacts
            if not artifacts:
                raise RuntimeError(
                    f"{line}/{profile}: build passed but Bazel reported no release wheels; "
                    f"see {variant['build_events']}"
                )
            missing = [
                artifact["path"] for artifact in artifacts if not artifact["exists"]
            ]
            if missing:
                raise RuntimeError(
                    f"{line}/{profile}: Bazel release wheels are not materialized: "
                    + ", ".join(missing)
                )
            mismatches = artifact_size_mismatches(artifacts)
            if mismatches:
                raise RuntimeError(
                    f"{line}/{profile}: release wheel sizes differ from the inventory: "
                    + ", ".join(mismatches)
                    + f"; see {variant['build_events']}"
                )
            uncovered = missing_wheel_targets(
                artifacts, Path(variant["output_base"]), TARGETS[profile]
            )
            if uncovered:
                raise RuntimeError(
                    f"{line}/{profile}: Bazel reported no release wheels for: "
                    + ", ".join(uncovered)
                    + f"; see {variant['build_events']}"
                )

    def preflight(self):
        self.run.set_phase(PREFLIGHT)
        self.run.stage(
            "materialize",
            [
                sys.executable,
                "-B",
                "insula/estate/estate.py",
                "--root",
                str(self.estate),
                "--required-gib",
                str(REQUIRED_GIB),
                "--materialize",
            ],
            self.lines[0],
            self.profiles[0],
        )
        for line in self.lines:
            self.run.stage(
                "doctor-" + line,
                [
                    "insula/execution/doctor.sh",
                    "preflight",
                    "--estate-root",
                    str(self.estate),
                    "--line",
                    line,
                    "--rootfs-lock",
                    "foundry/rootfs/cuda_ecosystem.lock.json",
                ],
                line,
                self.profiles[0],
            )
            self.run.stage(
                "tools-" + line,
                [
                    sys.executable,
                    "-B",
                    "insula/rootfs/foundry_tools.py",
                    "--rootfs",
                    str(self.estate / f"rootfs-lines/{line}/rootfs"),
                    "--verify",
                ],
                line,
                self.profiles[0],
            )

    def require_inputs(self, assets: list[Asset]) -> dict[Asset, Path]:
        """Verify required blobs as a batch before any downloads or cache writes."""
        sources, missing = {}, []
        pool = ThreadPoolExecutor(max_workers=4)
        try:
            for asset, path in zip(assets, pool.map(self.inputs.find, assets)):
                if path is None:
                    missing.append(asset)
                else:
                    sources[asset] = path
        finally:
            pool.shutdown(cancel_futures=True)
        if missing:
            inventory = self.run.output / "missing-inputs.json"
            records = [
                dict(vars(asset), filename=archive_name(asset)) if self.args.fetch else vars(asset)
                for asset in missing
            ]
            inventory.write_text(json.dumps(records, indent=2) + "\n")
            if self.args.fetch:
                names = ", ".join(record["filename"] for record in records)
                raise RuntimeError(
                    f"Missing or incorrect local archives ({names}). "
                    "Supply matching files in sources/native/distdir/ in the estate "
                    f"or --seed-estate. See {inventory} for SHA-256 pins."
                )
            raise RuntimeError(
                f"{len(missing)} pinned inputs missing; see {inventory}; supply --seed-estate or --fetch"
            )
        return sources

    def prepare_inputs(self):
        self.run.set_phase(PREPARATION)
        assets = selected_assets(self.root, self.profiles)
        # Check local-only archives before any download. Reuse verified paths
        # below so large archives need only one lookup.
        sources = {}
        if self.args.fetch:
            sources = self.require_inputs(local_assets(assets, self.mirrors))
        mirror = [
            sys.executable,
            "-B",
            "foundry/tools/bcr_mirror.py",
            "--estate-root",
            str(self.estate),
        ]
        self.run.stage(
            "modules",
            mirror + ([] if self.args.fetch else ["--offline"]),
            self.lines[0],
            self.profiles[0],
        )
        runtime = rules_python_asset_from_mirror(self.root, self.estate)
        assets = list(dict.fromkeys([*assets, runtime]))
        self.run.report.update(
            inputs_total=len(assets), inputs_prepared=0, current_input=None
        )
        self.run.event("inputs_planned", count=len(assets))
        self.run.save()
        if not self.args.fetch:
            sources = self.require_inputs(assets)
        for index, asset in enumerate(assets, start=1):
            self.run.report["current_input"] = asset.owner
            self.prepare_asset(asset, sources.get(asset))
            if index == len(assets) or index % 10 == 0:
                self.run.save()
                self.run.console.stage_progress(
                    {
                        "name": "pinned inputs",
                        "duration_seconds": time.monotonic()
                        - self.run.started_monotonic,
                        "progress": f"{index}/{len(assets)} prepared; {asset.owner}",
                    }
                )
        self.run.report["current_input"] = None
        self.run.save()


def checked_wheels(report: dict, estate: Path) -> list[Path]:
    """Inspect the latest completed build without installing or importing wheels."""
    if report.get("status") != "built" or not report.get("variants"):
        raise ValueError("latest run is not a completed build. Inspect --status")
    paths = []
    checked = set()
    for row in report["variants"]:
        line, profile = row.get("line"), row.get("profile")
        if line not in CUDA_LINES or profile not in tuple(PACKAGES) or row.get("status") != "built":
            raise ValueError(f"invalid or incomplete variant: {line}/{profile}")
        if (line, profile) in checked:
            raise ValueError(f"duplicate variant: {line}/{profile}")
        checked.add((line, profile))
        base = output_base(estate, line, profile)
        artifacts = row.get("artifacts", [])
        paths.extend(check_wheel_files(artifacts, base))
        uncovered = missing_wheel_targets(artifacts, base, TARGETS[profile])
        if uncovered:
            raise ValueError("missing wheel targets: " + ", ".join(uncovered))
    lines, profiles = report.get("lines"), report.get("profiles")
    if not (
        isinstance(lines, list) and isinstance(profiles, list)
        and all(line in CUDA_LINES for line in lines)
        and all(profile in tuple(PACKAGES) for profile in profiles)
        and checked == {(line, profile) for line in lines for profile in profiles}
    ):
        raise ValueError("incomplete build matrix in latest report")
    return paths


def _run(args: argparse.Namespace) -> int:
    """Inspect or execute a parsed request; the CLI owns setup diagnostics."""
    estate = args.estate_root.expanduser().resolve()
    state_root = estate / RUN_DIRECTORY
    console = Console(color=args.color)
    if args.status or args.check_wheels:
        loaded = latest_report(state_root)
        if loaded is None:
            print(
                f"no Foundry variant runs recorded under {state_root}", file=sys.stderr
            )
            return 2
        report, _ = loaded
        if args.check_wheels:
            for path in checked_wheels(report, estate):
                print(path)
        else:
            console.final(report)
        return 0
    lock_path = state_root.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                "another variant runner owns this estate; inspect it with "
                f"foundry/build.sh --estate-root {estate} --status",
                file=sys.stderr,
            )
            return 2
        stale = abandon_stale_run(state_root)
        if stale is not None:
            print(
                f"Marked stale run {stale.get('run_id', '-')} abandoned; "
                f"summary: {stale.get('summary_path', '-')}",
                flush=True,
            )
        runner = Runner(args, console=console, lock_fd=lock.fileno())
        console.banner(runner.run.report, runner.estate)

        def interrupted(signum, _frame):
            raise InterruptedError(f"runner interrupted by signal {signum}")

        previous_term = signal.signal(signal.SIGTERM, interrupted)
        exit_code = 0
        try:
            runner.execute()
        except (InterruptedError, KeyboardInterrupt) as exc:
            runner.run.finish("interrupted", str(exc) or "runner interrupted")
            exit_code = 130
        except (OSError, ValueError, RuntimeError) as exc:
            runner.run.finish("failed", str(exc))
            exit_code = 1
        else:
            runner.run.finish(runner.run.report["status"])
        finally:
            signal.signal(signal.SIGTERM, previous_term)
        console.final(runner.run.report)
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="foundry/build.sh",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""cache model:
  Reusing the same estate and line/profile preserves that variant's Bazel
  output base. Profiles on one CUDA line also share its Bazel disk cache.
  Cache hits still require identical declared inputs and action keys.

  --seed-estate imports only SHA-256-verified source blobs. It does not import
  output bases, action-cache entries, native state, or previous build results.
  Use foundry/full_rebuild.sh for a new estate and a cold full-matrix proof.

Bazel progress legend:
  "local" means the displayed action is executing on this host.
  "disk-cache" means the disk-cache backend is enabled, not that the displayed
  action was a cache hit. Native PyTorch and jaxlib are package-sized actions;
  their internal CMake/Ninja compile steps are not separate Bazel actions.
""",
    )
    parser.add_argument(
        "--estate-root",
        type=Path,
        default=os.environ.get("VASO_ESTATE_ROOT"),
        help="owned estate with matching rootfs/tooling; defaults to VASO_ESTATE_ROOT",
    )
    parser.add_argument("--line", choices=(*CUDA_LINES, "all"), default="cu129")
    parser.add_argument("--profile", choices=(*PACKAGES, "all"), default="torch")
    parser.add_argument(
        "--seed-estate",
        type=Path,
        help="reuse verified source blobs from this estate's repository cache/distdirs",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="allow separate pinned acquisition phases; native builds remain offline",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="prepare and verify inputs without starting native builds",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--explain",
        action="store_true",
        help="show the plan and local archive requirements without an estate or downloads",
    )
    parser.add_argument(
        "--json", action="store_true", help="emit a machine-readable plan with --explain"
    )
    mode.add_argument(
        "--check-wheels",
        action="store_true",
        help="check target coverage, wheel sizes and ZIP metadata of the latest build and print paths",
    )
    mode.add_argument(
        "--status",
        action="store_true",
        help="pretty-print the latest durable run state without starting a build",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="live progress and durable-state refresh interval (default: 30)",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="terminal color mode (default: auto)",
    )
    args = parser.parse_args(argv)
    if args.json and not args.explain:
        parser.error("--json requires --explain")
    if not args.explain and not args.estate_root:
        parser.error("--estate-root or VASO_ESTATE_ROOT is required")
    if not math.isfinite(args.status_interval) or args.status_interval <= 0:
        parser.error("--status-interval must be finite and positive")
    try:
        if args.explain:
            plan = explain(args)
            print(json.dumps(plan, indent=2) if args.json else plan_text(plan))
            return 0
        args.estate_root = Path(args.estate_root)
        return _run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Foundry build: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
