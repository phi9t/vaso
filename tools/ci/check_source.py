"""Exercise the source distribution without a registry, GPU, estate or checkout history."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
FOUNDRY = ROOT / "foundry"


def main() -> int:
    if sys.version_info < (3, 11):
        print("Source checks require Python 3.11 or newer.", file=sys.stderr)
        return 2

    checks = (
        ("Reader paths and build matrix", ROOT, ["tools/ci/check_source_test.py"]),
        ("Package features", ROOT, ["foundry/tools/feature_manifest_guard.py"]),
        ("Offline build policy", ROOT, ["foundry/tools/no_spack_guard.py"]),
        ("Test boundaries", ROOT, ["foundry/tools/hermetic_test_guard.py"]),
        ("Build, recovery and cache fixtures", FOUNDRY, [
            "-m", "unittest", "tools.build_inputs_test", "tools.build_variants_test",
            "tools.build_progress_test", "tools.build_session_test", "tools.build_report_test",
            "tools.build_artifacts_test",
        ]),
        ("Runtime criteria and workload fixtures", FOUNDRY, [
            "-m", "unittest", "workloads.criteria_test", "workloads.nanogpt_speedrun.orchestrate_test",
            "workloads.nanogpt_speedrun.attest_test", "workloads.nanogpt_speedrun.wheel_runtime_test",
        ]),
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    for key in ("VASO_ESTATE_ROOT", "VASO_AGENT", "VASO_AGENT_IO_ROOT", "VASO_BAZEL_OB", "PYTHONPATH"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as scratch:
        env.update(TEST_TMPDIR=scratch, TMPDIR=scratch)
        for name, cwd, args in checks:
            print(f"{name} ... ", end="", flush=True)
            result = subprocess.run(
                [sys.executable, "-B", *args], cwd=cwd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if result.returncode:
                print("FAILED", flush=True)
                sys.stderr.buffer.write(result.stdout)
                print(f"Rerun from {cwd.relative_to(ROOT)} with python3 -B {' '.join(args)}", file=sys.stderr)
                return 1
            print("ok", flush=True)
    print("\nSource checks passed. Native builds and GPU qualification are separate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
