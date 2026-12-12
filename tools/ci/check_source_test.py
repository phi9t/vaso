"""Check the documented public entrypoints against the distribution on disk."""

import json
from pathlib import Path
import re
import subprocess
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[2]
GUIDES = (
    "README.md", "CONTRIBUTING.md", "docs/README.md", "docs/first-build.md",
    "docs/operator-guide.md", "docs/code-tour.md", "docs/foundry.md", "docs/status.md",
    "docs/development.md", "docs/architecture.md", "docs/insula.md", "docs/estate.md",
)


def markdown(path):
    """The product guides use fenced examples, inline links and ATX headings."""
    return re.sub(r"^ *```.*?^ *``` *$", "", path.read_text(), flags=re.M | re.S)


def anchors(path):
    titles = re.findall(r"^#{1,6} +(.+)$", markdown(path), flags=re.M)
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}


class SourceDistributionTest(unittest.TestCase):
    def test_guide_links(self):
        for guide in GUIDES:
            page = ROOT / guide
            for href in re.findall(r"\]\(([^)\s]+)\)", markdown(page)):
                url = urlsplit(href)
                if url.scheme in {"https", "http", "mailto"}:
                    continue
                with self.subTest(guide=guide, href=href):
                    dest = (page.parent / unquote(url.path)).resolve() if url.path else page
                    self.assertTrue(dest.is_relative_to(ROOT) and dest.exists(), href)
                    if url.fragment and dest.suffix == ".md":
                        self.assertIn(unquote(url.fragment), anchors(dest))

    def test_first_build_has_a_seed_free_profile(self):
        jax = json.loads(self.preview("foundry/build.sh --profile jax --fetch --explain --json"))
        self.assertEqual(jax["local_inputs"], [])
        self.assertIn("//native/jaxlib:jaxlib_release_wheels", jax["variants"][0]["targets"])
        for guide in GUIDES:
            for sample in re.findall(r"^```(?:sh|bash)\n(.*?)^```", (ROOT / guide).read_text(), re.M | re.S):
                with self.subTest(guide=guide, first_line=sample.split("\n", 1)[0]):
                    subprocess.run(["bash", "-n"], input=sample, text=True, check=True)

    def test_readme_preview(self):
        # Only run fixed, read-only invocations. Never interpret prose as shell.
        readme = (ROOT / "README.md").read_text()
        single = "foundry/build.sh --line cu129 --profile torch --explain"
        matrix = "foundry/build.sh --line all --profile all --explain --json"
        for command in (single, matrix, "python3 -B tools/ci/check_source.py"):
            self.assertIn(command, readme.splitlines())
        self.assertIn("//native/pytorch:pytorch_release_wheel", self.preview(single))
        plan = json.loads(self.preview(matrix))
        self.assertEqual(plan["schema_version"], 1)
        self.assertCountEqual(
            [(row["line"], row["profile"]) for row in plan["variants"]],
            [(line, profile) for line in ("cu129", "cu130") for profile in ("torch", "jax")],
        )
        for row in plan["variants"]:
            self.assertTrue(row["targets"])
            for target in row["targets"]:
                with self.subTest(line=row["line"], profile=row["profile"], target=target):
                    self.check_target(row, target)

    @staticmethod
    def preview(command):
        return subprocess.check_output(command.split(), cwd=ROOT, text=True, timeout=60)

    def check_target(self, row, target):
        """Check static label and plan wiring. Bazel owns graph evaluation."""
        package, name = target.removeprefix("//native/").split(":")
        build = (ROOT / "foundry/native" / package / "BUILD.bazel").read_text()
        self.assertRegex(build, rf'(?m)^\s*name\s*=\s*"{re.escape(name)}"')
        self.assertIn(target, row["build_argv"])
        relative = f'{row["profile"]}/{row["line"]}/{package}.plan.json'
        self.assertIn(f"//plans:{relative}", build)
        plan = json.loads((ROOT / "foundry/plans" / relative).read_text())
        for key in ("line", "profile"):
            self.assertEqual(plan[key], row[key])


if __name__ == "__main__":
    unittest.main()
