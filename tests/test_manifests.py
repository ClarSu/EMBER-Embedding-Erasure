"""Every erasure manifest row parses and points at a config or table cell that exists."""
import os
import subprocess
import unittest
from pathlib import Path

from ember import reproduce

ROOT = Path(__file__).resolve().parents[1]
HEADER = "kind\ttarget\tconcept\ttrain_eval\tfeatures_source\targs"


def manifests():
    for p in sorted(ROOT.glob("configs/**/jobs.manifest*.tsv")):
        if "train_mf_features" not in p.name:
            yield p


def rows(path):
    lines = [l for l in path.read_text().splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    return lines[0], [l.split("\t") for l in lines[1:]]


class ManifestTest(unittest.TestCase):
    def test_rows_point_at_existing_targets(self):
        cells = {(f"{m}/{model}", c) for m, model, c in reproduce.cells()}
        for path in manifests():
            header, data = rows(path)
            self.assertEqual(header, HEADER, path)
            for r in data:
                self.assertEqual(len(r), 6, (path, r))
                kind, target, concept = r[:3]
                if kind == "config":
                    self.assertTrue((ROOT / target).is_file(), (path, target))
                else:
                    self.assertEqual(kind, "reproduce", (path, r))
                    self.assertIn((target, concept), cells, path)

    def test_runner_dry_run(self):
        path = ROOT / "configs" / "reproduce" / "jobs.manifest.tsv"
        out = subprocess.run(
            ["bash", str(ROOT / "scripts" / "run_manifest.sh"), "0"],
            env={**os.environ, "DRY_RUN": "1", "MANIFEST": str(path)},
            capture_output=True, text=True, check=True).stdout
        self.assertIn("--reproduce crisp/gemma", out)


if __name__ == "__main__":
    unittest.main()
