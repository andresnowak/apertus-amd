"""Exercise the imported-image helper with a temporary site and image store."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/register-image.py"
REFERENCE = "registry.example/project/image:test"


@pytest.fixture
def inputs(tmp_path):
    image = tmp_path / "input.sqsh"
    # SquashFS signature fixture; no container is imported or executed.
    image.write_bytes(b"hsqs-register-fixture")
    return image, tmp_path / "local.toml", tmp_path / "store"


def invoke(inputs):
    image, site, store = inputs
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(image), "--reference", REFERENCE,
         "--store-name", "external", "--store", str(store), "--site", str(site)],
        cwd=site.parent, capture_output=True, text=True, check=False,
    )


@pytest.mark.parametrize("original", [
    'data_root = "runs"\n',
    "[image_stores]",
    "[image_stores] # comment without a trailing newline",
    '[image_stores]\nother = "/existing"\n\n[slurm]\naccount = "team"\n',
])
def test_registration_publishes_and_preserves_other_site_settings(inputs, original):
    image, site, store = inputs
    site.write_text(original)
    expected = tomllib.loads(original)
    expected.setdefault("image_stores", {})["external"] = str(store)
    first = invoke(inputs)
    assert first.returncode == 0, first.stderr
    updated = site.read_text()
    assert tomllib.loads(updated) == expected
    if "# comment" in original:
        assert original + "\n" in updated

    checksum = sha256(image.read_bytes()).hexdigest()
    assert first.stdout == f"{checksum}\n"
    published = store / "objects" / "sha256" / checksum
    assert (published / "image.sqsh").read_bytes() == image.read_bytes()
    manifest = json.loads((published / "manifest.json").read_text())
    assert manifest["provenance"]["source"] == {"repository": "registry.example/project/image", "head": "test"}
    second = invoke(inputs)
    assert second.returncode == 0, second.stderr
    assert second.stdout == first.stdout and site.read_text() == updated


@pytest.mark.parametrize(("original", "error"), [
    ('[image_stores]\nexternal = "/different"\n', "already maps to"),
    ('image_stores = {}\n', "Cannot declare"),
    ('notes = """\n[image_stores]\n"""\n[image_stores]\n', "without changing other settings"),
])
def test_preflight_rejects_conflicting_or_invalid_edits_without_writes(inputs, original, error):
    _, site, store = inputs
    site.write_text(original)
    result = invoke(inputs)
    assert result.returncode != 0 and not result.stdout
    assert error in result.stderr
    assert site.read_text() == original
    assert not store.exists()
