from pathlib import Path
import tarfile
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
dist = root / "dist"
wheel, = dist.glob("*.whl")
source, = dist.glob("*.tar.gz")
sources = {p.relative_to(root).as_posix() for p in (root / "reserving_studio_core").rglob("*") if p.is_file()}
# The package's Python modules are checked separately below. Its short README is
# metadata, read by setuptools and included in the generated METADATA, not as a module.
module_sources = {p for p in sources if p.endswith(".py") or p.endswith(".csv")}

with ZipFile(wheel) as archive:
    members = set(archive.namelist())
    assert archive.testzip() is None
    assert all(x.startswith(("reserving_studio_core/", "reserving_studio_core-")) for x in members)
    packaged = {x for x in members if x.startswith("reserving_studio_core/")}
    assert packaged == module_sources, sorted(packaged.symmetric_difference(module_sources))
    for name in packaged:
        assert archive.read(name) == (root / name).read_bytes(), name
    metadata = archive.read("reserving_studio_core-0.1.0.dist-info/METADATA").decode()
    assert (root / "reserving_studio_core/README.md").read_text().strip() in metadata
    licenses = {x for x in members if x.endswith("/licenses/LICENSE")}
    assert len(licenses) == 1
    assert archive.read(next(iter(licenses))) == (root / "LICENSE").read_bytes()

with tarfile.open(source) as archive:
    members = archive.getmembers()
    prefix, = {Path(x.name).parts[0] for x in members}
    paths = {str(Path(x.name).relative_to(prefix)) for x in members if x.isfile()}
    allowed = {"LICENSE", "README.md", "pyproject.toml", "MANIFEST.in", "PKG-INFO", "setup.cfg",
               "examples/run_headless.py", "examples/config_quarterly.yml"} | sources
    generated = {"reserving_studio_core.egg-info/PKG-INFO", "reserving_studio_core.egg-info/SOURCES.txt",
                 "reserving_studio_core.egg-info/dependency_links.txt", "reserving_studio_core.egg-info/requires.txt",
                 "reserving_studio_core.egg-info/top_level.txt"}
    assert paths <= allowed | generated and (allowed - {"MANIFEST.in", "PKG-INFO", "setup.cfg"}) <= paths, sorted(paths)
    assert not any(name.startswith(("tests/", "source/", "docs/", ".github/", "sessions/")) or ".env" in name for name in paths)
    for name in sources | {"LICENSE", "README.md", "pyproject.toml", "examples/run_headless.py", "examples/config_quarterly.yml"}:
        assert archive.extractfile(f"{prefix}/{name}").read() == (root / name).read_bytes(), name
print("Exact wheel/source files and sdist allowlist verified")
