"""Install built artifacts into isolated environments and run their contracts."""
import argparse
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import tarfile
import tempfile

root = Path(__file__).resolve().parents[1]
contract = root / "packaging" / "core-contract-tests"
parser = argparse.ArgumentParser()
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--wheel-only", action="store_true")
group.add_argument("--from-sdist", action="store_true")
args = parser.parse_args()


def run(argv, *, cwd, env):
    print("+", " ".join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), cwd=cwd, env=env, check=True)


with tempfile.TemporaryDirectory() as temporary:
    base = Path(temporary)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    venv = base / "env"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], env=env, check=True)
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    work = base / "run"
    work.mkdir()
    source_root = None

    if args.wheel_only:
        deps = [next((root / "dist").glob("*.whl")), "pytest==8.4.2"]
        test_files = [contract / "test_core_contract.py"]
    else:
        archive, = (root / "dist").glob("*.tar.gz")
        unpacked = base / "unpacked"
        unpacked.mkdir()
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                if (member.name.startswith("/") or ".." in Path(member.name).parts
                        or not (member.isfile() or member.isdir())):
                    raise ValueError(f"Unsafe source archive path: {member.name}")
            # Python 3.10 lacks the filter= argument. Validate every member above,
            # then extract only regular files and directories.
            tf.extractall(unpacked)
        source_root, = unpacked.iterdir()
        env["CORE_SDIST_ROOT"] = str(source_root)
        deps = ["setuptools>=77", "build", "pytest==8.4.2"]
        test_files = [contract / "test_core_contract.py", contract / "test_sdist_contract.py"]

    test_paths = []
    for test_file in test_files:
        destination = work / test_file.name
        copyfile(test_file, destination)
        test_paths.append(destination)

    run([py, "-m", "pip", "install", *deps], cwd=work, env=env)
    if args.from_sdist:
        assert source_root is not None
        run([py, "-m", "pip", "install", "--no-build-isolation", str(source_root)],
            cwd=work, env=env)
    run([py, "-m", "pytest", "-q", *test_paths], cwd=work, env=env)
    run([py, "-m", "pip", "check"], cwd=work, env=env)
    check = (
        "from importlib.util import find_spec\n"
        "assert find_spec('source') is None\n"
        "assert find_spec('dash') is None\n"
        "assert find_spec('reserving_studio_dashboard') is None\n"
    )
    run([py, "-c", check], cwd=work, env=env)
