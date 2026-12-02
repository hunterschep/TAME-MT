import argparse
import os
import re
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_NAMES = (
    "manylinux_x86_64 manylinux_aarch64 musllinux_x86_64 "
    "musllinux_aarch64 macosx_arm64 macosx_x86_64 win_amd64"
)
PLATFORMS = PLATFORM_NAMES.split()
NEEDED = ("py.typed", "_native.pyi", "cache.schema.json", "report.schema.json", "LICENSE")
VERSION = r'(?:^version:\s*"?([^"\s]+)"?|^##\s+\[?([^\]\s]+))'
LABELS = {"alpha": "a", "beta": "b", "rc": "rc"}
NATIVE = re.compile(r"_native(\.[^.]*)?\.(so|pyd)$")


def main() -> None:
    def check(value: object, message: str) -> None:
        if not value:
            raise SystemExit(f"error: {message}")

    def pep440(value: str) -> str:
        return re.sub(r"-?(alpha|beta|rc)\.?(\d*)", lambda m: LABELS[m[1]] + (m[2] or "0"), value)

    parser = argparse.ArgumentParser()
    parser.add_argument("dist", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    tag = os.getenv("GITHUB_REF_NAME") if os.getenv("GITHUB_REF_TYPE") == "tag" else args.tag
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    version = pep440(cargo["workspace"]["package"]["version"])
    for name in ("CITATION.cff", "CHANGELOG.md"):
        match = re.search(VERSION, (ROOT / name).read_text(encoding="utf-8"), re.MULTILINE)
        check(match, f"cannot read the version from {name}")
        check(pep440((match[1] or match[2]).strip('"[]')) == version, f"wrong {name} version")
    check(tag is None or (tag[:1] == "v" and pep440(tag[1:]) == version), f"bad tag: {tag}")
    check(args.dist.is_dir(), f"no dist directory: {args.dist}")
    wheels = [path for path in args.dist.iterdir() if path.name.endswith(".whl")]
    sdists = [path for path in args.dist.iterdir() if path.name.endswith(".tar.gz")]
    check(len(sdists) == 1 and sdists[0].name == f"tame_mt-{version}.tar.gz", "bad sdist")
    platforms = []
    for path in wheels:
        check(path.name.startswith(f"tame_mt-{version}-cp311-abi3-"), f"bad wheel: {path.name}")
        found = next((p for p in PLATFORMS if all(w in path.name for w in p.split("_"))), None)
        check(found, f"bad wheel platform: {path.name}")
        platforms.append(found)
        glibc = "manylinux" not in path.name or "manylinux_2_28" in path.name
        check(glibc, f"wheel needs glibc newer than 2.28: {path.name}")
        check(zipfile.is_zipfile(path), f"not a wheel: {path.name}")
        with zipfile.ZipFile(path) as archive:
            names = [n.rsplit("/", 1)[-1] for n in archive.namelist()]
        missing = [name for name in NEEDED if name not in names]
        check(not missing, f"{path.name} lacks {', '.join(missing)}")
        check(any(NATIVE.match(name) for name in names), f"{path.name} lacks the native extension")
    check(len(wheels) == len(set(platforms)) == 7, f"bad wheel platforms: {platforms}")


if __name__ == "__main__":
    main()
