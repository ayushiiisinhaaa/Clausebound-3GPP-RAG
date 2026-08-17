from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from email.utils import parsedate_to_datetime
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Callable


ARCHIVE_ROOT = "https://www.3gpp.org/ftp/Specs/archive"
VERSION_FILE_RE = re.compile(r"(?P<stem>\d{5})-(?P<code>[0-9a-z]{3})\.zip", re.I)
DATE_RE = re.compile(r"(20\d{2})[/-](\d{2})[/-](\d{2})")

CORE_CATALOG = {
    "23.501": ("System architecture for the 5G System", "SA2"),
    "23.502": ("Procedures for the 5G System", "SA2"),
    "24.501": ("Non-Access-Stratum protocol for 5G", "CT1"),
    "29.518": ("Access and Mobility Management Services", "CT4"),
    "33.501": ("Security architecture and procedures for the 5G System", "SA3"),
    "38.331": ("NR Radio Resource Control protocol specification", "RAN2"),
    "38.413": ("NG-RAN NG Application Protocol", "RAN3"),
}


@dataclass(frozen=True)
class ArchiveVersion:
    filename: str
    release: int
    version: str
    publication_date: str
    url: str


@dataclass(frozen=True)
class CorpusArtifact:
    spec_number: str
    release: int
    version: str
    archive_url: str
    sha256: str
    docx_path: str


def decode_version(filename: str) -> tuple[int, int, int]:
    match = VERSION_FILE_RE.fullmatch(Path(filename).name)
    if not match:
        raise ValueError(f"Not a 3GPP version archive name: {filename}")
    values = tuple(int(char, 36) for char in match.group("code").lower())
    return values[0], values[1], values[2]


def archive_directory(spec_number: str, root: str = ARCHIVE_ROOT) -> str:
    series = spec_number.split(".", 1)[0]
    return f"{root}/{series}_series/{spec_number}/"


def parse_archive_listing(html: str, spec_number: str, root: str = ARCHIVE_ROOT) -> list[ArchiveVersion]:
    base = archive_directory(spec_number, root)
    stem = spec_number.replace(".", "")
    results: list[ArchiveVersion] = []
    for match in re.finditer(rf"({re.escape(stem)}-[0-9a-z]{{3}}\.zip)", html, re.I):
        filename = match.group(1)
        major, minor, patch = decode_version(filename)
        date_match = DATE_RE.search(html[match.end():match.end() + 300])
        date = "-".join(date_match.groups()) if date_match else ""
        item = ArchiveVersion(filename, major, f"{major}.{minor}.{patch}", date, base + filename)
        if not any(existing.filename.lower() == filename.lower() for existing in results):
            results.append(item)
    return sorted(results, key=lambda item: tuple(map(int, item.version.split("."))))


def select_latest_by_release(versions: list[ArchiveVersion], releases: set[int]) -> list[ArchiveVersion]:
    selected: list[ArchiveVersion] = []
    for release in sorted(releases):
        matches = [item for item in versions if item.release == release]
        if not matches:
            raise ValueError(f"No archived version found for Release {release}")
        selected.append(max(matches, key=lambda item: tuple(map(int, item.version.split(".")))))
    return selected


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Clausebound/0.1 (+3GPP corpus ingestion)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _remote_publication_date(url: str) -> str:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Clausebound/0.1 (+3GPP corpus ingestion)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        value = response.headers.get("Last-Modified", "")
    return parsedate_to_datetime(value).date().isoformat() if value else ""


def _safe_extract_docx(archive_path: Path, destination: Path) -> Path:
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(".docx")]
        if not candidates:
            legacy = [name for name in archive.namelist() if name.lower().endswith(".doc")]
            if legacy:
                raise ValueError(f"{archive_path.name} contains legacy DOC only; convert it to DOCX with a trusted local converter before ingestion")
            raise ValueError(f"{archive_path.name} does not contain a DOCX file")
        name = candidates[0]
        parts = PurePosixPath(name).parts
        if PurePosixPath(name).is_absolute() or ".." in parts:
            raise ValueError(f"Unsafe archive member: {name}")
        target = destination / Path(name).name
        with archive.open(name) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
        return target


def acquire_corpus(specs: list[str], releases: set[int], destination: Path, fetch: Callable[[str], bytes] = _fetch, root: str = ARCHIVE_ROOT) -> list[CorpusArtifact]:
    destination.mkdir(parents=True, exist_ok=True)
    archives = destination / "archives"
    documents = destination / "documents"
    archives.mkdir(exist_ok=True)
    documents.mkdir(exist_ok=True)
    manifest_path = destination / "manifest.json"
    artifacts_path = destination / "artifacts.json"
    manifest: dict[str, dict] = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else {}
    existing_artifacts = json.loads(artifacts_path.read_text("utf-8")) if artifacts_path.is_file() else []
    artifacts_by_key = {
        (item["spec_number"], int(item["release"])): CorpusArtifact(**item)
        for item in existing_artifacts
    }
    for spec in specs:
        if spec not in CORE_CATALOG:
            raise ValueError(f"Unknown catalog metadata for {spec}; add title and working group to CORE_CATALOG")
        listing = fetch(archive_directory(spec, root)).decode("utf-8", errors="replace")
        selected = select_latest_by_release(parse_archive_listing(listing, spec, root), releases)
        title, working_group = CORE_CATALOG[spec]
        for item in selected:
            archive_path = archives / item.filename
            payload = archive_path.read_bytes() if archive_path.is_file() else fetch(item.url)
            publication_date = item.publication_date
            if not publication_date and fetch is _fetch:
                publication_date = _remote_publication_date(item.url)
            digest = hashlib.sha256(payload).hexdigest()
            if not archive_path.is_file():
                archive_path.write_bytes(payload)
            release_dir = documents / f"rel-{item.release}"
            release_dir.mkdir(exist_ok=True)
            docx_path = _safe_extract_docx(archive_path, release_dir)
            for relative, metadata in list(manifest.items()):
                if metadata.get("spec_number") == spec and int(metadata.get("release", -1)) == item.release:
                    del manifest[relative]
            manifest[str(docx_path.relative_to(documents)).replace("\\", "/")] = {
                "spec_number": spec,
                "spec_title": title,
                "release": item.release,
                "version": item.version,
                "publication_date": publication_date,
                "working_group": working_group,
                "archive_url": item.url,
                "sha256": digest,
            }
            artifacts_by_key[(spec, item.release)] = CorpusArtifact(spec, item.release, item.version, item.url, digest, str(docx_path))
            print(f"Acquired TS {spec} Rel-{item.release} V{item.version}", flush=True)
    artifacts = [artifacts_by_key[key] for key in sorted(artifacts_by_key)]
    manifest_path.write_text(json.dumps(manifest, indent=2), "utf-8")
    artifacts_path.write_text(json.dumps([asdict(item) for item in artifacts], indent=2), "utf-8")
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire version-pinned 3GPP DOCX specifications from the official archive")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--spec", action="append", dest="specs", choices=sorted(CORE_CATALOG), help="Repeat for each specification; defaults to the core catalog")
    parser.add_argument("--release", action="append", type=int, dest="releases", choices=range(15, 19), help="Repeat for each release; defaults to 15–18")
    args = parser.parse_args()
    artifacts = acquire_corpus(args.specs or list(CORE_CATALOG), set(args.releases or range(15, 19)), args.destination)
    print(f"Acquired {len(artifacts)} version-pinned documents in {args.destination}")


if __name__ == "__main__":
    main()
