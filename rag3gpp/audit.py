from __future__ import annotations

import argparse
from collections import defaultdict
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .indexing import load_chunks


UNANSWERABLE = [
    "What does Release 18 specify for commercial 7G launch dates?",
    "Which AMF administrator password is mandated by TS 23.501?",
    "What quantum teleportation procedure is required for registration?",
    "Which handset case color is required by the 5G System architecture?",
    "What stock investment does TS 23.501 recommend to operators?",
    "Which restaurant must an NG-RAN operator use?",
    "What is the private authentication key of a deployed AUSF?",
    "How many satellites are orbiting Mars according to TS 23.501?",
    "Who will win the next telecommunications industry award?",
    "What weather forecast is defined for network slicing?",
]

EXCLUDED_TITLES = {
    "scope", "references", "normative references", "informative references",
    "definitions", "abbreviations", "foreword", "introduction", "contents",
    "general", "overview", "general concepts", "oreword",
}


def create_candidates(chunks_path: Path, output: Path, answerable_count: int = 40, release: int = 18) -> list[dict]:
    chunks = load_chunks(chunks_path)
    candidates_by_clause: dict[tuple[str, str], list] = defaultdict(list)
    for chunk in chunks:
        key = (chunk.spec_number, chunk.clause)
        if chunk.release != release or chunk.element_type != "text":
            continue
        title = chunk.section_title.strip()
        if (
            chunk.clause == "0"
            or not (80 <= len(chunk.text) <= 2_000)
            or len(title) < 4
            or title.lower() in EXCLUDED_TITLES
            or title.lower().startswith(("figure ", "table ", "annex "))
            or not re.search(r"[A-Za-z]{4}", title)
            or re.match(r"^\s*(?:NOTE|EXAMPLE|Editor's note)\b", chunk.text, re.I)
        ):
            continue
        candidates_by_clause[key].append(chunk)
    eligible_by_spec: dict[str, list] = defaultdict(list)
    for (spec, _), candidates in candidates_by_clause.items():
        best = max(candidates, key=lambda chunk: (
            bool(re.search(r"\b(?:shall|must|required|is defined|consists of|provides|procedure)\b", chunk.text, re.I)),
            min(len(chunk.text), 1_200),
        ))
        eligible_by_spec[spec].append(best)
    selected = []
    offsets = {spec: 0 for spec in eligible_by_spec}
    while len(selected) < answerable_count:
        added = False
        for spec in sorted(eligible_by_spec):
            offset = offsets[spec]
            if offset < len(eligible_by_spec[spec]):
                selected.append(eligible_by_spec[spec][offset])
                offsets[spec] += 1
                added = True
                if len(selected) >= answerable_count:
                    break
        if not added:
            break
    if len(selected) < answerable_count:
        raise ValueError(f"Only {len(selected)} eligible genuine clauses found")
    cases = []
    for index, chunk in enumerate(selected, 1):
        cases.append({
            "id": f"real-{index:03d}",
            "question": f"According to TS {chunk.spec_number}, what is specified about {chunk.section_title}?",
            "answerable": True,
            "release": chunk.release,
            "expected_citations": [chunk.citation],
            "evidence_excerpt": chunk.text,
            "source_sha256": chunk.source_sha256,
            "audit": {"status": "pending", "auditor": "", "timestamp": ""},
        })
    for offset, question in enumerate(UNANSWERABLE, len(cases) + 1):
        cases.append({
            "id": f"real-{offset:03d}", "question": question, "answerable": False,
            "expected_citations": [], "audit": {"status": "pending", "auditor": "", "timestamp": ""},
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cases, indent=2, ensure_ascii=False), "utf-8")
    return cases


def validate_provenance(cases: list[dict], chunks_path: Path, require_audited: bool = False) -> list[str]:
    chunks = load_chunks(chunks_path)
    by_citation: dict[str, list] = {}
    for chunk in chunks:
        by_citation.setdefault(chunk.citation, []).append(chunk)
    errors: list[str] = []
    for case in cases:
        if case["answerable"]:
            for citation in case.get("expected_citations", []):
                candidates = by_citation.get(citation, [])
                if not candidates:
                    errors.append(f"{case['id']}: citation not in corpus")
                    continue
                matching = [chunk for chunk in candidates if case.get("evidence_excerpt") in chunk.text]
                if not matching:
                    errors.append(f"{case['id']}: evidence excerpt is not verbatim source text")
                elif not any(case.get("source_sha256") == chunk.source_sha256 for chunk in matching):
                    errors.append(f"{case['id']}: source checksum mismatch")
        if require_audited and case.get("audit", {}).get("status") != "approved":
            errors.append(f"{case['id']}: human audit is not approved")
    return errors


def interactive_audit(eval_path: Path, chunks_path: Path, auditor: str) -> None:
    if not auditor.strip():
        raise ValueError("A non-empty human auditor name is required")
    cases = json.loads(eval_path.read_text("utf-8"))
    provenance_errors = validate_provenance(cases, chunks_path)
    if provenance_errors:
        raise RuntimeError("\n".join(provenance_errors))
    for case in cases:
        if case.get("audit", {}).get("status") == "approved":
            continue
        print(f"\n{case['id']}: {case['question']}")
        print("Expected:", ", ".join(case.get("expected_citations", [])) or "REFUSAL")
        if case.get("evidence_excerpt"):
            print("Evidence:", case["evidence_excerpt"])
        decision = input("Approve label? [y/n/q] ").strip().lower()
        if decision == "q":
            break
        case["audit"] = {
            "status": "approved" if decision == "y" else "rejected",
            "auditor": auditor,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        eval_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create and human-audit provenance-locked 3GPP evaluation labels")
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("chunks", type=Path); create.add_argument("output", type=Path)
    audit = subparsers.add_parser("review")
    audit.add_argument("eval_set", type=Path); audit.add_argument("chunks", type=Path); audit.add_argument("--auditor", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("eval_set", type=Path); validate.add_argument("chunks", type=Path); validate.add_argument("--require-audited", action="store_true")
    args = parser.parse_args()
    if args.command == "create":
        print(f"Created {len(create_candidates(args.chunks, args.output))} pending audit cases")
    elif args.command == "review":
        interactive_audit(args.eval_set, args.chunks, args.auditor)
    else:
        cases = json.loads(args.eval_set.read_text("utf-8"))
        errors = validate_provenance(cases, args.chunks, args.require_audited)
        print("\n".join(errors) if errors else "Evaluation provenance and audit status passed")
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
