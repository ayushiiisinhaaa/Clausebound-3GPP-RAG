import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag3gpp.ingestion import ParsedElement, build_glossary, chunk_elements, validate_document_identity, ingest_folder
from rag3gpp.models import DocumentMetadata


class IngestionTests(unittest.TestCase):
    def setUp(self):
        self.meta = DocumentMetadata("23.501", "System architecture", 18, "18.2.0")

    def test_clause_boundaries_and_parent_links(self):
        elements = [
            ParsedElement("text", "5 Procedures", "Heading1"),
            ParsedElement("text", "Overview text"),
            ParsedElement("text", "5.2 Registration", "Heading2"),
            ParsedElement("text", "The UE initiates registration."),
            ParsedElement("table", "IE | Meaning\nFoo | Bar"),
        ]
        chunks = chunk_elements(elements, self.meta)
        self.assertEqual([c.clause for c in chunks], ["5", "5.2", "5.2"])
        self.assertEqual(chunks[-1].element_type, "table")
        self.assertIsNotNone(chunks[-1].parent_id)
        self.assertEqual(chunks[-1].citation, "[TS 23.501 §5.2, Rel-18]")

    def test_provenance_is_carried_to_every_chunk(self):
        meta = DocumentMetadata("23.501", "Architecture", 18, "18.2.0", archive_url="https://3gpp.example/spec.zip", source_sha256="abc")
        chunks = chunk_elements([ParsedElement("text", "5 Scope", "Heading1"), ParsedElement("text", "Evidence")], meta)
        self.assertEqual(chunks[0].archive_url, meta.archive_url)
        self.assertEqual(chunks[0].source_sha256, "abc")

    def test_front_matter_and_contents_are_not_chunked(self):
        elements = [
            ParsedElement("text", "3GPP TS 23.501 V18.2.0"),
            ParsedElement("text", "4.4.8.4\tArchitecture to support IETF Deterministic Networking\t91"),
            ParsedElement("text", "4 Architecture", "Heading1"),
            ParsedElement("text", "Normative architecture text."),
        ]
        chunks = chunk_elements(elements, self.meta)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].clause, "4")

    def test_standalone_foreword_is_not_misparsed_as_annex_f(self):
        elements = [
            ParsedElement("text", "Foreword", "Heading1"),
            ParsedElement("text", "This specification was produced by 3GPP."),
            ParsedElement("text", "1 Scope", "Heading1"),
            ParsedElement("text", "This clause defines the specification scope."),
        ]
        chunks = chunk_elements(elements, self.meta)
        self.assertEqual([(chunk.clause, chunk.section_title) for chunk in chunks], [("1", "Scope")])

    def test_abbreviation_glossary_and_expansion(self):
        elements = [
            ParsedElement("text", "3 Abbreviations", "Heading1"),
            ParsedElement("text", "AMF  Access and Mobility Management Function"),
            ParsedElement("text", "5 Architecture", "Heading1"),
            ParsedElement("text", "The AMF handles the request."),
        ]
        glossary = build_glossary(elements)
        chunks = chunk_elements(elements, self.meta, glossary)
        self.assertEqual(glossary["AMF"], "Access and Mobility Management Function")
        self.assertEqual(chunks[-1].acronym_expansions["AMF"], glossary["AMF"])

    def test_real_3gpp_heading_without_space_and_tabbed_abbreviation(self):
        elements = [
            ParsedElement("text", "3.2Abbreviations", "Heading2"),
            ParsedElement("text", "AMF\tAccess and Mobility Management Function", "EW"),
            ParsedElement("text", "4.2.5aRadio Capabilities Signalling optimisation", "Heading3"),
            ParsedElement("text", "The AMF is referenced."),
        ]
        glossary = build_glossary(elements)
        chunks = chunk_elements(elements, self.meta, glossary)
        self.assertEqual(glossary["AMF"], "Access and Mobility Management Function")
        self.assertEqual(chunks[-1].clause, "4.2.5a")

    def test_composite_tabbed_abbreviation_does_not_pollute_shorter_key(self):
        elements = [
            ParsedElement("text", "3.2 Abbreviations", "Heading2"),
            ParsedElement("text", "5G VN\t5G Virtual Network", "EW"),
        ]
        glossary = build_glossary(elements)
        self.assertEqual(glossary, {"5G VN": "5G Virtual Network"})
        self.assertNotIn("5G", glossary)

    def test_composite_acronym_suppresses_overlapping_shorter_expansion(self):
        elements = [
            ParsedElement("text", "3.2 Abbreviations", "Heading2"),
            ParsedElement("text", "UL\tUplink", "EW"),
            ParsedElement("text", "UL CL\tUplink Classifier", "EW"),
            ParsedElement("text", "4 Architecture", "Heading1"),
            ParsedElement("text", "Traffic is steered through the UL CL."),
        ]
        glossary = build_glossary(elements)
        chunks = chunk_elements(elements, self.meta, glossary)
        self.assertEqual(chunks[-1].acronym_expansions, {"UL CL": "Uplink Classifier"})

    def test_internal_version_and_publication_are_verified(self):
        meta = DocumentMetadata("23.501", "Architecture", 18, "18.2.0", source_path="spec.docx")
        verified = validate_document_identity([ParsedElement("table", "3GPP TS 23.501 V18.2.0 (2024-03)")], meta)
        self.assertEqual(verified.publication_date, "2024-03")
        with self.assertRaises(ValueError):
            validate_document_identity([ParsedElement("table", "3GPP TS 23.501 V17.2.0 (2023-03)")], meta)

    def test_adjacent_prose_is_bounded_and_definition_rows_stay_separate(self):
        elements = [
            ParsedElement("text", "4 Architecture", "Heading1"),
            ParsedElement("text", "First related paragraph."),
            ParsedElement("text", "Second related paragraph."),
            ParsedElement("text", "5 Definitions", "Heading1"),
            ParsedElement("text", "AMF: Access and Mobility Management Function."),
            ParsedElement("text", "SMF: Session Management Function."),
        ]
        chunks = chunk_elements(elements, self.meta)
        architecture = [chunk for chunk in chunks if chunk.clause == "4"]
        definitions = [chunk for chunk in chunks if chunk.clause == "5"]
        self.assertEqual(len(architecture), 1)
        self.assertEqual(architecture[0].text, "First related paragraph.\nSecond related paragraph.")
        self.assertEqual(len(definitions), 2)

    def test_structured_reference_point_rows_stay_separate(self):
        elements = [
            ParsedElement("text", "4 Reference points", "Heading1"),
            ParsedElement("text", "Y1\tReference point between the UE and access network."),
            ParsedElement("text", "Y2\tReference point between the access network and N3IWF."),
        ]
        chunks = chunk_elements(elements, self.meta)
        self.assertEqual([chunk.text.split("\t", 1)[0] for chunk in chunks], ["Y1", "Y2"])

    def test_multirow_table_is_split_with_header_context(self):
        elements = [
            ParsedElement("text", "4 Reference points", "Heading1"),
            ParsedElement(
                "table",
                "Reference point | Connects\nN1 | UE and AMF\nN2 | RAN and AMF\nN3 | RAN and UPF",
            ),
        ]
        chunks = chunk_elements(elements, self.meta)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(chunk.element_type == "table" for chunk in chunks))
        self.assertTrue(all(chunk.text.startswith("Reference point | Connects\n") for chunk in chunks))
        self.assertEqual([chunk.text.splitlines()[1].split(" | ")[0] for chunk in chunks], ["N1", "N2", "N3"])

    def test_glossary_expansions_are_document_local_and_export_is_consensus_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source"; source.mkdir()
            (source / "23501-aa.docx").touch(); (source / "23501-bb.docx").touch()
            manifest = {
                "23501-aa.docx": {"release": 17, "version": "17.1.0"},
                "23501-bb.docx": {"release": 18, "version": "18.1.0"},
            }
            manifest_path = root / "manifest.json"; manifest_path.write_text(json.dumps(manifest), "utf-8")
            first = [ParsedElement("text", "3 Abbreviations", "Heading1"), ParsedElement("text", "ABC Alpha Base Concept"), ParsedElement("text", "4 Topic", "Heading1"), ParsedElement("text", "ABC is used.")]
            second = [ParsedElement("text", "3 Abbreviations", "Heading1"), ParsedElement("text", "ABC Alternate Base Concept"), ParsedElement("text", "4 Topic", "Heading1"), ParsedElement("text", "ABC is used.")]
            with patch("rag3gpp.ingestion.parse_docx", side_effect=[first, second]), patch("rag3gpp.ingestion.validate_document_identity", side_effect=lambda elements, meta: meta):
                chunks = ingest_folder(source, root / "chunks.jsonl", manifest_path)
            meanings = {chunk.release: chunk.acronym_expansions["ABC"] for chunk in chunks if chunk.clause == "4"}
            self.assertEqual(meanings, {17: "Alpha Base Concept", 18: "Alternate Base Concept"})
            self.assertNotIn("ABC", json.loads((root / "chunks.glossary.json").read_text("utf-8")))

    def test_manifest_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root / "source"; source.mkdir()
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps({"../outside.docx": {"release": 18, "version": "18.1.0"}}), "utf-8")
            with self.assertRaisesRegex(ValueError, "escapes source"):
                ingest_folder(source, root / "chunks.jsonl", manifest_path)


if __name__ == "__main__":
    unittest.main()
