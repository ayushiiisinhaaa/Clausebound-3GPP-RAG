import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from rag3gpp.corpus import acquire_corpus, decode_version, parse_archive_listing, select_latest_by_release


LISTING = """
<a href="23501-f90.zip">23501-f90.zip</a> 2020/03/27
<a href="23501-fd0.zip">23501-fd0.zip</a> 2022/03/23
<a href="23501-g90.zip">23501-g90.zip</a> 2021/06/24
<a href="23501-h10.zip">23501-h10.zip</a> 2021/06/24
<a href="23501-i60.zip">23501-i60.zip</a> 2024/06/26
"""


def docx_zip() -> bytes:
    outer = io.BytesIO()
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as docx:
        docx.writestr("word/document.xml", "<document/>")
    with zipfile.ZipFile(outer, "w") as archive:
        archive.writestr("23501-test.docx", inner.getvalue())
    return outer.getvalue()


class CorpusTests(unittest.TestCase):
    def test_version_decoding_and_latest_selection(self):
        self.assertEqual(decode_version("23501-fd0.zip"), (15, 13, 0))
        versions = parse_archive_listing(LISTING, "23.501", "https://example.test")
        selected = select_latest_by_release(versions, {15, 16, 17, 18})
        self.assertEqual([item.version for item in selected], ["15.13.0", "16.9.0", "17.1.0", "18.6.0"])
        self.assertEqual(selected[0].publication_date, "2022-03-23")

    def test_acquisition_writes_checksums_documents_and_manifest(self):
        def fetch(url: str) -> bytes:
            return LISTING.encode() if url.endswith("/") else docx_zip()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            artifacts = acquire_corpus(["23.501"], {18}, output, fetch=fetch, root="https://example.test")
            self.assertEqual(len(artifacts), 1)
            self.assertEqual(len(artifacts[0].sha256), 64)
            self.assertTrue(Path(artifacts[0].docx_path).is_file())
            self.assertTrue((output / "manifest.json").is_file())

    def test_legacy_doc_archive_fails_with_conversion_guidance(self):
        def fetch(url: str) -> bytes:
            if url.endswith("/"):
                return LISTING.encode()
            outer = io.BytesIO()
            with zipfile.ZipFile(outer, "w") as archive:
                archive.writestr("23501-test.doc", b"legacy")
            return outer.getvalue()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "legacy DOC only"):
                acquire_corpus(["23.501"], {18}, Path(folder), fetch=fetch, root="https://example.test")


if __name__ == "__main__":
    unittest.main()
