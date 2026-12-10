
import unittest
from uuid import uuid4, UUID

from app.models.page import Page


class TestPage(unittest.TestCase):

    def setUp(self):
        self.document_id = uuid4()

        self.page = Page(
            document_id=self.document_id,
            page_number=1,
            text="Introduction to Transformer Architecture",
        )

    def test_page_creation(self):
        self.assertEqual(self.page.document_id, self.document_id)
        self.assertEqual(self.page.page_number, 1)
        self.assertEqual(
            self.page.text,
            "Introduction to Transformer Architecture"
        )

    def test_page_id_is_uuid(self):
        self.assertIsInstance(self.page.page_id, UUID)

    def test_each_page_has_unique_id(self):
        another_page = Page(
            document_id=self.document_id,
            page_number=2,
            text="Attention Mechanism",
        )

        self.assertNotEqual(
            self.page.page_id,
            another_page.page_id
        )

    def test_default_metadata_is_empty(self):
        self.assertEqual(self.page.metadata, {})

    def test_metadata_is_not_shared_between_pages(self):
        another_page = Page(
            document_id=self.document_id,
            page_number=2,
            text="Attention Mechanism",
        )

        self.page.metadata["has_images"] = True

        self.assertNotIn("has_images", another_page.metadata)

    def test_custom_metadata(self):
        metadata = {
            "page_width": 595.0,
            "page_height": 842.0,
            "has_images": True,
        }

        page = Page(
            document_id=self.document_id,
            page_number=3,
            text="Multi-Head Attention",
            metadata=metadata,
        )

        self.assertEqual(page.metadata["page_width"], 595.0)
        self.assertTrue(page.metadata["has_images"])

    def test_empty_page_text_is_allowed(self):
        page = Page(
            document_id=self.document_id,
            page_number=4,
            text="",
        )

        self.assertEqual(page.text, "")

    def test_invalid_page_number_is_rejected(self):
        with self.assertRaises(ValueError):
            Page(
                document_id=self.document_id,
                page_number=0,
                text="Invalid page",
            )

    def test_invalid_document_id_is_rejected(self):
        with self.assertRaises(ValueError):
            Page(
                document_id="not-a-uuid",
                page_number=1,
                text="Invalid document reference",
            )

    def test_invalid_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            Page(
                document_id=self.document_id,
                page_number=1,
                text="Some content",
                metadata=[],
            )


if __name__ == "__main__":
    unittest.main()
