"""Maps a PDF page number to the printed book pages on it.

Some books are printed two pages to a sheet: one PDF page holds two book pages
side by side. For those, the citation should name the book's printed page
numbers, while the PDF link still opens the PDF page.

For a two-page spread book (pages_per_sheet=2):
- PDF page 1 is the cover, with no printed number.
- PDF page 2 holds printed page 1 on its right side.
- Every later PDF page p holds printed pages 2p-4 (left) and 2p-3 (right).
"""

from __future__ import annotations


def printed_pages(pdf_page: int, pages_per_sheet: int = 1) -> list[int] | None:
    """Return the printed page numbers on this PDF page, or None if it has none."""
    if pages_per_sheet == 1:
        return [pdf_page]
    if pdf_page == 1:
        return None
    if pdf_page == 2:
        return [1]
    return [2 * pdf_page - 4, 2 * pdf_page - 3]
