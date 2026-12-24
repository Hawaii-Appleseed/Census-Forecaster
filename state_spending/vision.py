"""Read the budget books' program pages with the Mac's own text recognition.

The books before December 2020 are scans whose text layer misreads digits, so every operating and capital page of every book
is read a second time here. ``books.py`` compares the two readings. Runs only on a Mac:

    uv run --no-project --with pymupdf --with pyobjc-framework-Vision python state_spending/vision.py BOOKS OUT [YEAR ...]

BOOKS holds ``<year>/<volume>.pdf``. OUT gets ``<year>/<volume>.json``: page number -> [[x0, y0, x1, y1, text, confidence], ...],
positions as shares of the page, from the top left.
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DPI = 250
WANTED = re.compile(r"MEANSOFFIN|TOTALPROGRAMCOST|TOTALOPERATINGCOST|TOTALOPERATINC|P61A|OPERATINGANDCAPITAL|OPERATINGCOST")


def wanted(page) -> bool:
    """An operating and capital page by its text layer, or a page with too little text to tell."""
    letters = re.sub(r"[^A-Z0-9]", "", page.get_text().upper())
    return len(letters) < 60 or bool(WANTED.search(letters))


def read_page(page) -> list[list]:
    import Vision
    from Foundation import NSData
    from pymupdf import csGRAY

    png = page.get_pixmap(dpi=DPI, colorspace=csGRAY).tobytes("png")
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(0)                                    # accurate
    request.setUsesLanguageCorrection_(False)                          # it "corrects" digits
    image = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(png, len(png)), None)
    done, error = image.performRequests_error_([request], None)
    if not done:
        raise RuntimeError(f"text recognition failed: {error}")
    out = []
    for seen in request.results():
        box, best = seen.boundingBox(), seen.topCandidates_(1)[0]
        x, y, w, h = box.origin.x, box.origin.y, box.size.width, box.size.height
        out.append([round(x, 4), round(1 - y - h, 4), round(x + w, 4), round(1 - y, 4), str(best.string()), round(best.confidence(), 2)])
    return sorted(out, key=lambda b: (b[1], b[0]))


def read_volume(job: tuple[str, str]) -> str:
    import pymupdf

    pdf, out = Path(job[0]), Path(job[1])
    if out.exists():
        return f"{out.parent.name}/{out.stem} kept"
    with pymupdf.open(pdf) as doc:
        pages = {n: read_page(page) for n, page in enumerate(doc, 1) if wanted(page)}
        total = len(doc)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pages), encoding="utf-8")
    return f"{out.parent.name}/{out.stem} read {len(pages)} of {total} pages"


def main(argv: list[str]) -> int:
    books, out, years = Path(argv[0]), Path(argv[1]), argv[2:]
    jobs = [(str(pdf), str(out / pdf.parent.name / f"{pdf.stem}.json")) for pdf in sorted(books.glob("20??/*.pdf"))
            if (not years or pdf.parent.name in years) and int(pdf.stem[:2]) >= 8]
    jobs.sort(key=lambda j: -Path(j[0]).stat().st_size)
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(read_volume, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
