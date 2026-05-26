from __future__ import annotations

import argparse
import html
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


@dataclass(frozen=True)
class ImageRecord:
    page_no: int
    occurrence_no: int
    xref: int
    smask: int
    width: int | None
    height: int | None
    bpc: int | None
    colorspace: str
    alt_colorspace: str
    name: str
    filter_name: str
    raw_ext: str
    raw_size: int
    png_path: Path | None
    raw_path: Path | None
    error: str | None


@dataclass(frozen=True)
class PageRecord:
    page_no: int
    image_count: int
    preview_path: Path | None
    images: list[ImageRecord]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run page.get_images(full=True) for each PDF page and build an HTML "
            "report with extracted image previews."
        )
    )
    parser.add_argument("pdf", nargs="?", help="Input PDF path.")
    parser.add_argument(
        "-o",
        "--out",
        default="pdf_image_report",
        help="Output directory. Default: pdf_image_report",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="DPI for rendered page previews in the HTML report. Default: 120",
    )
    parser.add_argument(
        "--no-page-preview",
        action="store_true",
        help="Skip rendering full page preview images.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove the output directory before writing the new report.",
    )
    return parser.parse_args()


def tuple_get(values: tuple[Any, ...], index: int, default: Any = "") -> Any:
    return values[index] if len(values) > index else default


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def prepare_out_dir(out_dir: Path, clean: bool, pdf_path: Path) -> None:
    if clean and out_dir.exists():
        if out_dir.parent == out_dir:
            raise SystemExit(f"Refusing to clean filesystem root: {out_dir}")
        if out_dir == pdf_path.parent:
            raise SystemExit(
                "Refusing to clean the PDF's directory. Choose a dedicated --out directory."
            )
        if pdf_path.is_relative_to(out_dir):
            raise SystemExit(
                "Refusing to clean an output directory that contains the input PDF."
            )
        shutil.rmtree(out_dir)
    (out_dir / "pages").mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)


def render_page_preview(page: fitz.Page, out_dir: Path, page_no: int, dpi: int) -> Path:
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    preview_path = out_dir / "pages" / f"page_{page_no:03}.png"
    pix.save(preview_path)
    return preview_path


def save_normalized_png(
    doc: fitz.Document,
    xref: int,
    smask: int,
    out_dir: Path,
    page_no: int,
    occurrence_no: int,
) -> Path:
    image_path = out_dir / "images" / (
        f"page_{page_no:03}_img_{occurrence_no:03}_xref_{xref}.png"
    )

    pix = fitz.Pixmap(doc, xref)
    if smask > 0:
        mask = fitz.Pixmap(doc, smask)
        pix = fitz.Pixmap(pix, mask)

    # Convert CMYK / other non-browser-friendly color spaces to RGB.
    if pix.colorspace is not None and pix.colorspace.n > 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)

    pix.save(image_path)
    return image_path


def extract_page_images(
    doc: fitz.Document,
    page: fitz.Page,
    out_dir: Path,
    page_no: int,
) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for occurrence_no, image_info in enumerate(page.get_images(full=True), start=1):
        xref = int(tuple_get(image_info, 0, 0))
        smask = int(tuple_get(image_info, 1, 0) or 0)
        width = tuple_get(image_info, 2, None)
        height = tuple_get(image_info, 3, None)
        bpc = tuple_get(image_info, 4, None)
        colorspace = safe_text(tuple_get(image_info, 5, ""))
        alt_colorspace = safe_text(tuple_get(image_info, 6, ""))
        name = safe_text(tuple_get(image_info, 7, ""))
        filter_name = safe_text(tuple_get(image_info, 8, ""))

        png_path: Path | None = None
        raw_path: Path | None = None
        raw_ext = ""
        raw_size = 0
        error: str | None = None

        try:
            extracted = doc.extract_image(xref)
            raw_ext = safe_text(extracted.get("ext", "bin")) or "bin"
            raw_bytes = extracted.get("image", b"")
            raw_path = out_dir / "raw" / (
                f"page_{page_no:03}_img_{occurrence_no:03}_xref_{xref}.{raw_ext}"
            )
            raw_path.write_bytes(raw_bytes)
            raw_size = len(raw_bytes)
        except Exception as exc:  # noqa: BLE001 - report extraction errors in HTML.
            error = f"raw extract failed: {exc}"

        try:
            png_path = save_normalized_png(doc, xref, smask, out_dir, page_no, occurrence_no)
        except Exception as exc:  # noqa: BLE001 - keep processing the rest of the page.
            png_error = f"png export failed: {exc}"
            error = f"{error}; {png_error}" if error else png_error

        records.append(
            ImageRecord(
                page_no=page_no,
                occurrence_no=occurrence_no,
                xref=xref,
                smask=smask,
                width=int(width) if width is not None else None,
                height=int(height) if height is not None else None,
                bpc=int(bpc) if bpc is not None else None,
                colorspace=colorspace,
                alt_colorspace=alt_colorspace,
                name=name,
                filter_name=filter_name,
                raw_ext=raw_ext,
                raw_size=raw_size,
                png_path=png_path,
                raw_path=raw_path,
                error=error,
            )
        )
    return records


def rel_link(base_dir: Path, path: Path | None) -> str:
    if path is None:
        return ""
    return path.relative_to(base_dir).as_posix()


def esc(value: Any) -> str:
    return html.escape(safe_text(value), quote=True)


def image_record_html(out_dir: Path, record: ImageRecord) -> str:
    preview_src = rel_link(out_dir, record.png_path or record.raw_path)
    raw_link = rel_link(out_dir, record.raw_path)
    png_link = rel_link(out_dir, record.png_path)
    dimensions = (
        f"{record.width} x {record.height}"
        if record.width is not None and record.height is not None
        else ""
    )
    error_html = (
        f"<p class=\"error\">{esc(record.error)}</p>"
        if record.error
        else ""
    )

    preview_html = (
        f"<a href=\"{esc(preview_src)}\"><img src=\"{esc(preview_src)}\" "
        f"alt=\"page {record.page_no} image {record.occurrence_no}\"></a>"
        if preview_src
        else "<div class=\"missing\">preview unavailable</div>"
    )

    return f"""
      <article class="image-item">
        <div class="image-preview">{preview_html}</div>
        <table>
          <tbody>
            <tr><th>page image #</th><td>{record.occurrence_no}</td></tr>
            <tr><th>xref</th><td>{record.xref}</td></tr>
            <tr><th>smask</th><td>{record.smask or ""}</td></tr>
            <tr><th>size</th><td>{esc(dimensions)}</td></tr>
            <tr><th>bpc</th><td>{record.bpc if record.bpc is not None else ""}</td></tr>
            <tr><th>colorspace</th><td>{esc(record.colorspace)}</td></tr>
            <tr><th>alt colorspace</th><td>{esc(record.alt_colorspace)}</td></tr>
            <tr><th>name</th><td>{esc(record.name)}</td></tr>
            <tr><th>filter</th><td>{esc(record.filter_name)}</td></tr>
            <tr><th>raw</th><td>{esc(record.raw_ext)} / {record.raw_size:,} bytes</td></tr>
            <tr><th>files</th><td>{file_links(png_link, raw_link)}</td></tr>
          </tbody>
        </table>
        {error_html}
      </article>
    """


def file_links(png_link: str, raw_link: str) -> str:
    links: list[str] = []
    if png_link:
        links.append(f"<a href=\"{esc(png_link)}\">png</a>")
    if raw_link:
        links.append(f"<a href=\"{esc(raw_link)}\">raw</a>")
    return " / ".join(links)


def page_record_html(out_dir: Path, page_record: PageRecord) -> str:
    preview_src = rel_link(out_dir, page_record.preview_path)
    preview_html = (
        f"<a href=\"{esc(preview_src)}\"><img src=\"{esc(preview_src)}\" "
        f"alt=\"page {page_record.page_no} preview\"></a>"
        if preview_src
        else "<div class=\"missing\">page preview disabled</div>"
    )
    if page_record.images:
        images_html = "\n".join(image_record_html(out_dir, image) for image in page_record.images)
    else:
        images_html = "<p class=\"empty\">No images returned by page.get_images(full=True).</p>"

    return f"""
    <section class="page-section" id="page-{page_record.page_no}">
      <header>
        <h2>Page {page_record.page_no}</h2>
        <span>{page_record.image_count} image reference(s)</span>
      </header>
      <div class="page-body">
        <aside class="page-preview">{preview_html}</aside>
        <div class="image-list">{images_html}</div>
      </div>
    </section>
    """


def build_html(
    pdf_path: Path,
    out_dir: Path,
    page_records: list[PageRecord],
) -> str:
    total_pages = len(page_records)
    total_images = sum(page.image_count for page in page_records)
    repeated_xrefs = find_repeated_xrefs(page_records)
    repeated_html = ""
    if repeated_xrefs:
        items = "\n".join(
            f"<li>xref {xref}: {count} occurrence(s)</li>"
            for xref, count in repeated_xrefs.items()
        )
        repeated_html = f"""
        <details>
          <summary>Repeated xrefs</summary>
          <ul>{items}</ul>
        </details>
        """

    pages_html = "\n".join(page_record_html(out_dir, page) for page in page_records)
    return f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PDF image extraction report</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Arial, "Yu Gothic", "Meiryo", sans-serif;
      color: #1f2933;
      background: #f5f7fa;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      line-height: 1.5;
    }}
    a {{ color: #1d4ed8; }}
    h1, h2, p {{ margin: 0; }}
    .top {{
      max-width: 1180px;
      margin: 0 auto 24px;
    }}
    .top h1 {{
      font-size: 28px;
      line-height: 1.2;
      margin-bottom: 10px;
    }}
    .summary {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin: 16px 0;
    }}
    .summary div {{
      border: 1px solid #d5dce6;
      border-radius: 6px;
      background: #ffffff;
      padding: 10px 12px;
      min-width: 150px;
    }}
    .summary strong {{
      display: block;
      font-size: 20px;
    }}
    details {{
      background: #ffffff;
      border: 1px solid #d5dce6;
      border-radius: 6px;
      padding: 10px 12px;
      margin-top: 12px;
    }}
    details ul {{
      margin: 8px 0 0;
      padding-left: 20px;
    }}
    .page-section {{
      max-width: 1180px;
      margin: 0 auto 18px;
      background: #ffffff;
      border: 1px solid #d5dce6;
      border-radius: 8px;
      overflow: hidden;
    }}
    .page-section > header {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 16px;
      border-bottom: 1px solid #d5dce6;
      background: #eef3f8;
    }}
    .page-section h2 {{
      font-size: 20px;
    }}
    .page-body {{
      display: grid;
      grid-template-columns: minmax(180px, 280px) 1fr;
      gap: 16px;
      padding: 16px;
    }}
    .page-preview img {{
      width: 100%;
      height: auto;
      border: 1px solid #c9d2de;
      background: #ffffff;
    }}
    .image-list {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      align-content: start;
    }}
    .image-item {{
      border: 1px solid #d5dce6;
      border-radius: 6px;
      overflow: hidden;
      background: #fbfcfe;
    }}
    .image-preview {{
      display: grid;
      place-items: center;
      min-height: 150px;
      padding: 10px;
      background:
        linear-gradient(45deg, #e9eef5 25%, transparent 25%),
        linear-gradient(-45deg, #e9eef5 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #e9eef5 75%),
        linear-gradient(-45deg, transparent 75%, #e9eef5 75%);
      background-size: 18px 18px;
      background-position: 0 0, 0 9px, 9px -9px, -9px 0;
    }}
    .image-preview img {{
      max-width: 100%;
      max-height: 260px;
      object-fit: contain;
      background: #ffffff;
      border: 1px solid #c9d2de;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      table-layout: fixed;
    }}
    th, td {{
      padding: 6px 8px;
      border-top: 1px solid #dce3ec;
      vertical-align: top;
      overflow-wrap: anywhere;
    }}
    th {{
      width: 112px;
      text-align: left;
      color: #4b5563;
      background: #f2f5f9;
      font-weight: 600;
    }}
    .empty, .missing, .error {{
      padding: 12px;
      color: #566573;
    }}
    .error {{
      color: #b42318;
      border-top: 1px solid #f0c3bf;
      background: #fff4f2;
    }}
    code {{
      background: #e9eef5;
      padding: 2px 5px;
      border-radius: 4px;
    }}
    @media (max-width: 760px) {{
      body {{ padding: 12px; }}
      .page-body {{ grid-template-columns: 1fr; }}
      .page-section > header {{ align-items: flex-start; flex-direction: column; }}
    }}
  </style>
</head>
<body>
  <main>
    <section class="top">
      <h1>PDF image extraction report</h1>
      <p>Source: <code>{esc(pdf_path)}</code></p>
      <p>Method: <code>page.get_images(full=True)</code> + <code>doc.extract_image(xref)</code></p>
      <div class="summary">
        <div><strong>{total_pages}</strong> pages</div>
        <div><strong>{total_images}</strong> image references</div>
      </div>
      {repeated_html}
    </section>
    {pages_html}
  </main>
</body>
</html>
"""


def find_repeated_xrefs(page_records: list[PageRecord]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for page in page_records:
        for image in page.images:
            counts[image.xref] = counts.get(image.xref, 0) + 1
    return {xref: count for xref, count in sorted(counts.items()) if count > 1}


def build_report(pdf_path: Path, out_dir: Path, dpi: int, render_pages: bool) -> Path:
    page_records: list[PageRecord] = []
    with fitz.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            preview_path = (
                render_page_preview(page, out_dir, page_index, dpi)
                if render_pages
                else None
            )
            images = extract_page_images(doc, page, out_dir, page_index)
            page_records.append(
                PageRecord(
                    page_no=page_index,
                    image_count=len(images),
                    preview_path=preview_path,
                    images=images,
                )
            )

    html_text = build_html(pdf_path, out_dir, page_records)
    html_path = out_dir / "index.html"
    html_path.write_text(html_text, encoding="utf-8")
    return html_path


def main() -> int:
    args = parse_args()
    if not args.pdf:
        raise SystemExit("PDF path is required. Example: python extract_pdf_images_report.py sample.pdf")

    pdf_path = Path(args.pdf).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise SystemExit(f"Input is not a PDF file: {pdf_path}")
    if args.dpi <= 0:
        raise SystemExit("--dpi must be greater than 0")

    prepare_out_dir(out_dir, clean=args.clean, pdf_path=pdf_path)
    html_path = build_report(
        pdf_path=pdf_path,
        out_dir=out_dir,
        dpi=args.dpi,
        render_pages=not args.no_page_preview,
    )
    print(f"HTML report: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
