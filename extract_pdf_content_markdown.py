from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import fitz  # PyMuPDF


BBox = list[float]


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block_no: int
    line_no: int
    word_no: int

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass(frozen=True)
class TextRow:
    index: int
    words: list[Word]

    @property
    def x0(self) -> float:
        return min(word.x0 for word in self.words)

    @property
    def y0(self) -> float:
        return min(word.y0 for word in self.words)

    @property
    def x1(self) -> float:
        return max(word.x1 for word in self.words)

    @property
    def y1(self) -> float:
        return max(word.y1 for word in self.words)

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def bbox(self) -> BBox:
        return round_bbox([self.x0, self.y0, self.x1, self.y1])

    @property
    def text(self) -> str:
        return join_words(self.words)


@dataclass(frozen=True)
class RowSegment:
    row_index: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def bbox(self) -> BBox:
        return round_bbox([self.x0, self.y0, self.x1, self.y1])


@dataclass(frozen=True)
class TableCandidate:
    page_no: int
    table_no: int
    row_indices: list[int]
    bbox: BBox
    cells: list[list[str]]
    method: str = "text_alignment"
    x_lines: list[float] = field(default_factory=list)
    y_lines: list[float] = field(default_factory=list)
    merged_cells: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ImageRecord:
    page_no: int
    image_no: int
    xref: int
    smask: int
    width: int | None
    height: int | None
    bpc: int | None
    colorspace: str
    alt_colorspace: str
    name: str
    filter_name: str
    referencer: int | None
    raw_ext: str
    raw_size: int
    png_path: Path | None
    raw_path: Path | None
    rects: list[BBox]
    error: str | None


@dataclass(frozen=True)
class PageExtraction:
    page_no: int
    width: float
    height: float
    preview_path: Path | None
    rows: list[TextRow]
    tables: list[TableCandidate]
    images: list[ImageRecord]
    drawings: list[Any]
    fonts: list[Any]
    links: list[Any]
    annotations: list[dict[str, Any]]
    markdown: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract embedded PDF images and convert text-layer content into a "
            "Markdown-like file. Tables are reconstructed experimentally from "
            "drawing grid lines and word coordinates."
        )
    )
    parser.add_argument("pdf", nargs="?", help="Input PDF path.")
    parser.add_argument(
        "-o",
        "--out",
        default="pdf_content_markdown",
        help="Output directory. Default: pdf_content_markdown",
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
        "--min-table-cols",
        type=int,
        default=2,
        help="Minimum number of aligned columns required for a table. Default: 2",
    )
    parser.add_argument(
        "--min-table-rows",
        type=int,
        default=2,
        help="Minimum number of consecutive rows required for a table. Default: 2",
    )
    parser.add_argument(
        "--cell-gap",
        type=float,
        default=None,
        help=(
            "Horizontal gap, in PDF points, used to split a text row into cell "
            "segments. Default: derived from word height."
        ),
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


def round_bbox(values: list[float] | tuple[float, float, float, float]) -> BBox:
    return [round(float(value), 2) for value in values]


def rect_area(bbox: BBox | tuple[float, float, float, float]) -> float:
    left, top, right, bottom = (float(value) for value in bbox)
    return max(right - left, 0.0) * max(bottom - top, 0.0)


def rect_overlap_area(
    left_bbox: BBox | tuple[float, float, float, float],
    right_bbox: BBox | tuple[float, float, float, float],
) -> float:
    left_a, top_a, right_a, bottom_a = (float(value) for value in left_bbox)
    left_b, top_b, right_b, bottom_b = (float(value) for value in right_bbox)
    width = min(right_a, right_b) - max(left_a, left_b)
    height = min(bottom_a, bottom_b) - max(top_a, top_b)
    return max(width, 0.0) * max(height, 0.0)


def rect_overlap_ratio(
    left_bbox: BBox | tuple[float, float, float, float],
    right_bbox: BBox | tuple[float, float, float, float],
) -> float:
    overlap = rect_overlap_area(left_bbox, right_bbox)
    denominator = max(min(rect_area(left_bbox), rect_area(right_bbox)), 1.0)
    return overlap / denominator


def clamp_bbox(
    bbox: tuple[float, float, float, float],
    page_width: float,
    page_height: float,
    margin: float = 0.0,
) -> BBox:
    left, top, right, bottom = bbox
    return round_bbox(
        [
            max(0.0, left - margin),
            max(0.0, top - margin),
            min(page_width, right + margin),
            min(page_height, bottom + margin),
        ]
    )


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
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    preview_path = out_dir / "pages" / f"page_{page_no:03}.png"
    pix.save(preview_path)
    return preview_path


def save_normalized_png(
    doc: fitz.Document,
    xref: int,
    smask: int,
    out_dir: Path,
    page_no: int,
    image_no: int,
) -> Path:
    image_path = out_dir / "images" / f"page_{page_no:03}_img_{image_no:03}_xref_{xref}.png"
    pix = fitz.Pixmap(doc, xref)
    if smask > 0:
        mask = fitz.Pixmap(doc, smask)
        pix = fitz.Pixmap(pix, mask)
    if pix.colorspace is not None and pix.colorspace.n > 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    pix.save(image_path)
    return image_path


def extract_images(
    doc: fitz.Document,
    page: fitz.Page,
    out_dir: Path,
    page_no: int,
) -> list[ImageRecord]:
    images: list[ImageRecord] = []
    for image_no, image_info in enumerate(page.get_images(full=True), start=1):
        xref = int(tuple_get(image_info, 0, 0))
        smask = int(tuple_get(image_info, 1, 0) or 0)
        width = tuple_get(image_info, 2, None)
        height = tuple_get(image_info, 3, None)
        bpc = tuple_get(image_info, 4, None)
        colorspace = safe_text(tuple_get(image_info, 5, ""))
        alt_colorspace = safe_text(tuple_get(image_info, 6, ""))
        name = safe_text(tuple_get(image_info, 7, ""))
        filter_name = safe_text(tuple_get(image_info, 8, ""))
        referencer_raw = tuple_get(image_info, 9, None)
        referencer = int(referencer_raw) if referencer_raw not in (None, "") else None

        png_path: Path | None = None
        raw_path: Path | None = None
        raw_ext = ""
        raw_size = 0
        error: str | None = None

        try:
            extracted = doc.extract_image(xref)
            raw_ext = safe_text(extracted.get("ext", "bin")) or "bin"
            raw_bytes = extracted.get("image", b"")
            raw_path = out_dir / "raw" / f"page_{page_no:03}_img_{image_no:03}_xref_{xref}.{raw_ext}"
            raw_path.write_bytes(raw_bytes)
            raw_size = len(raw_bytes)
        except Exception as exc:  # noqa: BLE001 - keep processing and report in output.
            error = f"raw extract failed: {exc}"

        try:
            png_path = save_normalized_png(doc, xref, smask, out_dir, page_no, image_no)
        except Exception as exc:  # noqa: BLE001 - keep processing and report in output.
            png_error = f"png export failed: {exc}"
            error = f"{error}; {png_error}" if error else png_error

        try:
            rects = [round_bbox(rect) for rect in page.get_image_rects(xref)]
        except Exception as exc:  # noqa: BLE001 - placement data can fail for unusual PDFs.
            rects = []
            rect_error = f"image rect lookup failed: {exc}"
            error = f"{error}; {rect_error}" if error else rect_error

        images.append(
            ImageRecord(
                page_no=page_no,
                image_no=image_no,
                xref=xref,
                smask=smask,
                width=int(width) if width is not None else None,
                height=int(height) if height is not None else None,
                bpc=int(bpc) if bpc is not None else None,
                colorspace=colorspace,
                alt_colorspace=alt_colorspace,
                name=name,
                filter_name=filter_name,
                referencer=referencer,
                raw_ext=raw_ext,
                raw_size=raw_size,
                png_path=png_path,
                raw_path=raw_path,
                rects=rects,
                error=error,
            )
        )
    return images


def extract_words(page: fitz.Page) -> list[Word]:
    words: list[Word] = []
    for raw_word in page.get_text("words", sort=True):
        x0, y0, x1, y1, text, block_no, line_no, word_no = raw_word[:8]
        words.append(
            Word(
                x0=float(x0),
                y0=float(y0),
                x1=float(x1),
                y1=float(y1),
                text=safe_text(text),
                block_no=int(block_no),
                line_no=int(line_no),
                word_no=int(word_no),
            )
        )
    return words


def group_words_into_rows(words: list[Word]) -> list[TextRow]:
    if not words:
        return []
    heights = [word.height for word in words if word.height > 0]
    row_tol = max(2.5, median(heights) * 0.6) if heights else 3.0
    sorted_words = sorted(words, key=lambda word: (word.center_y, word.x0))

    grouped: list[list[Word]] = []
    current: list[Word] = []
    current_center = 0.0
    for word in sorted_words:
        if not current:
            current = [word]
            current_center = word.center_y
            continue
        if abs(word.center_y - current_center) <= row_tol:
            current.append(word)
            current_center = sum(item.center_y for item in current) / len(current)
        else:
            grouped.append(sorted(current, key=lambda item: item.x0))
            current = [word]
            current_center = word.center_y
    if current:
        grouped.append(sorted(current, key=lambda item: item.x0))

    return [TextRow(index=index, words=row_words) for index, row_words in enumerate(grouped)]


def join_words(words: list[Word]) -> str:
    if not words:
        return ""
    sorted_words = sorted(words, key=lambda word: word.x0)
    text = " ".join(word.text for word in sorted_words if word.text)
    return re.sub(r"\s+", " ", text).strip()


def join_cell_words(words: list[Word]) -> str:
    if not words:
        return ""
    lines = group_words_into_rows(words)
    cleaned_lines = [
        re.sub(r"\s+", " ", line.text).strip()
        for line in lines
        if cell_has_text(line.text)
    ]
    return "\n".join(cleaned_lines)


def cell_has_text(value: str) -> bool:
    return bool(re.sub(r"\s+", "", value or ""))


def merge_cell_text(values: list[str]) -> str:
    lines: list[str] = []
    for value in values:
        for line in str(value).splitlines() or [str(value)]:
            text = re.sub(r"\s+", " ", line).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def point_xy(value: Any) -> tuple[float, float]:
    if hasattr(value, "x") and hasattr(value, "y"):
        return float(value.x), float(value.y)
    return float(value[0]), float(value[1])


def rect_xyxy(value: Any) -> tuple[float, float, float, float]:
    if hasattr(value, "x0") and hasattr(value, "y0"):
        return float(value.x0), float(value.y0), float(value.x1), float(value.y1)
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def add_horizontal_line(
    horizontal: list[dict[str, float]],
    x1: float,
    x2: float,
    y: float,
    source: str,
) -> None:
    left = min(x1, x2)
    right = max(x1, x2)
    if right - left < 6.0:
        return
    horizontal.append({"x1": left, "x2": right, "y": y, "source": source})


def add_vertical_line(
    vertical: list[dict[str, float]],
    x: float,
    y1: float,
    y2: float,
    source: str,
) -> None:
    top = min(y1, y2)
    bottom = max(y1, y2)
    if bottom - top < 6.0:
        return
    vertical.append({"x": x, "y1": top, "y2": bottom, "source": source})


def extract_grid_lines_from_drawings(
    drawings: list[Any],
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    horizontal: list[dict[str, float]] = []
    vertical: list[dict[str, float]] = []
    axis_tol = 1.5

    for drawing in drawings:
        for item in drawing.get("items", []):
            if not item:
                continue
            kind = item[0]
            try:
                if kind == "l" and len(item) >= 3:
                    x1, y1 = point_xy(item[1])
                    x2, y2 = point_xy(item[2])
                    if abs(y1 - y2) <= axis_tol:
                        add_horizontal_line(horizontal, x1, x2, (y1 + y2) / 2.0, "line")
                    elif abs(x1 - x2) <= axis_tol:
                        add_vertical_line(vertical, (x1 + x2) / 2.0, y1, y2, "line")
                elif kind == "re" and len(item) >= 2:
                    left, top, right, bottom = rect_xyxy(item[1])
                    width = max(right - left, 0.0)
                    height = max(bottom - top, 0.0)
                    if width >= 6.0 and height >= 6.0:
                        add_horizontal_line(horizontal, left, right, top, "rect_edge")
                        add_horizontal_line(horizontal, left, right, bottom, "rect_edge")
                        add_vertical_line(vertical, left, top, bottom, "rect_edge")
                        add_vertical_line(vertical, right, top, bottom, "rect_edge")
            except Exception:
                continue

    return horizontal, vertical


def cluster_positions(values: list[float], tolerance: float = 3.0) -> list[float]:
    clusters: list[list[float]] = []
    for value in sorted(float(item) for item in values):
        if not clusters or abs(value - (sum(clusters[-1]) / len(clusters[-1]))) > tolerance:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    return [sum(cluster) / len(cluster) for cluster in clusters]


def intervals_overlap(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
    tolerance: float = 0.0,
) -> bool:
    low_a, high_a = min(start_a, end_a), max(start_a, end_a)
    low_b, high_b = min(start_b, end_b), max(start_b, end_b)
    return min(high_a, high_b) + tolerance >= max(low_a, low_b)


def merged_interval_coverage(
    intervals: list[tuple[float, float]],
    tolerance: float = 3.0,
) -> float:
    if not intervals:
        return 0.0
    normalized = sorted((min(start, end), max(start, end)) for start, end in intervals)
    merged: list[list[float]] = []
    for start, end in normalized:
        if not merged or start > merged[-1][1] + tolerance:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def line_segment_coverage_at_position(
    lines: list[dict[str, float]],
    position_key: str,
    target_position: float,
    interval_start_key: str,
    interval_end_key: str,
    target_start: float,
    target_end: float,
    position_tolerance: float = 3.0,
    interval_tolerance: float = 3.0,
) -> float:
    target_low = min(target_start, target_end)
    target_high = max(target_start, target_end)
    intervals: list[tuple[float, float]] = []
    for line in lines:
        if abs(float(line[position_key]) - target_position) > position_tolerance:
            continue
        line_low = min(float(line[interval_start_key]), float(line[interval_end_key]))
        line_high = max(float(line[interval_start_key]), float(line[interval_end_key]))
        overlap_start = max(target_low, line_low)
        overlap_end = min(target_high, line_high)
        if overlap_end > overlap_start:
            intervals.append((overlap_start, overlap_end))
    return merged_interval_coverage(intervals, tolerance=interval_tolerance)


def vertical_boundary_present_for_row(
    vertical: list[dict[str, float]],
    x: float,
    top: float,
    bottom: float,
) -> bool:
    height = max(abs(bottom - top), 1.0)
    coverage = line_segment_coverage_at_position(
        vertical,
        "x",
        x,
        "y1",
        "y2",
        top,
        bottom,
    )
    return coverage / height >= 0.55


def horizontal_boundary_present_for_column(
    horizontal: list[dict[str, float]],
    y: float,
    left: float,
    right: float,
) -> bool:
    width = max(abs(right - left), 1.0)
    coverage = line_segment_coverage_at_position(
        horizontal,
        "y",
        y,
        "x1",
        "x2",
        left,
        right,
    )
    return coverage / width >= 0.55


def drawing_lines_intersect(
    horizontal: dict[str, float],
    vertical: dict[str, float],
    tolerance: float = 3.0,
) -> bool:
    x = float(vertical["x"])
    y = float(horizontal["y"])
    return (
        float(horizontal["x1"]) - tolerance <= x <= float(horizontal["x2"]) + tolerance
        and float(vertical["y1"]) - tolerance <= y <= float(vertical["y2"]) + tolerance
    )


def detect_grid_regions(
    horizontal: list[dict[str, float]],
    vertical: list[dict[str, float]],
    page_width: float,
    page_height: float,
    min_cols: int,
    min_rows: int,
) -> list[dict[str, Any]]:
    horizontal_candidates = [
        line
        for line in horizontal
        if float(line["x2"]) - float(line["x1"]) >= max(18.0, page_width * 0.025)
    ]
    vertical_candidates = [
        line
        for line in vertical
        if float(line["y2"]) - float(line["y1"]) >= max(10.0, page_height * 0.012)
    ]
    if len(horizontal_candidates) < min_rows + 1 or len(vertical_candidates) < min_cols + 1:
        return []

    graph: dict[tuple[str, int], set[tuple[str, int]]] = {}
    for h_index, h_line in enumerate(horizontal_candidates):
        h_node = ("h", h_index)
        for v_index, v_line in enumerate(vertical_candidates):
            if not drawing_lines_intersect(h_line, v_line):
                continue
            v_node = ("v", v_index)
            graph.setdefault(h_node, set()).add(v_node)
            graph.setdefault(v_node, set()).add(h_node)

    regions: list[dict[str, Any]] = []
    visited: set[tuple[str, int]] = set()
    for start_node in list(graph):
        if start_node in visited:
            continue
        stack = [start_node]
        component: set[tuple[str, int]] = set()
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.add(node)
            stack.extend(graph.get(node, set()) - visited)

        h_lines = [horizontal_candidates[index] for kind, index in component if kind == "h"]
        v_lines = [vertical_candidates[index] for kind, index in component if kind == "v"]
        x_lines = cluster_positions([float(line["x"]) for line in v_lines], tolerance=3.0)
        y_lines = cluster_positions([float(line["y"]) for line in h_lines], tolerance=3.0)
        if len(x_lines) < min_cols + 1 or len(y_lines) < min_rows + 1:
            continue
        left, right = min(x_lines), max(x_lines)
        top, bottom = min(y_lines), max(y_lines)
        width = right - left
        height = bottom - top
        if width < max(32.0, page_width * 0.04) or height < max(16.0, page_height * 0.015):
            continue
        regions.append(
            {
                "method": "drawing_grid",
                "bbox": clamp_bbox((left, top, right, bottom), page_width, page_height, margin=3.0),
                "x_lines": [round(value, 2) for value in x_lines],
                "y_lines": [round(value, 2) for value in y_lines],
            }
        )

    accepted: list[dict[str, Any]] = []
    for region in sorted(regions, key=lambda item: -rect_area(item["bbox"])):
        if any(rect_overlap_ratio(region["bbox"], existing["bbox"]) >= 0.80 for existing in accepted):
            continue
        accepted.append(region)
    accepted.sort(key=lambda item: (float(item["bbox"][1]), float(item["bbox"][0])))
    return accepted


def horizontal_merge_groups_for_grid(
    x_lines: list[float],
    y_lines: list[float],
    vertical: list[dict[str, float]],
) -> list[list[tuple[int, int]]]:
    columns = max(len(x_lines) - 1, 0)
    rows = max(len(y_lines) - 1, 0)
    all_groups: list[list[tuple[int, int]]] = []
    for row_index in range(rows):
        top = y_lines[row_index]
        bottom = y_lines[row_index + 1]
        row_groups: list[tuple[int, int]] = []
        start_col = 0
        for boundary_index in range(1, columns):
            if vertical_boundary_present_for_row(vertical, x_lines[boundary_index], top, bottom):
                row_groups.append((start_col, boundary_index))
                start_col = boundary_index
        row_groups.append((start_col, columns))
        all_groups.append(row_groups)
    return all_groups


def vertical_merge_groups_for_grid(
    x_lines: list[float],
    y_lines: list[float],
    horizontal: list[dict[str, float]],
) -> list[list[tuple[int, int]]]:
    columns = max(len(x_lines) - 1, 0)
    rows = max(len(y_lines) - 1, 0)
    all_groups: list[list[tuple[int, int]]] = []
    for col_index in range(columns):
        left = x_lines[col_index]
        right = x_lines[col_index + 1]
        col_groups: list[tuple[int, int]] = []
        start_row = 0
        for boundary_index in range(1, rows):
            if horizontal_boundary_present_for_column(horizontal, y_lines[boundary_index], left, right):
                col_groups.append((start_row, boundary_index))
                start_row = boundary_index
        col_groups.append((start_row, rows))
        all_groups.append(col_groups)
    return all_groups


def normalize_horizontal_merges(
    matrix: list[list[str]],
    merge_groups: list[list[tuple[int, int]]],
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    normalized = [list(row) for row in matrix]
    merged_cells: list[dict[str, Any]] = []
    for row_index, row_groups in enumerate(merge_groups):
        if row_index >= len(normalized):
            continue
        for start_col, end_col in row_groups:
            if end_col - start_col <= 1:
                continue
            values = [normalized[row_index][col] for col in range(start_col, end_col)]
            nonempty = [value for value in values if cell_has_text(value)]
            value = merge_cell_text(nonempty)
            normalized[row_index][start_col] = value
            for col_index in range(start_col + 1, end_col):
                normalized[row_index][col_index] = ""
            if value:
                merged_cells.append(
                    {
                        "row": row_index + 1,
                        "col": start_col + 1,
                        "rowspan": 1,
                        "colspan": end_col - start_col,
                        "text": value,
                    }
                )
    return normalized, merged_cells


def normalize_vertical_merges(
    matrix: list[list[str]],
    merge_groups: list[list[tuple[int, int]]],
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    normalized = [list(row) for row in matrix]
    merged_cells: list[dict[str, Any]] = []
    for col_index, col_groups in enumerate(merge_groups):
        for start_row, end_row in col_groups:
            if end_row - start_row <= 1:
                continue
            values = [
                normalized[row_index][col_index]
                for row_index in range(start_row, min(end_row, len(normalized)))
                if col_index < len(normalized[row_index])
                and cell_has_text(normalized[row_index][col_index])
            ]
            if not values:
                continue
            value = merge_cell_text(values)
            normalized[start_row][col_index] = value
            for row_index in range(start_row + 1, min(end_row, len(normalized))):
                if col_index < len(normalized[row_index]):
                    normalized[row_index][col_index] = ""
            merged_cells.append(
                {
                    "row": start_row + 1,
                    "col": col_index + 1,
                    "rowspan": end_row - start_row,
                    "colspan": 1,
                    "text": value,
                }
            )
    return normalized, merged_cells


def interval_index(boundaries: list[float], value: float, tolerance: float = 2.0) -> int | None:
    for index in range(max(len(boundaries) - 1, 0)):
        if boundaries[index] - tolerance <= value <= boundaries[index + 1] + tolerance:
            return index
    return None


def trim_matrix_edges(
    matrix: list[list[str]],
    x_lines: list[float],
    y_lines: list[float],
) -> tuple[list[list[str]], list[float], list[float]] | None:
    row_indices = [index for index, row in enumerate(matrix) if any(cell_has_text(cell) for cell in row)]
    if not row_indices:
        return None
    first_row = min(row_indices)
    last_row = max(row_indices)
    column_count = len(matrix[0]) if matrix else 0
    col_indices = [
        index
        for index in range(column_count)
        if any(cell_has_text(matrix[row_index][index]) for row_index in range(first_row, last_row + 1))
    ]
    if not col_indices:
        return None
    first_col = min(col_indices)
    last_col = max(col_indices)
    trimmed = [
        row[first_col : last_col + 1]
        for row in matrix[first_row : last_row + 1]
    ]
    return (
        trimmed,
        x_lines[first_col : last_col + 2],
        y_lines[first_row : last_row + 2],
    )


def build_grid_table_candidate(
    page_no: int,
    table_no: int,
    rows: list[TextRow],
    horizontal: list[dict[str, float]],
    vertical: list[dict[str, float]],
    region: dict[str, Any],
    min_cols: int,
    min_rows: int,
) -> TableCandidate | None:
    left, top, right, bottom = (float(value) for value in region["bbox"])
    region_x_lines = [float(value) for value in region.get("x_lines", [])]
    region_y_lines = [float(value) for value in region.get("y_lines", [])]
    x_lines = cluster_positions(
        [
            *region_x_lines,
            *[
                float(line["x"])
                for line in vertical
                if left - 5.0 <= float(line["x"]) <= right + 5.0
                and intervals_overlap(float(line["y1"]), float(line["y2"]), top, bottom, 3.0)
            ],
        ],
        tolerance=3.0,
    )
    y_lines = cluster_positions(
        [
            *region_y_lines,
            *[
                float(line["y"])
                for line in horizontal
                if top - 5.0 <= float(line["y"]) <= bottom + 5.0
                and intervals_overlap(float(line["x1"]), float(line["x2"]), left, right, 3.0)
            ],
        ],
        tolerance=3.0,
    )
    x_lines = [value for value in sorted(x_lines) if left - 5.0 <= value <= right + 5.0]
    y_lines = [value for value in sorted(y_lines) if top - 5.0 <= value <= bottom + 5.0]
    if len(x_lines) < min_cols + 1 or len(y_lines) < min_rows + 1:
        return None

    table_words = [
        word
        for row in rows
        for word in row.words
        if left - 2.0 <= word.center_x <= right + 2.0
        and top - 2.0 <= word.center_y <= bottom + 2.0
    ]
    if not table_words:
        return None

    row_count = len(y_lines) - 1
    col_count = len(x_lines) - 1
    word_cells: list[list[list[Word]]] = [
        [[] for _col in range(col_count)] for _row in range(row_count)
    ]
    for word in table_words:
        row_index = interval_index(y_lines, word.center_y)
        col_index = interval_index(x_lines, word.center_x)
        if row_index is None or col_index is None:
            continue
        word_cells[row_index][col_index].append(word)

    matrix = [
        [join_cell_words(cell_words) for cell_words in row_cells]
        for row_cells in word_cells
    ]
    trimmed_result = trim_matrix_edges(matrix, x_lines, y_lines)
    if trimmed_result is None:
        return None
    matrix, x_lines, y_lines = trimmed_result
    if len(matrix) < min_rows or (len(matrix[0]) if matrix else 0) < min_cols:
        return None

    horizontal_merge_groups = horizontal_merge_groups_for_grid(x_lines, y_lines, vertical)
    vertical_merge_groups = vertical_merge_groups_for_grid(x_lines, y_lines, horizontal)
    matrix, horizontal_merges = normalize_horizontal_merges(matrix, horizontal_merge_groups)
    matrix, vertical_merges = normalize_vertical_merges(matrix, vertical_merge_groups)
    merged_cells = horizontal_merges + vertical_merges
    row_indices = [
        row.index
        for row in rows
        if top - 2.0 <= row.center_y <= bottom + 2.0
        and row.x1 >= left - 2.0
        and row.x0 <= right + 2.0
    ]
    return TableCandidate(
        page_no=page_no,
        table_no=table_no,
        row_indices=row_indices,
        bbox=round_bbox([min(x_lines), min(y_lines), max(x_lines), max(y_lines)]),
        cells=matrix,
        method="drawing_grid",
        x_lines=[round(value, 2) for value in x_lines],
        y_lines=[round(value, 2) for value in y_lines],
        merged_cells=merged_cells,
    )


def detect_grid_tables(
    rows: list[TextRow],
    drawings: list[Any],
    page_no: int,
    page_width: float,
    page_height: float,
    min_cols: int,
    min_rows: int,
) -> list[TableCandidate]:
    horizontal, vertical = extract_grid_lines_from_drawings(drawings)
    regions = detect_grid_regions(
        horizontal=horizontal,
        vertical=vertical,
        page_width=page_width,
        page_height=page_height,
        min_cols=min_cols,
        min_rows=min_rows,
    )
    tables: list[TableCandidate] = []
    for region in regions:
        table = build_grid_table_candidate(
            page_no=page_no,
            table_no=len(tables) + 1,
            rows=rows,
            horizontal=horizontal,
            vertical=vertical,
            region=region,
            min_cols=min_cols,
            min_rows=min_rows,
        )
        if table is not None:
            tables.append(table)
    return tables


def with_table_number(table: TableCandidate, table_no: int) -> TableCandidate:
    return TableCandidate(
        page_no=table.page_no,
        table_no=table_no,
        row_indices=table.row_indices,
        bbox=table.bbox,
        cells=table.cells,
        method=table.method,
        x_lines=table.x_lines,
        y_lines=table.y_lines,
        merged_cells=table.merged_cells,
    )


def merge_table_candidates(
    grid_tables: list[TableCandidate],
    text_tables: list[TableCandidate],
) -> list[TableCandidate]:
    tables = list(grid_tables)
    for table in text_tables:
        if any(rect_overlap_ratio(table.bbox, grid_table.bbox) >= 0.50 for grid_table in grid_tables):
            continue
        tables.append(table)
    tables.sort(key=lambda item: (float(item.bbox[1]), float(item.bbox[0])))
    return [with_table_number(table, index) for index, table in enumerate(tables, start=1)]


def split_row_into_segments(row: TextRow, cell_gap: float) -> list[RowSegment]:
    segments: list[RowSegment] = []
    current: list[Word] = []
    last_x1: float | None = None

    for word in sorted(row.words, key=lambda item: item.x0):
        if current and last_x1 is not None and word.x0 - last_x1 > cell_gap:
            segments.append(segment_from_words(row.index, current))
            current = [word]
        else:
            current.append(word)
        last_x1 = word.x1

    if current:
        segments.append(segment_from_words(row.index, current))
    return segments


def segment_from_words(row_index: int, words: list[Word]) -> RowSegment:
    return RowSegment(
        row_index=row_index,
        x0=min(word.x0 for word in words),
        y0=min(word.y0 for word in words),
        x1=max(word.x1 for word in words),
        y1=max(word.y1 for word in words),
        text=join_words(words),
    )


def detect_tables(
    rows: list[TextRow],
    page_no: int,
    min_cols: int,
    min_rows: int,
    cell_gap_override: float | None,
) -> list[TableCandidate]:
    if not rows:
        return []

    heights = [word.height for row in rows for word in row.words if word.height > 0]
    median_height = median(heights) if heights else 8.0
    cell_gap = cell_gap_override if cell_gap_override is not None else max(12.0, median_height * 1.8)
    row_gap = max(18.0, median_height * 2.4)
    col_tol = max(10.0, median_height * 1.6)

    row_segments = {
        row.index: split_row_into_segments(row, cell_gap)
        for row in rows
    }

    groups: list[list[TextRow]] = []
    current: list[TextRow] = []

    def flush_current() -> None:
        nonlocal current
        if len(current) >= min_rows:
            groups.append(current)
        current = []

    for row in rows:
        segments = row_segments[row.index]
        eligible = len(segments) >= min_cols
        if not eligible:
            flush_current()
            continue

        if not current:
            current = [row]
            continue

        previous = current[-1]
        if row.y0 - previous.y1 <= row_gap:
            current.append(row)
        else:
            flush_current()
            current = [row]

    flush_current()

    tables: list[TableCandidate] = []
    for group in groups:
        table = build_table_candidate(
            page_no=page_no,
            table_no=len(tables) + 1,
            rows=group,
            row_segments=row_segments,
            min_cols=min_cols,
            col_tol=col_tol,
        )
        if table is not None:
            tables.append(table)
    return tables


def build_table_candidate(
    page_no: int,
    table_no: int,
    rows: list[TextRow],
    row_segments: dict[int, list[RowSegment]],
    min_cols: int,
    col_tol: float,
) -> TableCandidate | None:
    points: list[tuple[float, int]] = []
    for row in rows:
        for segment in row_segments[row.index]:
            points.append((segment.x0, row.index))

    columns = cluster_columns(points, tolerance=col_tol, min_appearances=min(2, len(rows)))
    if len(columns) < min_cols:
        return None

    cells: list[list[str]] = []
    used_words: list[Word] = []
    for row in rows:
        row_cells = cells_from_words(row.words, columns)
        cells.append(row_cells)
        used_words.extend(row.words)

    if not used_words:
        return None

    return TableCandidate(
        page_no=page_no,
        table_no=table_no,
        row_indices=[row.index for row in rows],
        bbox=round_bbox(
            [
                min(word.x0 for word in used_words),
                min(word.y0 for word in used_words),
                max(word.x1 for word in used_words),
                max(word.y1 for word in used_words),
            ]
        ),
        cells=cells,
    )


def cells_from_words(words: list[Word], columns: list[float]) -> list[str]:
    cells = ["" for _ in columns]
    for word in sorted(words, key=lambda item: item.x0):
        column_index = nearest_column(columns, word.x0)
        if column_index is None:
            continue
        if cells[column_index]:
            cells[column_index] += " " + word.text
        else:
            cells[column_index] = word.text
    return cells


def cells_from_segments(segments: list[RowSegment], columns: list[float]) -> list[str]:
    cells = ["" for _ in columns]
    for segment in segments:
        column_index = nearest_column(columns, segment.x0)
        if column_index is None:
            continue
        if cells[column_index]:
            cells[column_index] += " " + segment.text
        else:
            cells[column_index] = segment.text
    return cells


def cluster_columns(
    points: list[tuple[float, int]],
    tolerance: float,
    min_appearances: int,
) -> list[float]:
    clusters: list[dict[str, Any]] = []
    for x0, row_index in sorted(points, key=lambda item: item[0]):
        if not clusters or abs(x0 - float(clusters[-1]["center"])) > tolerance:
            clusters.append({"values": [x0], "rows": {row_index}, "center": x0})
            continue
        cluster = clusters[-1]
        cluster["values"].append(x0)
        cluster["rows"].add(row_index)
        cluster["center"] = sum(cluster["values"]) / len(cluster["values"])

    return [
        float(cluster["center"])
        for cluster in clusters
        if len(cluster["rows"]) >= min_appearances
    ]


def nearest_column(columns: list[float], x0: float) -> int | None:
    if not columns:
        return None
    return min(range(len(columns)), key=lambda index: abs(columns[index] - x0))


def extract_annotations(page: fitz.Page) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    annot_iter = page.annots()
    if annot_iter is None:
        return annotations
    for annot in annot_iter:
        annotations.append(
            {
                "type": json_safe(annot.type),
                "rect": round_bbox(annot.rect),
                "info": json_safe(annot.info),
            }
        )
    return annotations


def rel_link(base_dir: Path, path: Path | None) -> str:
    if path is None:
        return ""
    return path.relative_to(base_dir).as_posix()


def markdown_escape_cell(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "<br>")
        .strip()
    )


def table_to_lightweight_text(table: TableCandidate) -> str:
    if not table.cells:
        return ""
    column_count = max(len(row) for row in table.cells)
    normalized_rows = [
        row + [""] * (column_count - len(row))
        for row in table.cells
    ]
    lines = [
        (
            f"[TABLE page={table.page_no} table={table.table_no} "
            f"bbox={table.bbox} rows={len(normalized_rows)} cols={column_count}]"
        ),
    ]
    if table.merged_cells:
        merge_parts = []
        for merge in table.merged_cells:
            row = merge.get("row")
            col = merge.get("col")
            rowspan = merge.get("rowspan", 1)
            colspan = merge.get("colspan", 1)
            text = markdown_escape_cell(str(merge.get("text") or ""))
            merge_parts.append(f"r{row}c{col} rowspan={rowspan} colspan={colspan} text={text}")
        lines.append("merged: " + "; ".join(merge_parts))
    for row_index, row in enumerate(normalized_rows, start=1):
        cells = " | ".join(markdown_escape_cell(cell) for cell in row)
        lines.append(f"row {row_index}: {cells}")
    lines.append("[/TABLE]")
    return "\n".join(lines)


def image_to_markdown(
    out_dir: Path,
    image: ImageRecord,
    placement_no: int | None,
    bbox: BBox | None,
) -> str:
    image_path = rel_link(out_dir, image.png_path or image.raw_path)
    raw_path = rel_link(out_dir, image.raw_path)
    alt = f"page {image.page_no} image {image.image_no} xref {image.xref}"
    details = [
        f"page={image.page_no}",
        f"image={image.image_no}",
        f"xref={image.xref}",
        f"smask={image.smask}",
        f"size={image.width}x{image.height}",
    ]
    if placement_no is not None:
        details.append(f"placement={placement_no}")
    if bbox is not None:
        details.append(f"bbox={bbox}")
    if raw_path:
        details.append(f"raw={raw_path}")
    if image.error:
        details.append(f"error={image.error}")

    if image_path:
        return f"<!-- image {' '.join(details)} -->\n![{alt}]({image_path})"
    return f"<!-- image {' '.join(details)} -->"


def build_page_markdown(
    out_dir: Path,
    rows: list[TextRow],
    tables: list[TableCandidate],
    images: list[ImageRecord],
) -> str:
    covered_rows = {
        row_index
        for table in tables
        for row_index in table.row_indices
    }
    table_by_start = {
        min(table.row_indices): table
        for table in tables
        if table.row_indices
    }

    elements: list[tuple[float, int, str]] = []
    for row in rows:
        if row.index in table_by_start:
            table = table_by_start[row.index]
            elements.append((table.bbox[1], 1, table_to_lightweight_text(table)))
            continue
        if row.index in covered_rows:
            continue
        if row.text:
            elements.append((row.y0, 2, row.text))

    trailing_images: list[str] = []
    for image in images:
        if image.rects:
            for placement_index, bbox in enumerate(image.rects, start=1):
                elements.append(
                    (
                        bbox[1],
                        0,
                        image_to_markdown(out_dir, image, placement_index, bbox),
                    )
                )
        else:
            trailing_images.append(image_to_markdown(out_dir, image, None, None))

    elements.sort(key=lambda item: (item[0], item[1]))
    blocks = [block for _, _, block in elements if block.strip()]
    blocks.extend(trailing_images)
    return "\n\n".join(blocks).strip()


def build_full_markdown(
    pages: list[PageExtraction],
) -> str:
    parts: list[str] = []
    for page in pages:
        parts.extend([f"## Page {page.page_no}", ""])
        if page.markdown:
            parts.append(page.markdown)
        else:
            parts.append("<!-- no text-layer words or embedded images detected on this page -->")
        parts.append("")

    return "\n".join(parts).strip() + "\n"


def esc(value: Any) -> str:
    return html.escape(safe_text(value), quote=True)


def build_html(
    pdf_path: Path,
    out_dir: Path,
    pages: list[PageExtraction],
) -> str:
    page_count = len(pages)
    image_count = sum(len(page.images) for page in pages)
    table_count = sum(len(page.tables) for page in pages)
    drawing_count = sum(len(page.drawings) for page in pages)
    pages_html = "\n".join(page_to_html(out_dir, page) for page in pages)
    extraction_text = (
        'Text: <code>page.get_text("words")</code>. Images: '
        '<code>page.get_images(full=True)</code>. Tables: drawing-grid first, '
        'then text-coordinate fallback, rendered as lightweight <code>[TABLE]</code> '
        'blocks with no header inference.'
    )
    return f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PDF content extraction report</title>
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
    .top, .page-section {{
      max-width: 1280px;
      margin: 0 auto 18px;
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
    .links {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 12px;
    }}
    .links a {{
      display: inline-block;
      border: 1px solid #c9d2de;
      border-radius: 6px;
      background: #ffffff;
      padding: 8px 10px;
      text-decoration: none;
    }}
    .page-section {{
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
      grid-template-columns: minmax(220px, 36%) 1fr;
      min-height: 320px;
    }}
    .page-preview {{
      padding: 16px;
      border-right: 1px solid #d5dce6;
      background: #fbfcfe;
    }}
    .page-preview img {{
      width: 100%;
      height: auto;
      border: 1px solid #c9d2de;
      background: #ffffff;
    }}
    .markdown {{
      min-width: 0;
      padding: 16px;
    }}
    .markdown pre {{
      margin: 0;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font: 13px/1.55 Consolas, "Courier New", monospace;
      color: #111827;
    }}
    code {{
      background: #e9eef5;
      padding: 2px 5px;
      border-radius: 4px;
    }}
    .missing {{
      color: #566573;
      padding: 12px;
      border: 1px dashed #c9d2de;
      border-radius: 6px;
    }}
    @media (max-width: 860px) {{
      body {{ padding: 12px; }}
      .page-body {{ grid-template-columns: 1fr; }}
      .page-preview {{ border-right: 0; border-bottom: 1px solid #d5dce6; }}
      .page-section > header {{ align-items: flex-start; flex-direction: column; }}
    }}
  </style>
</head>
<body>
  <main>
    <section class="top">
      <h1>PDF content extraction report</h1>
      <p>Source: <code>{esc(pdf_path)}</code></p>
      <p>{extraction_text}</p>
      <div class="summary">
        <div><strong>{page_count}</strong> pages</div>
        <div><strong>{image_count}</strong> image references</div>
        <div><strong>{table_count}</strong> table candidates</div>
        <div><strong>{drawing_count}</strong> drawing objects</div>
      </div>
      <div class="links">
        <a href="content.md">content.md</a>
        <a href="structure.json">structure.json</a>
      </div>
    </section>
    {pages_html}
  </main>
</body>
</html>
"""


def page_to_html(out_dir: Path, page: PageExtraction) -> str:
    preview_src = rel_link(out_dir, page.preview_path)
    preview_html = (
        f"<a href=\"{esc(preview_src)}\"><img src=\"{esc(preview_src)}\" "
        f"alt=\"page {page.page_no} preview\"></a>"
        if preview_src
        else "<div class=\"missing\">page preview disabled</div>"
    )
    return f"""
    <section class="page-section" id="page-{page.page_no}">
      <header>
        <h2>Page {page.page_no}</h2>
        <span>{len(page.images)} image(s), {len(page.tables)} table candidate(s), {len(page.drawings)} drawing object(s), {len(page.rows)} text row(s)</span>
      </header>
      <div class="page-body">
        <aside class="page-preview">{preview_html}</aside>
        <section class="markdown"><pre>{esc(page.markdown)}</pre></section>
      </div>
    </section>
    """


def page_to_structure(out_dir: Path, page: PageExtraction) -> dict[str, Any]:
    return {
        "page_no": page.page_no,
        "size": [round(page.width, 2), round(page.height, 2)],
        "preview": rel_link(out_dir, page.preview_path),
        "text_rows": [
            {
                "index": row.index,
                "bbox": row.bbox,
                "text": row.text,
                "words": [
                    {
                        "bbox": round_bbox([word.x0, word.y0, word.x1, word.y1]),
                        "text": word.text,
                        "block_no": word.block_no,
                        "line_no": word.line_no,
                        "word_no": word.word_no,
                    }
                    for word in row.words
                ],
            }
            for row in page.rows
        ],
        "tables": [
            {
                "table_no": table.table_no,
                "method": table.method,
                "bbox": table.bbox,
                "row_indices": table.row_indices,
                "x_lines": table.x_lines,
                "y_lines": table.y_lines,
                "merged_cells": table.merged_cells,
                "cells": table.cells,
            }
            for table in page.tables
        ],
        "images": [
            {
                "image_no": image.image_no,
                "xref": image.xref,
                "smask": image.smask,
                "size": [image.width, image.height],
                "bpc": image.bpc,
                "colorspace": image.colorspace,
                "alt_colorspace": image.alt_colorspace,
                "name": image.name,
                "filter": image.filter_name,
                "referencer": image.referencer,
                "raw_ext": image.raw_ext,
                "raw_size": image.raw_size,
                "png": rel_link(out_dir, image.png_path),
                "raw": rel_link(out_dir, image.raw_path),
                "rects": image.rects,
                "error": image.error,
            }
            for image in page.images
        ],
        "drawings": json_safe(page.drawings),
        "fonts": json_safe(page.fonts),
        "links": json_safe(page.links),
        "annotations": page.annotations,
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, fitz.Rect):
        return round_bbox(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, bytes):
        return f"<bytes {len(value)}>"
    return safe_text(value)


def extract_page(
    doc: fitz.Document,
    page: fitz.Page,
    out_dir: Path,
    page_no: int,
    dpi: int,
    render_pages: bool,
    min_table_cols: int,
    min_table_rows: int,
    cell_gap: float | None,
) -> PageExtraction:
    preview_path = render_page_preview(page, out_dir, page_no, dpi) if render_pages else None
    rows = group_words_into_rows(extract_words(page))
    drawings = page.get_drawings()
    grid_tables = detect_grid_tables(
        rows=rows,
        drawings=drawings,
        page_no=page_no,
        page_width=float(page.rect.width),
        page_height=float(page.rect.height),
        min_cols=min_table_cols,
        min_rows=min_table_rows,
    )
    text_tables = detect_tables(
        rows=rows,
        page_no=page_no,
        min_cols=min_table_cols,
        min_rows=min_table_rows,
        cell_gap_override=cell_gap,
    )
    tables = merge_table_candidates(grid_tables, text_tables)
    images = extract_images(doc, page, out_dir, page_no)
    markdown = build_page_markdown(out_dir, rows, tables, images)
    return PageExtraction(
        page_no=page_no,
        width=float(page.rect.width),
        height=float(page.rect.height),
        preview_path=preview_path,
        rows=rows,
        tables=tables,
        images=images,
        drawings=drawings,
        fonts=page.get_fonts(full=True),
        links=page.get_links(),
        annotations=extract_annotations(page),
        markdown=markdown,
    )


def build_report(
    pdf_path: Path,
    out_dir: Path,
    dpi: int,
    render_pages: bool,
    min_table_cols: int,
    min_table_rows: int,
    cell_gap: float | None,
) -> tuple[Path, Path, Path]:
    pages: list[PageExtraction] = []
    with fitz.open(pdf_path) as doc:
        metadata = json_safe(doc.metadata)
        for page_index, page in enumerate(doc, start=1):
            pages.append(
                extract_page(
                    doc=doc,
                    page=page,
                    out_dir=out_dir,
                    page_no=page_index,
                    dpi=dpi,
                    render_pages=render_pages,
                    min_table_cols=min_table_cols,
                    min_table_rows=min_table_rows,
                    cell_gap=cell_gap,
                )
            )

    markdown_path = out_dir / "content.md"
    json_path = out_dir / "structure.json"
    html_path = out_dir / "index.html"

    markdown_path.write_text(
        build_full_markdown(pages),
        encoding="utf-8",
    )
    structure = {
        "source": str(pdf_path),
        "engine": "pymupdf",
        "metadata": metadata,
        "page_count": len(pages),
        "pages": [page_to_structure(out_dir, page) for page in pages],
    }
    json_path.write_text(
        json.dumps(structure, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    html_path.write_text(
        build_html(pdf_path, out_dir, pages),
        encoding="utf-8",
    )
    return markdown_path, json_path, html_path


def main() -> int:
    args = parse_args()
    if not args.pdf:
        raise SystemExit(
            "PDF path is required. Example: python extract_pdf_content_markdown.py sample.pdf"
        )

    pdf_path = Path(args.pdf).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise SystemExit(f"Input is not a PDF file: {pdf_path}")
    if args.dpi <= 0:
        raise SystemExit("--dpi must be greater than 0")
    if args.min_table_cols <= 1:
        raise SystemExit("--min-table-cols must be greater than 1")
    if args.min_table_rows <= 1:
        raise SystemExit("--min-table-rows must be greater than 1")
    if args.cell_gap is not None and args.cell_gap <= 0:
        raise SystemExit("--cell-gap must be greater than 0")

    prepare_out_dir(out_dir, clean=args.clean, pdf_path=pdf_path)
    markdown_path, json_path, html_path = build_report(
        pdf_path=pdf_path,
        out_dir=out_dir,
        dpi=args.dpi,
        render_pages=not args.no_page_preview,
        min_table_cols=args.min_table_cols,
        min_table_rows=args.min_table_rows,
        cell_gap=args.cell_gap,
    )
    print(f"Markdown: {markdown_path}")
    print(f"Structure JSON: {json_path}")
    print(f"HTML report: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
