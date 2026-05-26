# PDF page image extraction experiment

PyMuPDF の `page.get_images(full=True)` をページごとに実行し、抽出結果を HTML で確認するための小さな実験コードです。

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Run

```powershell
python .\extract_pdf_images_report.py .\input.pdf --out .\pdf_image_report --clean
```

生成される主なファイル:

- `pdf_image_report/index.html`: 確認用HTML
- `pdf_image_report/pages/`: 各ページのプレビューPNG
- `pdf_image_report/images/`: ブラウザ表示しやすい正規化PNG
- `pdf_image_report/raw/`: `doc.extract_image(xref)` で取り出した元画像

## Options

```powershell
python .\extract_pdf_images_report.py .\input.pdf --out .\report --dpi 160
python .\extract_pdf_images_report.py .\input.pdf --out .\report --no-page-preview
```

HTML には、ページ番号、ページ内の画像出現番号、`xref`、`smask`、サイズ、色空間、フィルタ、抽出ファイルへのリンクが表示されます。同じ `xref` が複数ページや同一ページに出る場合も、出現ごとに確認できます。

## Markdown-like content extraction

画像情報に加えて、テキストレイヤーをMarkdown風に出力し、座標情報から簡易的に表を復元する実験用スクリプトもあります。

```powershell
python .\extract_pdf_content_markdown.py .\input.pdf --out .\pdf_content_markdown --clean
```

生成される主なファイル:

- `pdf_content_markdown/content.md`: Markdown風の抽出テキスト
- `pdf_content_markdown/index.html`: ページプレビューと抽出Markdownを並べた確認用HTML
- `pdf_content_markdown/structure.json`: テキスト行、単語bbox、表bbox、画像xref、フォント、リンク、注釈などの構造情報
- `pdf_content_markdown/images/`: `page.get_images(full=True)` から抽出した画像PNG
- `pdf_content_markdown/raw/`: `doc.extract_image(xref)` で取り出した元画像

テーブル復元はまず `page.get_drawings()` の水平線・垂直線から罫線グリッドを作り、単語の中心座標をセルに割り当てます。罫線の欠落から判定できる結合セルは、先頭セルへ値を寄せて `merged:` 行と `structure.json` の `merged_cells` に残します。セル内改行は `content.md` では `<br>`、`structure.json` では `\n` として保持します。罫線グリッドが取れない場合のみ、`page.get_text("words")` の単語座標を使った従来のテキスト整列ベース復元へフォールバックします。ヘッダー推定はせず、検出した行列構造だけを `row N: ...` として出力します。PDFによって閾値調整が必要な場合は `--cell-gap`, `--min-table-cols`, `--min-table-rows` を変更してください。
