"""Tạo tệp Word (.docx) và Excel (.xlsx) tối giản bằng zipfile + XML, không cần thư viện ngoài.

Chỉ dùng những phần định dạng mà Word / Excel / LibreOffice / Google Docs đều đọc được:
đoạn văn, tiêu đề, chữ đậm, bảng có viền; bảng tính một hoặc nhiều trang, hàng tiêu đề in đậm, độ rộng cột.
"""
import io
import zipfile
from datetime import datetime
from xml.sax.saxutils import escape


def _x(text):
    return escape("" if text is None else str(text), {'"': "&quot;"})


# ---------------------------------------------------------------- Word
class Docx:
    """Ghép nội dung tuần tự: heading(), para(), table(), rồi bytes()."""

    def __init__(self, title="Document", author="DermaXAI"):
        self.title, self.author, self.body = title, author, []

    def _run(self, text, bold=False, size=None, color=None, italic=False):
        props = ""
        if bold:
            props += "<w:b/>"
        if italic:
            props += "<w:i/>"
        if color:
            props += f'<w:color w:val="{color}"/>'
        if size:
            props += f'<w:sz w:val="{int(size * 2)}"/><w:szCs w:val="{int(size * 2)}"/>'
        lines = str(text or "").split("\n")
        parts = []
        for i, line in enumerate(lines):
            if i:
                parts.append("<w:br/>")
            parts.append(f'<w:t xml:space="preserve">{_x(line)}</w:t>')
        return f"<w:r><w:rPr>{props}</w:rPr>{''.join(parts)}</w:r>"

    def para(self, text="", bold=False, size=None, align=None, color=None, italic=False, space_after=80, runs=None):
        ppr = f'<w:spacing w:after="{space_after}"/>'
        if align:
            ppr += f'<w:jc w:val="{align}"/>'
        content = "".join(self._run(t, **o) for t, o in runs) if runs else self._run(text, bold, size, color, italic)
        self.body.append(f"<w:p><w:pPr>{ppr}</w:pPr>{content}</w:p>")

    def heading(self, text, level=1):
        size = {0: 18, 1: 13, 2: 11.5}[level]
        color = "1D63B8" if level == 1 else "17202B"
        before = 240 if level else 0
        self.body.append(
            f'<w:p><w:pPr><w:spacing w:before="{before}" w:after="100"/>'
            + ('<w:jc w:val="center"/>' if level == 0 else "")
            + (f'<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="2" w:color="D5DAE0"/></w:pBdr>' if level == 1 else "")
            + f"</w:pPr>{self._run(text, bold=True, size=size, color=color)}</w:p>")

    def table(self, rows, widths=None, header=False, label_col=False):
        """rows: danh sách hàng, mỗi hàng là danh sách ô (chuỗi). widths tính bằng twip (1 cm ≈ 567)."""
        n = max(len(r) for r in rows) if rows else 1
        widths = widths or [int(9000 / n)] * n
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="C9D0D8"/>'
        borders = "".join(border.format(s) for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        out = [f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:tblBorders>{borders}</w:tblBorders>'
               '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
               '<w:bottom w:w="60" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
               f"</w:tblPr><w:tblGrid>{grid}</w:tblGrid>"]
        for ri, row in enumerate(rows):
            out.append("<w:tr>")
            for ci in range(n):
                text = row[ci] if ci < len(row) else ""
                shade = header and ri == 0 or label_col and ci == 0
                tcpr = f'<w:tcW w:w="{widths[ci]}" w:type="dxa"/>'
                if shade:
                    tcpr += '<w:shd w:val="clear" w:color="auto" w:fill="F1F4F7"/>'
                out.append(f"<w:tc><w:tcPr>{tcpr}</w:tcPr><w:p><w:pPr><w:spacing w:after=\"0\"/></w:pPr>"
                           f"{self._run(text, bold=shade, size=10)}</w:p></w:tc>")
            out.append("</w:tr>")
        out.append("</w:tbl>")
        self.body.append("".join(out))
        self.para("", space_after=40)

    def bytes(self):
        ns = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
              'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
        sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1418" w:header="567" w:footer="567" w:gutter="0"/>'
                "</w:sectPr>")
        document = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {ns}><w:body>{"".join(self.body)}{sect}</w:body></w:document>'
        styles = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                  '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                  '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Arial" w:cs="Arial"/>'
                  '<w:sz w:val="21"/><w:szCs w:val="21"/><w:lang w:val="vi-VN"/></w:rPr></w:rPrDefault>'
                  '<w:pPrDefault><w:pPr><w:spacing w:after="80" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
                  '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
                  "</w:styles>")
        now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        files = {
            "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            "</Types>",
            "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            "</Relationships>",
            "word/_rels/document.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            "</Relationships>",
            "word/document.xml": document,
            "word/styles.xml": styles,
            "docProps/core.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{_x(self.title)}</dc:title><dc:creator>{_x(self.author)}</dc:creator>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created></cp:coreProperties>',
        }
        return _zip(files)


# ---------------------------------------------------------------- Excel
def _col(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def xlsx(sheets):
    """sheets: danh sách (tên trang, hàng, độ rộng cột). Hàng đầu là tiêu đề (in đậm, cố định khi cuộn)."""
    sheet_xml, wb_sheets, wb_rels, overrides = {}, [], [], []
    for idx, (name, rows, widths) in enumerate(sheets, start=1):
        cols = "".join(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths or []))
        out = []
        for r, row in enumerate(rows, start=1):
            cells = []
            for c, v in enumerate(row):
                ref = f"{_col(c)}{r}"
                style = ' s="1"' if r == 1 else ' s="2"'
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    cells.append(f'<c r="{ref}"{style}><v>{v}</v></c>')
                else:
                    cells.append(f'<c r="{ref}" t="inlineStr"{style}><is><t xml:space="preserve">{_x(v)}</t></is></c>')
            out.append(f'<row r="{r}">{"".join(cells)}</row>')
        last = f"{_col(max(len(rows[0]) - 1, 0))}{max(len(rows), 1)}" if rows else "A1"
        sheet_xml[f"xl/worksheets/sheet{idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
            f'{"<cols>" + cols + "</cols>" if cols else ""}<sheetData>{"".join(out)}</sheetData>'
            f'<autoFilter ref="A1:{last}"/></worksheet>')
        safe = "".join(ch for ch in name if ch not in '[]:*?/\\')[:31] or f"Sheet{idx}"
        wb_sheets.append(f'<sheet name="{_x(safe)}" sheetId="{idx}" r:id="rId{idx}"/>')
        wb_rels.append(f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>')
        overrides.append(f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
    n = len(sheets)
    wb_rels.append(f'<Relationship Id="rId{n + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + "".join(overrides) + "</Types>",
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>",
        "xl/workbook.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(wb_sheets)}</sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(wb_rels) + "</Relationships>",
        "xl/styles.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2"><font><sz val="11"/><name val="Arial"/></font><font><b/><sz val="11"/><name val="Arial"/></font></fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFEAF0F7"/><bgColor indexed="64"/></patternFill></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf></cellXfs>'
        "</styleSheet>",
        **sheet_xml,
    }
    return _zip(files)


def _zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["[Content_Types].xml"] + [k for k in files if k != "[Content_Types].xml"]:
            z.writestr(name, files[name])
    return buf.getvalue()
