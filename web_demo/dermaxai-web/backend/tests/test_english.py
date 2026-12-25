"""Số liệu khoá luận hiện trên web phải có bản tiếng Anh và trùng với bản tĩnh dùng cho GitHub Pages.

Khoá của bản tiếng Anh là nguyên câu tiếng Việt: sửa một câu trong app/thesis_data.py mà quên en.ts thì câu đó lại hiện
tiếng Việt, quên summary.json thì trang tĩnh hiện số cũ.
"""
import json
import re
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


def test_thesis_text_has_english():
    from app import thesis_data as td
    source = (FRONTEND / "src/i18n/en.ts").read_text(encoding="utf-8")
    english = {json.loads(f'"{key}"') for key in re.findall(r'^  "((?:[^"\\]|\\.)*)": "', source, re.M)}
    shown = [td.SOURCE, td.READING, *td.LIMITATIONS]
    shown += [model[field] for model in td.MODELS.values() for field in ("role", "intervention")]
    assert [text for text in shown if text not in english] == []


def test_audit_actions_have_labels():
    """Trang Nhật ký phải hiện tên hành động, không hiện mã như record_export."""
    app = Path(__file__).resolve().parents[1] / "app"
    codes = {code for path in app.rglob("*.py") for code in re.findall(r'audit\("([a-z_]+)"', path.read_text(encoding="utf-8"))}
    page = (FRONTEND / "src/pages/AdminAudit.tsx").read_text(encoding="utf-8")
    labels = set(re.findall(r'^  ([a-z_]+): tr\("', page.split("ACTION_VI", 1)[1].split("};", 1)[0], re.M))
    assert len(codes) > 30 and codes - labels == set()


def test_sample_case_text_has_english():
    """Ca mẫu mang sẵn hai câu do máy chủ viết: thời gian xuất hiện và mô tả."""
    code = (Path(__file__).resolve().parents[1] / "app/api/demo.py").read_text(encoding="utf-8")
    english = (FRONTEND / "src/i18n/en.ts").read_text(encoding="utf-8")
    texts = re.findall(r'(?:duration_text|patient_note)=f?"([^"]+)"', code)
    assert len(texts) == 2
    assert [text for text in texts if f'  "{text.replace("{source_index}", "{n}")}": "' not in english] == []


def test_static_summary_matches_thesis_data(client):
    static = json.loads((FRONTEND / "public/summary.json").read_text(encoding="utf-8"))
    live = client.get("/api/v1/public/summary").json()
    for part in ("source", "main", "intervention", "by_k", "reading", "limitations", "models"):
        assert static[part] == live[part], part
