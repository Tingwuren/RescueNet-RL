"""Extract all case metadata and table steps from the acceptance Word source."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "word/测试大纲/9 测试大纲.docx"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def extract(source=SOURCE):
    with ZipFile(source) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    cases, current = {}, None
    for node in root.find("w:body", NS):
        if node.tag.endswith("}p"):
            text = "".join(t.text or "" for t in node.findall(".//w:t", NS))
            match = re.match(r"^(TC-ZB-\d{2}-\d{2})\s+(.+)$", text)
            if match:
                current = {"id": match[1], "title": match[2], "fields": {}, "steps": [], "route": "train" if match[1].startswith("TC-ZB-01") else "tester"}
                cases[match[1]] = current  # Body headings replace the table-of-contents entries.
        elif node.tag.endswith("}tbl") and current is not None:
            rows = [["\n".join("".join(t.text or "" for t in p.findall(".//w:t", NS)) for p in cell.findall(".//w:p", NS)) for cell in row.findall("w:tc", NS)] for row in node.findall("w:tr", NS)]
            if rows and rows[0][0] == "项目":
                current["fields"].update({row[0]: row[1] for row in rows[1:] if len(row) > 1})
            if rows and rows[0][0] == "步骤":
                current["steps"] = [dict(zip(["step", "operation", "expected", "criterion"], row)) for row in rows[1:] if len(row) >= 4]
    assert len(cases) == 24 and all(case["steps"] for case in cases.values())
    return {"source": str(source.relative_to(ROOT)), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "table_count": len(root.findall(".//w:tbl", NS)), "cases": list(cases.values())}


if __name__ == "__main__":
    output = ROOT / "docs/测试大纲/测试用例.json"
    output.write_text(json.dumps(extract(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted 24 cases to {output}")
