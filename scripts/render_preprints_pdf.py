"""
Academic Preprint HTML -> PDF Renderer via raw Chrome CDP Page.printToPDF.
DBSC-safe: opens a single temporary background target, renders A4 PDF with CSS @page
headers/footers and embedded 300-DPI figures, and closes ONLY that temporary target
(never closes the browser).

Usage:
  .venv\\Scripts\\python.exe research_publications/scripts/render_preprints_pdf.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import re
from pathlib import Path

import websockets

ROOT = Path(r"C:\Users\huyen\Downloads\Tool\research_publications")
PAPERS_DIR = ROOT / "papers"
FIG_DIR = ROOT / "figures"


def resolve_ws_url() -> str:
    p = pathlib.Path(os.environ["LOCALAPPDATA"]) / "Google" / "Chrome" / "User Data" / "DevToolsActivePort"
    lines = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return f"ws://127.0.0.1:{int(lines[0])}{lines[1]}"


def inline_images(html_text: str) -> str:
    def _replace(m: re.Match) -> str:
        fn = m.group(1)
        fp = FIG_DIR / fn
        if fp.exists():
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            return f'src="data:image/png;base64,{b64}"'
        return m.group(0)
    return re.sub(r'src="\.\./figures/([^"]+)"', _replace, html_text)


async def render_all_via_cdp(html_files: list[Path]) -> None:
    ws_url = resolve_ws_url()
    async with websockets.connect(ws_url, open_timeout=15, origin=None, max_size=50 * 1024 * 1024) as ws:
        msg_id = 0

        async def send(method: str, params: dict | None = None, sid: str | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            req: dict = {"id": msg_id, "method": method}
            if params:
                req["params"] = params
            if sid:
                req["sessionId"] = sid
            await ws.send(json.dumps(req))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=30)
                data = json.loads(raw)
                if data.get("id") == msg_id:
                    if "error" in data:
                        raise RuntimeError(f"CDP error in {method}: {data['error']}")
                    return data.get("result", {})

        for html_file in html_files:
            pdf_file = html_file.with_suffix(".pdf")
            tmp_html = html_file.with_suffix(".inlined.html")
            tmp_html.write_text(inline_images(html_file.read_text(encoding="utf-8")), encoding="utf-8")

            created = await send("Target.createTarget", {"url": "about:blank", "background": True})
            tid = created["targetId"]
            try:
                att = await send("Target.attachToTarget", {"targetId": tid, "flatten": True})
                sid = att["sessionId"]
                await send("Page.enable", sid=sid)
                await send("Page.navigate", {"url": tmp_html.as_uri()}, sid=sid)
                await asyncio.sleep(1.5)
                res = await send(
                    "Page.printToPDF",
                    {
                        "printBackground": True,
                        "preferCSSPageSize": True,
                        "paperWidth": 8.27,
                        "paperHeight": 11.69,
                        "marginTop": 0.0,
                        "marginBottom": 0.0,
                        "marginLeft": 0.0,
                        "marginRight": 0.0,
                    },
                    sid=sid,
                )
                pdf_bytes = base64.b64decode(res["data"])
                pdf_file.write_bytes(pdf_bytes)
                print(f"RENDERED: {pdf_file.name} ({len(pdf_bytes) / 1024:.1f} KB)")
            finally:
                try:
                    await send("Target.closeTarget", {"targetId": tid})
                except Exception:
                    pass
                tmp_html.unlink(missing_ok=True)


def main() -> None:
    html_files = [p for p in sorted(PAPERS_DIR.glob("*.html")) if not p.name.endswith(".inlined.html")]
    if not html_files:
        raise SystemExit("No HTML papers found in papers/")
    asyncio.run(render_all_via_cdp(html_files))


if __name__ == "__main__":
    main()
