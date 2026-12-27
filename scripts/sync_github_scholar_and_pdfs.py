"""
One-shot CDP sync:
  1. Updates GitHub profile (davicales) with Hieu Nguyen + ORCID 0009-0002-1370-0658.
  2. Fills Google Scholar new-profile form with exact IDs (#gsc_npp_*).
  3. Re-renders both final academic preprint PDFs with verified author identity.
  4. Saves verification screenshots into C:\\Users\\huyen\\Downloads\\Tool\\scratch\\.

Strictly DBSC-safe: never closes Chrome or user tabs.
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
SHOT_DIR = Path(r"C:\Users\huyen\Downloads\Tool\scratch\profile_sync_shots")
SHOT_DIR.mkdir(parents=True, exist_ok=True)

ORCID = "0009-0002-1370-0658"
ORCID_URL = f"https://orcid.org/{ORCID}"
DISPLAY_NAME = "Hieu Nguyen"
AFFILIATION = "Independent Researcher"
BIO = f"Independent Researcher | Short-Form Video Provenance, Perceptual Hashing & Multimodal Benchmarks | ORCID: {ORCID} | HF: cetha"
INTERESTS = "Short-Form Video Provenance, Computer Vision, Multimodal Benchmarks"

p = pathlib.Path(os.environ["LOCALAPPDATA"]) / "Google" / "Chrome" / "User Data" / "DevToolsActivePort"
lines = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
ws_url = f"ws://127.0.0.1:{int(lines[0])}{lines[1]}"


def inline_images(html_text: str) -> str:
    def _replace(m: re.Match) -> str:
        fn = m.group(1)
        fp = FIG_DIR / fn
        if fp.exists():
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            return f'src="data:image/png;base64,{b64}"'
        return m.group(0)
    return re.sub(r'src="\.\./figures/([^"]+)"', _replace, html_text)


async def main() -> None:
    print("CONNECTING TO CHROME CDP (click Allow on Chrome if prompted)...", flush=True)
    async with websockets.connect(ws_url, open_timeout=90, origin=None, max_size=50 * 1024 * 1024) as ws:
        msg_id = 0

        async def send(method: str, params: dict | None = None, sid: str | None = None, timeout: float = 25.0) -> dict:
            nonlocal msg_id
            msg_id += 1
            req: dict = {"id": msg_id, "method": method}
            if params:
                req["params"] = params
            if sid:
                req["sessionId"] = sid
            await ws.send(json.dumps(req))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                data = json.loads(raw)
                if data.get("id") == msg_id:
                    if "error" in data:
                        raise RuntimeError(f"CDP error in {method}: {data['error']}")
                    return data.get("result", {})

        async def eval_js(sid: str, expr: str):
            r = await send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True}, sid=sid)
            return r.get("result", {}).get("value")

        async def shot(sid: str, name: str) -> None:
            r = await send("Page.captureScreenshot", {"format": "png"}, sid=sid, timeout=20)
            (SHOT_DIR / name).write_bytes(base64.b64decode(r["data"]))
            print(f"SHOT: {SHOT_DIR / name}", flush=True)

        targets = (await send("Target.getTargets"))["targetInfos"]
        pages = [t for t in targets if t.get("type") == "page"]

        # 1. Sync GitHub settings/profile
        gh_tab = next((t for t in pages if "github.com" in t.get("url", "")), None)
        if gh_tab:
            att = await send("Target.attachToTarget", {"targetId": gh_tab["targetId"], "flatten": True})
            sid = att["sessionId"]
            try:
                if "settings/profile" not in gh_tab["url"]:
                    await send("Page.enable", sid=sid)
                    await send("Page.navigate", {"url": "https://github.com/settings/profile"}, sid=sid)
                    await asyncio.sleep(2.5)
                before = await eval_js(sid, """(() => ({
                    name: document.querySelector('#user_profile_name')?.value || '',
                    bio: document.querySelector('#user_profile_bio')?.value || '',
                    blog: document.querySelector('#user_profile_blog')?.value || '',
                    company: document.querySelector('#user_profile_company')?.value || '',
                    location: document.querySelector('#user_profile_location')?.value || '',
                    allIds: Array.from(document.querySelectorAll('input[id^="user_profile_"], textarea[id^="user_profile_"]')).map(e => e.id),
                }))()""")
                print("GH BEFORE:", json.dumps(before, ensure_ascii=False), flush=True)
                gh_res = await eval_js(sid, f"""(() => {{
                    const setForce = (sel, val) => {{
                        const el = document.querySelector(sel);
                        if (!el) return 'missing';
                        const setter = Object.getOwnPropertyDescriptor(
                            el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype,
                            'value'
                        ).set;
                        setter.call(el, val);
                        el.dispatchEvent(new Event('input', {{bubbles: true}}));
                        el.dispatchEvent(new Event('change', {{bubbles: true}}));
                        return el.value;
                    }};
                    return {{
                        name: setForce('#user_profile_name', {json.dumps(DISPLAY_NAME)}),
                        bio: setForce('#user_profile_bio', {json.dumps(BIO)}),
                        blog: setForce('#user_profile_blog', {json.dumps(ORCID_URL)}),
                        company: setForce('#user_profile_company', {json.dumps(AFFILIATION)}),
                        location: setForce('#user_profile_location', 'Vietnam'),
                    }};
                }})()""")
                print("GH SET:", json.dumps(gh_res, ensure_ascii=False), flush=True)
                clicked = await eval_js(sid, """(() => {
                    const btn = Array.from(document.querySelectorAll('button[type="submit"]')).find(b => /update profile/i.test(b.innerText || ''));
                    if (btn) { btn.click(); return true; }
                    return false;
                })()""")
                await asyncio.sleep(2.5)
                toast = await eval_js(sid, """(() => ({
                    url: location.href,
                    flash: (document.querySelector('.flash, [role="alert"], .js-flash-alert')?.innerText || '').trim().slice(0, 200),
                    name: document.querySelector('#user_profile_name')?.value || '',
                    company: document.querySelector('#user_profile_company')?.value || '',
                    location: document.querySelector('#user_profile_location')?.value || '',
                    blog: document.querySelector('#user_profile_blog')?.value || '',
                    bio: document.querySelector('#user_profile_bio')?.value || '',
                }))()""")
                print("GH SAVED:", json.dumps({"clicked": clicked, **toast}, ensure_ascii=False), flush=True)
                await shot(sid, "github_profile_synced.png")
            finally:
                await send("Target.detachFromTarget", {"sessionId": sid})

        # 2. Fill Google Scholar form (exact IDs #gsc_npp_*)
        sch_tab = next((t for t in pages if "scholar.google.com" in t.get("url", "")), None)
        if sch_tab:
            att = await send("Target.attachToTarget", {"targetId": sch_tab["targetId"], "flatten": True})
            sid = att["sessionId"]
            try:
                sch_res = await eval_js(sid, f"""(() => {{
                    const setForce = (sel, val) => {{
                        const el = document.querySelector(sel);
                        if (!el) return 'missing';
                        el.value = val;
                        el.dispatchEvent(new Event('input', {{bubbles: true}}));
                        el.dispatchEvent(new Event('change', {{bubbles: true}}));
                        return el.value;
                    }};
                    return {{
                        name: setForce('#gsc_npp_nun', {json.dumps(DISPLAY_NAME)}),
                        affiliation: setForce('#gsc_npp_nua', {json.dumps(AFFILIATION)}),
                        interests: setForce('#gsc_npp_nui', {json.dumps(INTERESTS)}),
                        homepage: setForce('#gsc_npp_nuh', {json.dumps(ORCID_URL)}),
                    }};
                }})()""")
                print("SCHOLAR FILLED:", json.dumps(sch_res, ensure_ascii=False), flush=True)
                await shot(sid, "scholar_profile_filled.png")
            finally:
                await send("Target.detachFromTarget", {"sessionId": sid})

        # 3. Also set Hugging Face full name / bio? Just navigate to settings/profile so user sees it cleanly or read current
        hf_tab = next((t for t in pages if "huggingface.co" in t.get("url", "")), None)
        if hf_tab:
            att = await send("Target.attachToTarget", {"targetId": hf_tab["targetId"], "flatten": True})
            sid = att["sessionId"]
            try:
                await send("Page.enable", sid=sid)
                await send("Page.navigate", {"url": "https://huggingface.co/settings/profile"}, sid=sid)
                await asyncio.sleep(2.5)
                hf_state = await eval_js(sid, """(() => ({
                    url: location.href,
                    inputs: Array.from(document.querySelectorAll('input[type="text"], input[type="url"], textarea')).map(e => ({name: e.name, id: e.id, val: (e.value||'').slice(0,80), ph: (e.placeholder||'').slice(0,40)})).slice(0, 12),
                }))()""")
                print("HF SETTINGS:", json.dumps(hf_state, ensure_ascii=False), flush=True)
                await shot(sid, "hf_profile_settings.png")
            finally:
                await send("Target.detachFromTarget", {"sessionId": sid})

        # 4. Re-render both final PDFs with verified Hieu Nguyen + ORCID
        html_files = [p for p in sorted(PAPERS_DIR.glob("*.html")) if not p.name.endswith(".inlined.html")]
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
                res = await send("Page.printToPDF", {
                    "printBackground": True, "preferCSSPageSize": True,
                    "paperWidth": 8.27, "paperHeight": 11.69,
                    "marginTop": 0.0, "marginBottom": 0.0, "marginLeft": 0.0, "marginRight": 0.0,
                }, sid=sid, timeout=30)
                pdf_bytes = base64.b64decode(res["data"])
                pdf_file.write_bytes(pdf_bytes)
                print(f"RENDERED FINAL PDF: {pdf_file.name} ({len(pdf_bytes)/1024:.1f} KB)", flush=True)
            finally:
                try:
                    await send("Target.closeTarget", {"targetId": tid})
                except Exception:
                    pass
                tmp_html.unlink(missing_ok=True)

        print("ALL DONE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
