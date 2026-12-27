"""
Uploads avatar_hn_emblem.png to GitHub (davicales) and Hugging Face (cetha) via CDP DOM.setFileInputFiles.
Also fixes GitHub Name -> 'Hieu Nguyen' and fills Hugging Face profile fields for full sync.
DBSC-safe: never closes browser.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
from pathlib import Path

import websockets

AVATAR = str(Path(r"C:\Users\huyen\Downloads\Tool\research_publications\assets\avatar_hn_emblem.png"))
SHOT_DIR = Path(r"C:\Users\huyen\Downloads\Tool\scratch\profile_sync_shots")
SHOT_DIR.mkdir(parents=True, exist_ok=True)
ORCID_URL = "https://orcid.org/0009-0002-1370-0658"

p = pathlib.Path(os.environ["LOCALAPPDATA"]) / "Google" / "Chrome" / "User Data" / "DevToolsActivePort"
lines = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
ws_url = f"ws://127.0.0.1:{int(lines[0])}{lines[1]}"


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

        # 1. GitHub avatar + display name
        gh_tab = next((t for t in pages if "github.com" in t.get("url", "")), None)
        if gh_tab:
            att = await send("Target.attachToTarget", {"targetId": gh_tab["targetId"], "flatten": True})
            sid = att["sessionId"]
            try:
                await send("Page.enable", sid=sid)
                await send("DOM.enable", sid=sid)
                if "settings/profile" not in gh_tab["url"]:
                    await send("Page.navigate", {"url": "https://github.com/settings/profile"}, sid=sid)
                    await asyncio.sleep(2.5)

                # Update Name input (find by label 'Name')
                name_res = await eval_js(sid, """(() => {
                    const inp = Array.from(document.querySelectorAll('input[type="text"]')).find(i => {
                        const lbl = document.querySelector(`label[for="${i.id}"]`);
                        return lbl && lbl.innerText.trim() === 'Name';
                    });
                    if (!inp) return 'name_input_not_found';
                    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                    setter.call(inp, 'Hieu Nguyen');
                    inp.dispatchEvent(new Event('input', {bubbles: true}));
                    inp.dispatchEvent(new Event('change', {bubbles: true}));
                    return {id: inp.id, val: inp.value};
                })()""")
                print("GH NAME:", name_res, flush=True)

                # Upload avatar file input
                doc = await send("DOM.getDocument", sid=sid)
                q = await send("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": 'input[type="file"][accept*="image"], input#avatar_upload'}, sid=sid)
                if q.get("nodeId", 0) > 0:
                    await send("DOM.setFileInputFiles", {"files": [AVATAR], "nodeId": q["nodeId"]}, sid=sid)
                    print("GH AVATAR FILE SET", flush=True)
                    await asyncio.sleep(3.0)
                    # Click "Set new profile picture" in crop dialog if shown
                    crop_btn = await eval_js(sid, """(() => {
                        const btn = Array.from(document.querySelectorAll('button')).find(b => /set new profile picture/i.test(b.innerText || ''));
                        if (btn) { btn.click(); return 'clicked_crop_confirm'; }
                        return 'no_crop_dialog';
                    })()""")
                    print("GH CROP:", crop_btn, flush=True)
                    await asyncio.sleep(3.0)
                else:
                    print("GH AVATAR INPUT NOT FOUND", flush=True)

                # Save profile form (name update)
                save_btn = await eval_js(sid, """(() => {
                    const btn = Array.from(document.querySelectorAll('button[type="submit"]')).find(b => /update profile/i.test(b.innerText || ''));
                    if (btn) { btn.click(); return true; }
                    return false;
                })()""")
                await asyncio.sleep(2.5)
                print("GH SAVED CLICK:", save_btn, flush=True)
                await shot(sid, "github_avatar_done.png")
            finally:
                await send("Target.detachFromTarget", {"sessionId": sid})

        # 2. Hugging Face profile sync + avatar
        hf_tab = next((t for t in pages if "huggingface.co" in t.get("url", "")), None)
        if hf_tab:
            att = await send("Target.attachToTarget", {"targetId": hf_tab["targetId"], "flatten": True})
            sid = att["sessionId"]
            try:
                await send("Page.enable", sid=sid)
                await send("DOM.enable", sid=sid)
                if "settings/profile" not in hf_tab["url"]:
                    await send("Page.navigate", {"url": "https://huggingface.co/settings/profile"}, sid=sid)
                    await asyncio.sleep(2.5)
                hf_fill = await eval_js(sid, f"""(() => {{
                    const setVal = (sel, val) => {{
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
                        fullname: setVal('input[name="fullname"]', 'Hieu Nguyen'),
                        homepage: setVal('input[name="homepage"]', '{ORCID_URL}'),
                        details: setVal('textarea[name="details"]', 'Short-form video provenance, watermark/text localization, perceptual hashing, multimodal benchmarks. ORCID: 0009-0002-1370-0658'),
                        github: setVal('input[name="github"]', 'davicales'),
                        twitter: setVal('input[name="twitter"]', 'davicales'),
                        linkedin: setVal('input[name="linkedin"]', 'https://www.linkedin.com/in/hieu-nguyen-8a9b09111/'),
                    }};
                }})()""")
                print("HF FILL:", json.dumps(hf_fill, ensure_ascii=False), flush=True)
                doc = await send("DOM.getDocument", sid=sid)
                q = await send("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": 'input[type="file"][accept*="image"], input[name="avatar"]'}, sid=sid)
                if q.get("nodeId", 0) > 0:
                    await send("DOM.setFileInputFiles", {"files": [AVATAR], "nodeId": q["nodeId"]}, sid=sid)
                    print("HF AVATAR FILE SET", flush=True)
                    await asyncio.sleep(2.0)
                save_hf = await eval_js(sid, """(() => {
                    const btn = Array.from(document.querySelectorAll('button')).find(b => /save changes/i.test(b.innerText || ''));
                    if (btn) { btn.click(); return true; }
                    return false;
                })()""")
                await asyncio.sleep(2.5)
                print("HF SAVED CLICK:", save_hf, flush=True)
                await shot(sid, "hf_avatar_done.png")
            finally:
                await send("Target.detachFromTarget", {"sessionId": sid})

        print("DONE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
