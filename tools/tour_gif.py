"""Record the short animated tour in docs/images/how_it_works.gif from the built site.

Serve the site first (python -m http.server 8765 --bind 127.0.0.1 in cache/site), then:
    python tools/tour_gif.py [--url http://127.0.0.1:8765/]
Needs Playwright (pip install playwright) and Microsoft Edge or Chrome installed; Pillow for the GIF.
Each frame is a screenshot of the real page with a caption bar added; nothing is drawn by hand.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "how_it_works.gif"
W, H = 1280, 760          # browser viewport
SCALE = 0.625             # GIF is 800 px wide
BAR = 54                  # caption bar height in GIF pixels


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _frame(png: bytes, step: str, text: str) -> Image.Image:
    shot = Image.open(io.BytesIO(png)).convert("RGB")
    shot = shot.resize((int(W * SCALE), int(H * SCALE)), Image.LANCZOS)
    img = Image.new("RGB", (shot.width, shot.height + BAR), (11, 13, 15))
    img.paste(shot, (0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle((0, shot.height, img.width, shot.height + 3), fill=(232, 37, 26))
    d.text((16, shot.height + 15), step, font=_font(20), fill=(232, 37, 26))
    d.text((16 + d.textlength(step, font=_font(20)) + 12, shot.height + 15), text, font=_font(20), fill=(241, 243, 245))
    return img


def record(url: str, report: str) -> list[tuple[Image.Image, int]]:
    frames: list[tuple[Image.Image, int]] = []
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge")
        except Exception:
            browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": W, "height": H}, color_scheme="light")

        def snap(step: str, text: str, ms: int) -> None:
            page.wait_for_timeout(400)
            frames.append((_frame(page.screenshot(), step, text), ms))

        page.goto(url)
        page.wait_for_timeout(1200)
        snap("1", "Pick the opponent: a new roster or an established team", 2600)

        page.locator("#q").click()
        page.keyboard.type("cloud9 gc", delay=60)
        snap("1", "Or search any team or player by name", 2000)
        page.keyboard.press("Enter")
        page.locator('#maps button:has-text("Lotus")').click()
        page.wait_for_timeout(1500)
        page.evaluate("document.getElementById('report').scrollIntoView({block: 'start'})")
        page.mouse.wheel(0, -40)
        snap("2", "The report opens on what to expect: their habit, with its numbers", 3000)

        frame = page.frame_locator("#report")
        to_filters = """() => { const f = document.getElementById('report');
            const el = f.contentDocument.querySelector('.filters');
            window.scrollBy(0, f.getBoundingClientRect().top + el.getBoundingClientRect().top - 80); }"""  # below the sticky bar
        page.evaluate(to_filters)
        frame.locator('.spot[data-n="2"] .disc').hover(force=True)
        snap("2", "Coloured: their set-ups. Red tag: other teams rarely set it there", 3000)

        frame.locator('.list .row[data-n="2"]').hover()
        snap("3", "Every set-up comes with a counter idea for your team", 3000)

        frame.locator('.list .row[data-n="1"] details.vod summary').click()
        frame.locator('.grid > .list').first.evaluate(
            "l => { const d = l.querySelector('.row[data-n=\"1\"] details.vod');"
            " l.scrollTop += d.getBoundingClientRect().bottom - l.getBoundingClientRect().bottom + 50; }")
        page.evaluate(to_filters)
        snap("3", "Rounds to check on VOD: the games and round numbers", 3000)

        frame.locator('select[data-f="patch"]').select_option(index=1)
        page.evaluate(to_filters)
        snap("3", "Filter by player, agent, composition or patch: shares recount", 3000)

        op = frame.locator("h2", has_text="Operator")
        op.scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, 40)")
        snap("3", "Operator: who holds it, when the kills come, from which angles", 3200)

        page.evaluate("window.scrollTo(0, 0)")
        page.locator('#side button[data-side="attack"]').click()
        page.wait_for_timeout(1500)
        page.evaluate("document.getElementById('report').scrollIntoView({block: 'start'})")
        snap("3", "The same page for the attack side", 2400)

        page.evaluate("window.scrollTo(0, 0)")
        page.locator('#mode button[data-mode="self"]').click()
        page.wait_for_timeout(1500)
        page.locator(".picker").scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, 260)")
        snap("3", "Scout Cloud9: what opponents can read on us", 2800)

        page.goto(url.rstrip("/") + "/r/" + report)
        page.emulate_media(media="print")
        page.wait_for_timeout(1000)
        snap("3", "Print or save a two-page brief for the team", 3200)
        browser.close()
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765/")
    ap.add_argument("--report", default="team-3429-lotus.html", help="report shown printed (Cloud9 GC, Lotus)")
    a = ap.parse_args()
    frames = record(a.url, a.report)
    imgs = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f, _ in frames]
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:], duration=[ms for _, ms in frames], loop=0, optimize=True)
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB, {len(imgs)} frames")


if __name__ == "__main__":
    main()
