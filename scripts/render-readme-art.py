"""Render the README hero and editable Excalidraw diagrams using the project logo."""
from pathlib import Path
import json
import random
import xml.sax.saxutils as xml

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "docs/images/readme"
DIAGRAMS = ROOT / "docs/diagrams"
ART.mkdir(parents=True, exist_ok=True)
DIAGRAMS.mkdir(parents=True, exist_ok=True)

def font(name, size):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.truetype("DejaVuSans.ttf", size)

hero = Image.new("RGB", (1440, 480), "#17191c")
draw = ImageDraw.Draw(hero)
for x in range(0, 1440, 32):
    draw.line((x, 0, x - 240, 480), fill="#22252a", width=1)
logo = Image.open(ROOT / "frontend/public/confluence-logo.png").convert("RGBA")
logo.thumbnail((230, 230), Image.Resampling.LANCZOS)
hero.paste(logo, (112, 118), logo)
draw.text((392, 102), "CONFLUENCE", font=font("arialbd.ttf", 72), fill="#f7f3e9")
draw.text((396, 205), "A hands-on machine learning lab", font=font("arial.ttf", 37), fill="#e7c3ab")
draw.text((397, 287), "Explore models  /  Run experiments  /  Read research", font=font("arial.ttf", 25), fill="#b8b9bb")
hero.save(ART / "hero.png", optimize=True)

def render(name, title, boxes, links):
    rng = random.Random(42)
    elements = []
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 260" role="img">',
           f'<title>{xml.escape(title)}</title>',
           '<rect width="1120" height="260" rx="18" fill="#faf7f0"/>',
           f'<text x="36" y="48" font-family="Arial,sans-serif" font-size="25" font-weight="bold" fill="#282b2d">{xml.escape(title)}</text>']
    def element(kind, x, y, w, h, **extra):
        e = dict(id=f"e{len(elements)}", type=kind, x=x, y=y, width=w, height=h,
                 angle=0, strokeColor="#35383a", backgroundColor="transparent",
                 fillStyle="solid", strokeWidth=2, strokeStyle="solid", roughness=0,
                 opacity=100, groupIds=[], frameId=None, roundness=None,
                 seed=rng.randrange(1, 100000), version=1, versionNonce=rng.randrange(1, 100000),
                 isDeleted=False, boundElements=None, updated=1, link=None, locked=False)
        e.update(extra)
        elements.append(e)
        return e
    element("text", 36, 18, 800, 32, text=title, originalText=title, fontSize=25,
            fontFamily=2, textAlign="left", verticalAlign="top", containerId=None,
            autoResize=True, lineHeight=1.25)
    for a, b in links:
        ax, ay, aw, ah, *_ = boxes[a]
        bx, by, bw, bh, *_ = boxes[b]
        if by == ay:
            x1, y1, x2, y2 = ax+aw, ay+ah/2, bx, by+bh/2
        else:
            x1, y1, x2, y2 = ax+aw/2, ay+ah, bx+bw/2, by
        element("arrow", x1, y1, x2-x1, y2-y1, points=[[0,0],[x2-x1,y2-y1]],
                lastCommittedPoint=None, startBinding=None, endBinding=None,
                startArrowhead=None, endArrowhead="arrow", elbowed=False)
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="#555b60" stroke-width="2.5" fill="none"/>')
        if y1 == y2:
            svg.append(f'<path d="M{x2-9} {y2-5} L{x2} {y2} L{x2-9} {y2+5}" stroke="#555b60" stroke-width="2.5" fill="none"/>')
        else:
            svg.append(f'<path d="M{x2-5} {y2-9} L{x2} {y2} L{x2+5} {y2-9}" stroke="#555b60" stroke-width="2.5" fill="none"/>')
    for x,y,w,h,label,sub,color in boxes:
        element("rectangle", x,y,w,h, backgroundColor=color, roundness={"type":3})
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{color}" stroke="#35383a" stroke-width="2"/>')
        for dy, value, size, weight in [(17,label,19,"bold"),(46,sub,15,"normal")]:
            element("text", x+12,y+dy,w-24, size*1.25, text=value, originalText=value,
                    fontSize=size,fontFamily=2,textAlign="left",verticalAlign="top",
                    containerId=None,autoResize=True,lineHeight=1.25)
            svg.append(f'<text x="{x+12}" y="{y+dy+size}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="#282b2d">{xml.escape(value)}</text>')
    svg.append('</svg>')
    (DIAGRAMS / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")
    (DIAGRAMS / f"{name}.excalidraw").write_text(json.dumps({
        "type":"excalidraw","version":2,"source":"https://excalidraw.com",
        "elements":elements,"appState":{"viewBackgroundColor":"#faf7f0"},"files":{}
    }, indent=2), encoding="utf-8")

blue, green, peach, purple = "#c9dfeb", "#d5dfcb", "#f1ceba", "#ded6ef"
render("platform", "Platform overview", [
    (36,130,225,86,"Next.js interface","Labs and reading files",blue),
    (310,130,225,86,"Browser workers","Local computations",green),
    (584,130,225,86,"Guest workspace","Saved local runs",peach),
    (858,130,225,86,"Cloud API","Optional private sync",purple),
], [(0,1),(1,2),(2,3)])
render("learning-flow", "From question to investigation", [
    (36,130,240,86,"Choose a lab","Find a topic",blue),
    (310,130,240,86,"Adjust controls","Change one input",green),
    (584,130,240,86,"Inspect results","Compare with baseline",peach),
    (858,130,225,86,"Read the paper","Explore the method",purple),
], [(0,1),(1,2),(2,3)])
