"""Build a private offline viewer of C1 model predictions on the original RGB."""
import argparse
from html import escape
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.perception.sem53_astra import PLAN_HASH, verify


def build(plan, images, api, out):
    rows = json.loads(verify(plan.read_bytes(),PLAN_HASH))["queries"]
    out.mkdir(parents=True,exist_ok=False)
    sections = []
    for row in rows:
        key = row["id"]
        image = images / (row["image_sha256"]+".png")
        verify(image.read_bytes(),row["image_sha256"])
        panels = []
        for arm in ("point","box"):
            result = json.loads((api / f"{arm}-{key}.json").read_bytes())
            if (result["image_sha256"], result["id"], result["query"]) != (row["image_sha256"],key,row["query"]):
                raise ValueError("prediction panel binding mismatch")
            with Image.open(image) as opened:
                im = opened.convert("RGB")
            draw = ImageDraw.Draw(im)
            parsed = result.get("parsed",{})
            for i, obj in enumerate(parsed.get("instances",[]),1):
                x,y,*end = obj["coordinates"]
                if arm=="point":
                    draw.ellipse((x-5,y-5,x+5,y+5),outline="black",width=4)
                    draw.ellipse((x-5,y-5,x+5,y+5),outline="cyan",width=2)
                else:
                    draw.rectangle((x,y,end[0]-1,end[1]-1),outline="cyan",width=3)
                draw.text((x+5,y),str(i),fill="white",stroke_width=2,stroke_fill="black")
            name = f"{key}-{arm}.png"
            im.save(out/name)
            status = escape(parsed.get("status",result["status"]))
            panels.append(f'<figure><img src="{name}" alt="{arm}"><figcaption>{arm} · {status}</figcaption></figure>')
        sections.append(f'<section><h2>{key} · {escape(row["query"])}</h2><div>{"".join(panels)}</div></section>')
    (out/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>C1 · Astra</title>'
        '<style>body{font:16px system-ui;max-width:1500px;margin:2rem auto}div{display:flex;gap:1rem}'
        'figure{margin:0;flex:1}img{width:100%}section{margin-bottom:2rem}</style>'
        '<h1>C1 · Astra 原图定位</h1><p>两列来自各自独立的 API 请求。编号仅在各自图内有效。</p>'+''.join(sections))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","images","api","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.plan,a.images,a.api,a.output)
