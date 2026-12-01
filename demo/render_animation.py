"""Turn saved recordings (JSON) into playable HTML animations. No GPU or model needed.

    python demo/render_animation.py                      # re-render every recording
    python demo/render_animation.py demo/recordings/pens.json

To change how the animation looks, edit demo/animation_template.html and re-run this.
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "animation_template.html")
MARKER = "/*DATA*/null"


def render(json_path: str) -> str:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    with open(TEMPLATE, encoding="utf-8") as f:
        template = f.read()
    if MARKER not in template:
        raise ValueError(f"{TEMPLATE} is missing the {MARKER} marker")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out_path = os.path.splitext(json_path)[0] + ".html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(template.replace(MARKER, payload))
    return out_path


ORDER = ["capital", "frankenstein", "ocean", "pens"]


def render_all(json_paths) -> str | None:
    """One page that plays every recording, every setting, in a loop."""
    def key(p):
        name = os.path.splitext(os.path.basename(p))[0]
        return (ORDER.index(name) if name in ORDER else len(ORDER), name)
    paths = sorted((p for p in json_paths if not p.endswith("all.json")), key=key)
    if len(paths) < 2:
        return None
    data = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data.append(json.load(f))
    with open(TEMPLATE, encoding="utf-8") as f:
        template = f.read()
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out_path = os.path.join(os.path.dirname(paths[0]), "all.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(template.replace(MARKER, payload))
    return out_path


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "recordings", "*.json")))
    if not paths:
        print("no recordings found; run demo/record_animation.py first")
        return
    for p in paths:
        print("wrote", render(p))
    everything = render_all(sorted(glob.glob(os.path.join(HERE, "recordings", "*.json"))))
    if everything:
        print("wrote", everything, "(plays everything in a loop)")


if __name__ == "__main__":
    main()
