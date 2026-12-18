"""Export the diagrams of the site's how-it-works page to docs/images/how-it-works/.

The diagrams are drawn by JavaScript in the site page
(YaroslavRy.github.io: projects/shadow-hand/how-it-works.html), so GitHub can't
show them from markdown. This renders the page in headless Chrome, takes each
finished <svg>, inlines the page's SVG styles and writes standalone files.

    cd <site repo> && python3 -m http.server 8765        # in another terminal
    python3 scripts/export_how_it_works_svgs.py --site <site repo>
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAMES = ["01-pipeline", "02-skeletons", "03-curl", "04-spread", "05-thumb",
         "06-signal-map", "06-mapping-curves", "07-physics"]
OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "how-it-works"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, required=True, help="site repo checkout")
    ap.add_argument("--url", default="http://localhost:8765/projects/shadow-hand/how-it-works.html")
    args = ap.parse_args()

    page = (args.site / "projects" / "shadow-hand" / "how-it-works.html").read_text()
    css = re.search(r"/\* svg text \*/(.*?)</style>", page, re.S).group(1)
    dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=3000",
                          "--dump-dom", args.url], capture_output=True, text=True, check=True).stdout
    svgs = re.findall(r'<svg viewBox="([^"]+)"[^>]*>(.*?)</svg>', dom, re.S)
    if len(svgs) != len(NAMES):
        raise SystemExit(f"expected {len(NAMES)} diagrams, found {len(svgs)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (vb, body) in zip(NAMES, svgs):
        w, h = vb.split()[2:]
        (OUT / f"{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="{w}" height="{h}">\n'
            f"<style>{css}</style>\n<rect width=\"100%\" height=\"100%\" fill=\"#241531\"/>\n"
            f"{body}\n</svg>\n")
    print(f"wrote {len(svgs)} diagrams -> {OUT}")


if __name__ == "__main__":
    main()
