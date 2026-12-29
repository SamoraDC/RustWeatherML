"""Build the US English edition from local Markdown and vector figures."""
from html import escape
from pathlib import Path
import os
import re
import subprocess

import markdown
from weasyprint import HTML

HERE = Path(__file__).resolve().parent
THEME = HERE.parents[1] / "research/2026-12-29/relatorio.css"


def build():
    source = (HERE / "guide.md").read_text()
    intro, *chunks = re.split(r"<!-- page (\d+) -->", source)
    pages = dict(zip(map(int, chunks[::2]), chunks[1::2], strict=True))
    if list(pages) != list(range(4, 64)):
        raise ValueError("Missing or reordered source pages")
    chapters, contents = [], [[], []]
    title, blurb = intro.strip().split("\n\n", 1)
    title = escape(title.removeprefix("# "))
    cover = title.replace("behind winning", "behind<br> winning")
    for number, page in pages.items():
        if number >= 60:
            page = page.replace("\n<https://", "  \n<https://")
        body = markdown.markdown(page, extensions=["tables", "fenced_code", "sane_lists"])
        if number == 56:
            body = body.replace("<li>[ ] ", "<li>☐ ")
        if number == 4:
            body = body.replace("</h1>", "</h1>" + markdown.markdown(blurb), 1)
        # These two data tables in the source are accessible text versions of
        # the charts directly below them. Show each data set once in print.
        if number in (28, 31):
            body = re.sub(r"<table>.*?</table>\s*(?=<p><img)", "", body, flags=re.S)
        for j, (level, label) in enumerate(re.findall(r"<h([12])>(.*?)</h\1>", body)):
            anchor = f"s{number}-{j}"
            body = body.replace(f"<h{level}>", f'<h{level} id="{anchor}">', 1)
            contents[int(number >= 35)].append(
                f'<a class="level{level}" href="#{anchor}">{label}</a>')
        body = re.sub(r"<p>(<strong>Figure .*?</strong>.*?)</p>",
                      r'<p class="caption">\1</p>', body)
        if number >= 60:
            body = re.sub(r"<p><strong>\[(\d+)\]", r'<p id="ref\1"><strong>[\1]', body)
        else:
            body = re.sub(r"\[(\d{1,2}(?:,\s?\d{1,2})*)\]",
                          lambda m: "[" + ", ".join(
                              f'<a href="#ref{x.strip()}">{x.strip()}</a>'
                              for x in m[1].split(",")) + "]", body)
            body = re.sub(r"<strong>([MRLP])</strong>", r'<sup class="badge">\1</sup>', body)
        cls = "refs" if number >= 60 else "chapter"
        chapters.append(f'<section id="page{number}" class="{cls}">{body}</section>')
    nav = "".join('<nav class="contents"><h1>' + heading + '</h1>' + "".join(entries) + "</nav>"
                  for heading, entries in zip(("Contents", "Contents continued"), contents))
    styles = THEME.read_text() + (HERE / "guide.css").read_text()
    document = f"""<!doctype html><html lang="en-US"><head><meta charset="utf-8">
      <title>{title}</title><style>{styles}</style></head><body>
      <header class="cover" data-running="{title} · Second edition · December 2026">
      <div class="series">Machine learning · Second edition</div>
      <h1>{cover}</h1></header>{nav}{"".join(chapters)}</body></html>"""
    result = HTML(string=document, base_url=HERE.as_uri() + "/").render()
    for i, page in enumerate(result.pages, 1):
        if i >= 4 and f"page{i}" not in page.anchors:
            raise ValueError(f"Check typesetting at page {i}, PDF has {len(result.pages)} pages")
    if len(result.pages) != 63:
        raise ValueError("Expected a 63-page guide")
    pdf = HERE / "The System Behind Winning Models.pdf"
    result.write_pdf(pdf)
    text = subprocess.check_output(["pdftotext", "-layout", pdf, "-"]).decode("utf-8")
    (HERE / "guide.txt").write_text(re.sub(r"[ \t]+\n", "\n", text).rstrip() + "\n")


if __name__ == "__main__":
    # Pin font subset timestamps to the edition date for reproducible builds.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798502400")
    build()
