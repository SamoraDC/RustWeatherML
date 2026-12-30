"""Render the project manuals and research record in US English.

Run from the repository root with markdown-it-py, Beautiful Soup, WeasyPrint
and the fonts used by the report. Only the documentation paths listed below
are read. No cache, model, notebook execution or network request is required.
"""
from html import escape
from pathlib import Path
import os
import re
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from weasyprint import HTML

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = ROOT / "research/2026-12-29"


def groups():
    overview = [ROOT / "README.md", ROOT / "research/README.md"]
    overview.extend(STUDY / f"{name}.md" for name in (
        "RESULTADOS", "VALOR_DO_SINAL", "informacao", "confianca",
        "aviso-escala", "encerramento", "LITERATURA", "REPRODUCAO"))
    manuals = [HERE / "metodologia/README.md", *sorted(ROOT.glob("crates/*/README.md")),
               ROOT / "formal/README.md"]
    early = [HERE / "dashboard/README.md", *sorted(HERE.glob("plans/*.md"))]
    dated = set(STUDY.glob("*.md")).difference(overview)
    def order(path):
        header = path.read_text().splitlines()[0]
        match = re.search(r"\b(\d{2})([a-z]?(?:\.\d+)?)\b", header)
        if not match:
            raise ValueError(f"Missing amendment number in {path}")
        return int(match[1]), match[2], path.stem
    trials = sorted(dated, key=order)
    return [
        ("Study findings and reproduction", overview),
        ("Methods, libraries and formal verification", manuals),
        ("Original design and dashboard", early),
        ("Trial design and validation", [p for p in trials if order(p)[0] < 51]),
        ("Distribution learning and independent checks", [p for p in trials if order(p)[0] == 51]),
    ]


def chapter(path, anchors):
    source = path.read_text()
    if path.name == "README.md" and path.parent == ROOT:
        # Expand interactive disclosures for a static reading copy.
        source = re.sub(r"</?details>", "", source)
        source = re.sub(r"<summary><b>(.*?)</b></summary>", r"### \1", source)
        source = source.replace("Wed 23 Dec 2026", "Wednesday, December 23, 2026")
        source = source.replace("15 Apr to 22 Dec 2026", "April 15 through December 22, 2026")
        source = re.sub(r"[\U0001F1E6-\U0001F1FF]{2}|[📈📉]", "", source)
        for glyph, word in {"☀": "Sun", "⛅": "Partly cloudy", "☁": "Clouds",
                            "🌧": "Rain", "⛈": "Storm", "❄": "Snow",
                            "🌤": "", "🌨": "Snow", "🌫": "Fog"}.items():
            source = source.replace(glyph, word)
        source = source.replace("\ufe0f", "").replace("Storm Storm", "Storm").replace("Rain Rain", "Rain")
    rendered = MarkdownIt("commonmark", {"html": True}).enable("table").render(source)
    content = BeautifulSoup(rendered, "html.parser")
    heading = content.find(["h1", "h2"])
    heading.name = "h1"
    title = heading.get_text(strip=True)
    label = re.sub(r"\s*[·—]\s*2026-12-29 UTC[. ·]+", " · ", title)
    label = label.replace("Amendment ", "")
    if path.stem == "parallel-fit":
        label = "51 · Parallel fitting log"
    elif path.stem == "missing-count":
        label = "51q.1 · Clarification of the count"
    for link in content.select("a[href]"):
        url = urlsplit(link["href"])
        if url.scheme in {"http", "https", "mailto"}:
            continue
        local = (path.parent / unquote(url.path)).resolve() if url.path else path
        if local in anchors:
            link["href"] = "#" + anchors[local]
        else:
            # Local source links have no portable URL in a standalone PDF.
            link.unwrap()
    for img in content.find_all("img"):
        asset = (path.parent / img["src"]).resolve()
        if not asset.is_relative_to(ROOT / "assets") or asset.suffix != ".svg":
            raise ValueError(f"Unexpected image path in {path}")
        img["src"] = asset.as_uri()
    return label, str(content)


def build():
    sections = groups()
    paths = [p for _, batch in sections for p in batch]
    anchors = {p: f"doc{i}" for i, p in enumerate(paths, 1)}
    if len(anchors) != len(paths) or not set(STUDY.glob("*.md")) <= set(anchors):
        raise ValueError("Missing or repeated document")
    chapters, toc = [], []
    for name, batch in sections:
        links = []
        for path in batch:
            anchor = anchors[path]
            label, text = chapter(path, anchors)
            links.append(f'<a href="#{anchor}">{escape(label)}</a>')
            chapters.append(f'<section id="{anchor}" data-source="{path.relative_to(ROOT)}"><div class="rubric">'
                            f'{path.relative_to(ROOT)}</div>{text}</section>')
        toc.append(f'<h2>{name}</h2>' + "".join(links))
    style = (STUDY / "relatorio.css").read_text() + (HERE / "handbook.css").read_text()
    nav = "".join(f'<nav class="contents"><h1>{title}</h1>{"".join(items)}</nav>'
                  for title, items in (("Contents", toc[:4]), ("Contents continued", toc[4:])))
    document = f"""<!doctype html><html lang="en-US"><head>
      <meta charset="utf-8"><title>RustWeatherML · Technical handbook</title>
      <style>{style}</style></head><body>
      <header class="cover" data-running="RustWeatherML · Technical handbook · December 29, 2026">
      <div class="series">RustWeatherML · Technical handbook</div>
      <h1>Forecasting methods and<br> the research record</h1></header>
      {nav}{"".join(chapters)}</body></html>"""
    result = HTML(string=document).render()
    targets = {a for page in result.pages for a in page.anchors}
    if not set(anchors.values()) <= targets:
        raise ValueError("Missing chapter anchor")
    result.write_pdf(HERE / "RustWeatherML-Handbook.pdf")
    print(f"{len(anchors)} documents, {len(result.pages)} pages")


if __name__ == "__main__":
    # Pin font subset timestamps to the edition date for reproducible builds.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798502400")
    build()
