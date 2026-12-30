"""Builds Draft.lean from the frozen original: inserts auxiliary lemmas and replaces each `sorry` by a proof."""
import pathlib, re, sys
here = pathlib.Path(__file__).resolve().parent
src = (here.parent / "enunciados2" / "Exact.lean").read_text()
blocks = re.split(r"^=== (.+) ===\n", (here / "proofs.txt").read_text(), flags=re.M)[1:]
for name, body in zip(blocks[::2], blocks[1::2]):
    kind, key = name.split(" ", 1)
    if kind == "before":        # text placed right before the doc comment (or the statement) that starts with `key`
        assert src.count(key) == 1, (key, src.count(key))
        src = src.replace(key, body.rstrip("\n") + "\n\n" + key)
    elif kind == "proof":       # replaces the single sorry of theorem `key`
        at = src.index("theorem " + key)
        s = src.index("  sorry\n", at)
        assert "theorem " not in src[at + 8:s], key
        src = src[:s] + body.rstrip("\n") + "\n" + src[s + len("  sorry\n"):]
    else:
        sys.exit("unknown block " + name)
(here / "Draft.lean").write_text(src)
