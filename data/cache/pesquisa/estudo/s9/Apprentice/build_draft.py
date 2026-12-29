"""Splices the proofs into a copy of the frozen statement file, so every statement stays byte-identical."""
import re, sys
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here.parent / "enunciados" / "Apprentice.lean").read_text()
parts = (here / "proofs.txt").read_text()

# import needed for `StarOrderedRing ℝ`
src = src.replace("import Mathlib.Algebra.BigOperators.Fin\n",
                  "import Mathlib.Algebra.BigOperators.Fin\nimport Mathlib.Algebra.Order.Star.Real\n", 1)

for block in re.split(r"^#### ", parts, flags=re.M)[1:]:
    name, body = block.split("\n", 1)
    name = name.strip()
    aux, proof = body.split("---- proof\n")
    aux, proof = aux.strip("\n"), proof.strip("\n")
    i = src.index(f"theorem {name} ")
    j = src.index(":= by\n  sorry", i)
    assert "\ntheorem " not in src[i + 1:j], name
    # the doc comment (if any) belongs to the theorem: insert helpers before it
    k = src.rfind("\n\n", 0, i) + 2
    src = src[:k] + (aux + "\n\n" if aux else "") + src[k:j] + ":= by\n" + proof + src[j + len(":= by\n  sorry"):]

out = Path(sys.argv[1])
out.write_text(src)
print("written", out, "remaining sorry:", src.count("sorry"))
