"""Checks that every figure, table and algorithm label of the report is referenced from the text.

    python report/scripts/check_refs.py

Handles comma-separated lists such as \\cref{fig:a,fig:b}.
"""
import glob
import re
from pathlib import Path

chap = Path(__file__).resolve().parents[1] / "chapters"
alltxt = "\n".join(Path(f).read_text(encoding="utf-8") for f in glob.glob(str(chap / "*.tex")))
labels = re.findall(r"\\label\{((?:fig|tab|alg|lst):[^}]+)\}", alltxt)
cited = set()
for group in re.findall(r"\\(?:[a-zA-Z]*ref|cref|Cref)\{([^}]+)\}", alltxt):
    cited.update(x.strip() for x in group.split(","))
missing = [lab for lab in labels if lab not in cited]
print(f"{len(labels)} figure/table/algorithm/listing labels; not referenced in the text: {missing or 'none'}")
print("figure environments:", len(re.findall(r"\\begin\{figure\}", alltxt)),
      "| table environments:", len(re.findall(r"\\begin\{table\}", alltxt)))
