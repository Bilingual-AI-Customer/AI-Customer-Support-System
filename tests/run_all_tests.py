"""Run: python run_all_tests.py  -> runs every test file, prints ONE summary table + the details of every failure."""
import subprocess, sys, re, os

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

TESTS = [
    ("Retrieval + abstention", "tests.test_rag"),
    ("Edge cases", "tests.test_rag_edge_cases"),
    ("Answer quality", "tests.test_answer_quality"),
    ("Answer quality (extended)", "tests.test_answer_quality_extended"),
    ("Hallucination / grounding", "tests.test_hallucination_grounding"),
]

env = dict(os.environ)
env.setdefault("RAG_MIN_INTERVAL", "4")   # be gentle with the free Gemini quota (seconds between calls)
NOISE = ("Loading weights", "Warning:", "====", "----")


def failures(lines):
    """Pick the lines that explain each failed test."""
    out = []
    for i, l in enumerate(lines):
        if l.startswith("FAIL:"):                       # hallucination: details follow the FAIL line
            out.append(lines[i:i + 9])
        elif l.startswith("FAIL"):                      # test_rag: one line per question (+ the answer line if any)
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            out.append([l, nxt] if "answered by" in nxt else [l])
        elif "Result: FAIL" in l:                       # others: from the nearest TEST header to the next one
            j = i
            while j > 0 and not lines[j].strip().startswith("TEST"):
                j -= 1
            k = i + 1
            while k < len(lines) and not lines[k].strip().startswith(("TEST", "====")):
                k += 1
            out.append(lines[j:min(k, j + 14)])
    return [[x for x in block if x.strip() and not x.strip().startswith(NOISE)] for block in out]


print(f"{'Test suite':32s} result")
print("-" * 60)
details = []

for name, module in TESTS:
    out = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", module],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )
    lines = out.stdout.splitlines()
    summary = [l.strip() for l in lines if re.search(r"\d+/\d+", l) and not l.startswith(("PASS", "FAIL"))]
    if out.returncode != 0 and not summary:
        summary = ["ERROR: " + (out.stderr.strip().splitlines() or ["unknown"])[-1]]
    for i, l in enumerate(summary or ["no summary found"]):
        print(f"{name if i == 0 else '':32s} {l}")
    for block in failures(lines):
        details.append((name, block))