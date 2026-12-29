"""Small demo script: intent classification, then one full router pass.

Run from the project root:  python3 demo_run.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from classifier.inference import classify_text
from router import CourseSupportRouter

QUERIES = [
    "When is project 2 due?",
    "How is the final exam graded?",
    "The submission portal returns a 500 error",
    "What are your office hours?",
]

print("=" * 70)
print("1. INTENT CLASSIFIER (PyTorch GRU, models/classifier.pt)")
print("=" * 70)
for q in QUERIES:
    r = classify_text(q)
    print(f"  {q:<48} -> {r['intent']:<10} confidence {r['confidence']:.4f}")

print()
print("=" * 70)
print("2. ROUTER: intent -> specialised agent -> answer")
print("=" * 70)
router = CourseSupportRouter()
for q in ["When is project 2 due?", "How is the final exam graded?", "The submission portal returns a 500 error"]:
    print()
    print(f"  Student: {q}")
    out = router.route_query(q)
    print(f"    intent      : {out.get('intent')}  (confidence {out.get('confidence'):.4f})")
    print(f"    agent       : {out.get('agent_name')}")
    print(f"    tool        : {out.get('tool_called')}  {out.get('tool_args')}")
    print(f"    provider    : {out.get('llm_provider')}")
    print(f"    answer      : {str(out.get('response')).replace(chr(10), ' ')[:200]}")
