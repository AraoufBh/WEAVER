"""Shorter view of a drawn run for the blind reading: boilerplate removed, order and wording of the rest unchanged."""
import re, sys
def view(t):
    head, _, x = t.partition(": ")
    if "Updated Ledger" in x[:20]:
        g = lambda p, d="": (re.search(p, x) or [d, d])[1]
        f = [g(k + r":.*?answer: (true|false)", "?")[0] for k in ("is_request_satisfied", "is_in_loop", "is_progress_being_made")]
        return f"{head}: LEDGER done={f[0]} loop={f[1]} progress={f[2]} | {g(r'is_request_satisfied: reason: (.*?), answer:')} | next {g(r'next_speaker: reason: .*?answer: (.*?), instruction')}: {g(r'instruction_or_question: reason: .*?answer: (.*)$') or x[-250:]}"
    x = re.sub(r"To answer this request we have assembled the following team:.*?(?=Here is an initial fact sheet|$)", "", x); x = re.sub(r"The following metadata was extracted from the webpage: \{.*?(?=Automatic OCR|$)", "", x)
    x = re.sub(r"\]\(https?://([^/)]*)[^)]*\)", r"](\1)", x); x = re.sub(r"Here is a screenshot of |The viewport shows \d+% of the webpage, and is positioned |Automatic OCR of the page screenshot has detected the following text:|into '0 characters out of 2000'", "", x); return f"{head}: {x}"
for f in sys.argv[1:]:
    for l in open(f).read().split("\n"): print(l if l.startswith("===") else view(l))
    print()
