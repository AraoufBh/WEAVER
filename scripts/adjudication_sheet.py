"""Private sheet for the author: the Magentic-One runs on which the two annotation teams mark different calls. It quotes logs, so it is never published.
Usage: python adjudication_sheet.py <data folder> <output.xlsx>"""
import glob, json, os, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT)
from weaver import corpus as C
root, out = sys.argv[1:]; runs = C.load(root, C.CORPORA["main"], os.path.join(ROOT, "data", "private")); G = {g["trajectory_id"]: g for g in json.load(open(f"{root}/AgentRx/data/ground_truth/magentic_one_ground_truth.json"))}
logs = {json.load(open(f))["question_ID"]: (os.path.basename(f), json.load(open(f))) for f in glob.glob(f"{root}/Agents_Failure_Attribution/Who&When/Hand-Crafted/*.json")}
clean = lambda s, n: "".join(ch for ch in " ".join(str(s).split()) if ch.isprintable())[:n]
rows = []
for r in runs:
    if r["err2"] is None or r["err"] == r["err2"]: continue
    f, j = logs[r["id"]]; H = j["history"]; g = G[r["id"]]; x = next(x for x in g["failures"] if str(x["failure_id"]) == str(g["root_cause"]["failure_id"])); a, b = int(j["mistake_step"]), int(x["step_number"]) - 1; last = next((h["content"] for h in reversed(H) if "FINAL ANSWER" in h["content"]), H[-1]["content"])
    rows.append([f, clean(j["question"], 900), clean(j.get("ground_truth") or j.get("groundtruth") or "", 300), clean(last.split("FINAL ANSWER")[-1].lstrip(": ").split("SCENARIO")[0], 200), len(H), a, j["mistake_agent"], clean(j["mistake_reason"], 900), clean(H[a]["content"], 700), b, x["failed_agent"], clean(g["root_cause"].get("reason_for_root_cause") or x["step_reason"], 900), clean(H[b]["content"], 700)])
rows.sort(key=lambda z: int(z[0].split(".")[0]))
W = Workbook(); g = W.active; g.title = "Guide"; s = W.create_sheet("Runs"); arial = lambda **k: Font(name="Arial", size=k.pop("size", 10), **k); thin = Side(style="thin", color="C9CED6"); box = Border(left=thin, right=thin, top=thin, bottom=thin); head = PatternFill("solid", fgColor="0F766E"); fill = PatternFill("solid", fgColor="FFF7CC"); wrap = Alignment(wrap_text=True, vertical="top")
g.column_dimensions["A"].width = 30; g.column_dimensions["B"].width = 105
lines = [("Which call decided the failure?", None), ("What this is", f"{len(rows)} failed runs of Magentic-One on which two annotation teams marked different records. Your choice would be a third opinion. The article does not wait for it."), ("Private", "The sheet quotes logs and benchmark tasks. Do not publish it and do not put it in the repository."),
         ("First team (Who&When)", "Marks the decisive error: the earliest mistake whose correction would have turned the failure into a success."), ("Second team (AgentRx)", "Marks the first failure from which the run did not recover."), ("Record numbers", "Counted from 0, as in the field \"history\" of the JSON file. The numbers of AgentRx, which counts from 1, are already shifted."), ("Where to read a run", "Agents_Failure_Attribution/Who&When/Hand-Crafted/, file name in column B of the sheet \"Runs\"."),
         ("What to fill in", "Only the yellow cells of the sheet \"Runs\": your choice (first team, second team, other, no decisive error), the record number if you chose \"other\", your confidence from 1 (guess) to 3 (sure), and a comment if useful."), ("Left out on purpose", "The energy shares of the two proposals and the estimate of WEAVER are not shown, so that they cannot influence your choice."),
         ("Example of a filled row", "other | 17 | 2 | The plan already ruled out the right source, both teams mark a later symptom.")]
for i, (a, b) in enumerate(lines, 1):
    g.cell(i, 1, a).font = arial(bold=True, size=14 if i == 1 else 10); g.cell(i, 1).alignment = wrap
    if b: g.cell(i, 2, b).font = arial(); g.cell(i, 2).alignment = wrap
n0 = len(lines) + 2; last = 3 + len(rows)
for k, (a, b) in enumerate([("Progress", None), ("Runs filled in", f"=COUNTA(Runs!O4:O{last})"), ("Runs in total", f"=COUNTA(Runs!B4:B{last})"), ("Choice: first team", f'=COUNTIF(Runs!O4:O{last},"first team")'), ("Choice: second team", f'=COUNTIF(Runs!O4:O{last},"second team")'), ("Choice: other", f'=COUNTIF(Runs!O4:O{last},"other")'), ("Choice: no decisive error", f'=COUNTIF(Runs!O4:O{last},"no decisive error")')]):
    g.cell(n0 + k, 1, a).font = arial(bold=k == 0)
    if b: g.cell(n0 + k, 2, b).font = arial(); g.cell(n0 + k, 2).alignment = Alignment(horizontal="left")
H = ["No.", "File", "Task", "Reference answer", "Answer given", "Records", "Record", "Agent", "Reason", "Start of the record", "Record", "Agent", "Reason", "Start of the record", "Your choice", "Other record", "Confidence (1 to 3)", "Comment"]; widths = [5, 9, 42, 20, 20, 9, 9, 16, 42, 48, 9, 16, 42, 48, 18, 11, 13, 40]
s["A1"] = "Runs on which the two teams disagree"; s["A1"].font = arial(bold=True, size=14)
for a, b, t in ((7, 10, "First team (Who&When)"), (11, 14, "Second team (AgentRx)"), (15, 18, "To fill in")): s.merge_cells(start_row=2, start_column=a, end_row=2, end_column=b); c = s.cell(2, a, t); c.font = arial(bold=True); c.alignment = Alignment(horizontal="center")
for k, (t, w) in enumerate(zip(H, widths), 1): c = s.cell(3, k, t); c.font = arial(bold=True, color="FFFFFF"); c.fill = head; c.alignment = Alignment(wrap_text=True, vertical="center"); c.border = box; s.column_dimensions[get_column_letter(k)].width = w
for i, r in enumerate(rows):
    for k, v in enumerate([i + 1] + r, 1):
        c = s.cell(4 + i, k); c.value = v; c.font = arial(); c.alignment = wrap; c.border = box
        if isinstance(v, str): c.data_type = "s"                           # quoted log text is never read as a formula
    for k in range(15, 19): c = s.cell(4 + i, k); c.fill = fill; c.border = box; c.alignment = wrap; c.font = arial()
    s.row_dimensions[4 + i].height = 190
v = DataValidation(type="list", formula1='"first team,second team,other,no decisive error"', allow_blank=True); v.add(f"O4:O{last}"); s.add_data_validation(v); v = DataValidation(type="whole", operator="between", formula1="1", formula2="3", allow_blank=True); v.add(f"Q4:Q{last}"); s.add_data_validation(v)
s.freeze_panes = "D4"; s.sheet_view.zoomScale = 90; s.page_setup.orientation = "landscape"; s.page_setup.fitToWidth = 1; s.page_setup.fitToHeight = 0; s.sheet_properties.pageSetUpPr.fitToPage = True; s.print_title_rows = "2:3"; W.save(out); print(len(rows), "runs")
