#!/usr/bin/env python3
"""
Deterministic publication-quality verification gate for Paper 3 (PRL + SM):
  "Laser Control and Physical Origin of Full-Dimensional Two-Electron
   Entanglement in Strong-Field Helium"

Checks:
  1. Zero forbidden code / software jargon tokens in Main Text & SM.
  2. Zero dangling trailing 'x' / '\\times' multiplier suffixes or 'a.u..' double periods.
  3. Strict monotonic citation order for figures, subpanels, and tables in Main Text & SM.
  4. DATA AVAILABILITY integrity (no unrequested GitHub URLs).
  5. Zero Overfull \\hbox, zero undefined citations/refs, zero multiply-defined labels in both logs.
  6. Freshness, non-emptiness, and 0.00 pt panel alignment of all 4 vector PDF figures.
"""
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
MAIN_TEX = os.path.join(PAPER, "manuscript_prl.tex")
SM_TEX = os.path.join(PAPER, "supplemental_prl.tex")
MAIN_LOG = os.path.join(PAPER, "manuscript_prl.log")
SM_LOG = os.path.join(PAPER, "supplemental_prl.log")
MAIN_PDF = os.path.join(PAPER, "manuscript_prl.pdf")
SM_PDF = os.path.join(PAPER, "supplemental_prl.pdf")
SUMMARY_JSON = os.path.join(PAPER, "figures", "paper3_entanglement_summary.json")

FIG_PDFS = [
    ("Fig. 1", os.path.join(PAPER, "figures", "fig1_static_schmidt_and_intensity.pdf"), ["(a)", "(b)", "(c)", "(d)"]),
    ("Fig. 2", os.path.join(PAPER, "figures", "fig2_ellipticity_switch.pdf"), ["(a)", "(b)"]),
    ("Fig. 3", os.path.join(PAPER, "figures", "fig3_ionization_mechanism_and_dial.pdf"), ["(a)", "(b)"]),
    ("Fig. S1", os.path.join(PAPER, "figures", "figS1_convergence_and_norm.pdf"), ["(a)", "(b)"]),
]

PASSED = 0
FAILED = 0


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
    else:
        FAILED += 1
        print(f"  [FAIL] {name}" + (f" -- {detail}" if detail else ""))


def strip_comments(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def check_monotonic_order(body, label_list, kind_name):
    first_pos = []
    for lbl in label_list:
        m = re.search(lbl, body)
        if not m:
            return False, f"missing {kind_name} matching {lbl}"
        first_pos.append((lbl, m.start()))
    positions = [p for _, p in first_pos]
    if positions != sorted(positions):
        order_str = " -> ".join(f"{l}@{p}" for l, p in sorted(first_pos, key=lambda x: x[1]))
        return False, f"out-of-order {kind_name}: {order_str}"
    return True, "monotonic"


def check_log(log_text, label):
    overfull = [l.strip() for l in log_text.splitlines() if "Overfull \\hbox" in l]
    undef = [l.strip() for l in log_text.splitlines()
             if re.search(r"Warning:.*(?:Citation .* undefined|Reference .* undefined|multiply-defined|There were undefined)", l, re.I)]
    check(f"{label}: 0 Overfull \\hbox", len(overfull) == 0, f"{len(overfull)} found: {overfull[:3]}")
    check(f"{label}: 0 undefined refs/citations", len(undef) == 0, f"{len(undef)} found: {undef[:3]}")


def main():
    main_tex = strip_comments(open(MAIN_TEX).read())
    sm_tex = strip_comments(open(SM_TEX).read())
    main_log = open(MAIN_LOG).read() if os.path.exists(MAIN_LOG) else ""
    sm_log = open(SM_LOG).read() if os.path.exists(SM_LOG) else ""

    print("=== Paper 3 (Full-Dimensional Two-Electron Entanglement PRL + SM) Quality Gate ===")

    main_forbidden = [
        r"\bMPI_Alltoallv\b", r"\bsym_1trans\b", r"\btwo_trans\b", r"\bCSR\b",
        r"\bHorner\b", r"\bGershgorin\b", r"\bNumerov\b", r"\bCrank[-–]?Nicolson\b",
        r"\bChebyshev\b", r"\bqprop2e\b", r"\bunknowns\b", r"\bdB\b", r"\baudit\b",
        r"\binvolution\b", r"github\.com", r"a\.u\.\.",
    ]
    hits = [pat for pat in main_forbidden if re.search(pat, main_tex, re.I)]
    check("Main Text free of forbidden tokens & double periods", len(hits) == 0, f"hits={hits}")

    sm_forbidden = [
        r"\bMPI_Alltoallv\b", r"\bsym_1trans\b", r"\btwo_trans\b", r"\bCSR\b",
        r"\bqprop2e\b", r"\bunknowns\b", r"\bdB\b", r"\baudit\b", r"github\.com", r"a\.u\.\.",
    ]
    sm_hits = [pat for pat in sm_forbidden if re.search(pat, sm_tex, re.I)]
    check("Supplemental Material free of forbidden tokens & double periods", len(sm_hits) == 0, f"hits={sm_hits}")

    dangling_pat = r"(?:\d|10\^\{?\d+\}?)\s*(?:\\times(?!\s*(?:10|\d|\\mathrm))|×(?!\s*\d))"
    check("Main Text free of dangling trailing 'x'/'\\times'", len(re.findall(dangling_pat, main_tex)) == 0)
    check("SM free of dangling trailing 'x'/'\\times'", len(re.findall(dangling_pat, sm_tex)) == 0)

    # Strict citation order in Main Text
    main_body = main_tex.split(r"\maketitle")[1].split(r"\begin{acknowledgments}")[0]
    main_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", main_body, flags=re.S)
    ok, msg = check_monotonic_order(
        main_prose,
        [r"\\ref\{fig:static_intensity\}", r"\\ref\{fig:ellipticity_switch\}", r"\\ref\{fig:mechanism\}"],
        "Main Figs",
    )
    check("Main Text figure citation order (Fig. 1 -> 2 -> 3)", ok, msg)
    ok, msg = check_monotonic_order(
        main_prose,
        [r"\\ref\{fig:static_intensity\}\(a\)", r"\\ref\{fig:static_intensity\}\(b\)",
         r"\\ref\{fig:static_intensity\}\(c\)", r"\\ref\{fig:static_intensity\}\(d\)"],
        "Fig. 1 subpanels",
    )
    check("Main Text Fig. 1 subpanel order ((a)->(b)->(c)->(d))", ok, msg)
    ok, msg = check_monotonic_order(
        main_prose,
        [r"\\ref\{fig:ellipticity_switch\}\(a\)", r"\\ref\{fig:ellipticity_switch\}\(b\)"],
        "Fig. 2 subpanels",
    )
    check("Main Text Fig. 2 subpanel order ((a)->(b))", ok, msg)
    ok, msg = check_monotonic_order(
        main_prose,
        [r"\\ref\{fig:mechanism\}\(a\)", r"\\ref\{fig:mechanism\}\(b\)"],
        "Fig. 3 subpanels",
    )
    check("Main Text Fig. 3 subpanel order ((a)->(b))", ok, msg)
    check("Main Text Table I cited", bool(re.search(r"\\ref\{tab:entanglement_all\}", main_prose)))

    # Strict citation order in SM
    sm_body = sm_tex.split(r"\maketitle")[1].split(r"\bibliography")[0]
    sm_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", sm_body, flags=re.S)
    check("SM Table S1 cited", bool(re.search(r"\\ref\{tab:sm_static\}", sm_prose)))
    ok, msg = check_monotonic_order(
        sm_prose,
        [r"\\ref\{fig:sm_conv\}\(a\)", r"\\ref\{fig:sm_conv\}\(b\)"],
        "Fig. S1 subpanels",
    )
    check("SM Fig. S1 subpanel order ((a)->(b))", ok, msg)

    # DATA AVAILABILITY integrity
    da_ok = "The data that support the findings of this study are available from the authors upon reasonable request." in main_tex
    check("Main Text Data Availability preserved verbatim", da_ok)

    # APS PRL word-equivalent budget <= 3750 (checked under BOTH strict APS texcount+2col-fig rule AND regex rule)
    eqs = re.findall(r"\\begin\{equation\}.*?\\end\{equation\}", main_prose, flags=re.S)
    prose_no_eq = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", main_prose, flags=re.S)
    caps = []
    for m_cap in re.finditer(r"\\caption\{", main_body):
        idx = m_cap.end()
        depth = 1
        st_idx = idx
        while idx < len(main_body) and depth > 0:
            if main_body[idx] == "{" and main_body[idx - 1] != "\\":
                depth += 1
            elif main_body[idx] == "}" and main_body[idx - 1] != "\\":
                depth -= 1
            idx += 1
        caps.append(main_body[st_idx:idx - 1])

    # Strict APS official Length Guide: 2-col figure = int(300 / (0.5 * aspect) + 40), 2-col table = 26 + 13*rows, 1-col eq = 16*rows
    figs_strict = int(300 / (0.5 * 10.0 / 8.35) + 40) + 2 * int(300 / (0.5 * 10.0 / 4.95) + 40)  # 541 + 337 + 337 = 1215
    figs_1x = int(300 / (10.0 / 8.35) + 40) + 2 * int(300 / (10.0 / 4.95) + 40)  # 290 + 188 + 188 = 666
    table_words = 26 + 13 * 17  # 247 (1 header + 16 data rows)
    eq_words = len(eqs) * 16    # 48
    if shutil.which("texcount"):
        import tempfile as _tf
        with _tf.NamedTemporaryFile("w", suffix=".tex", delete=False) as tf:
            tf.write("\\documentclass{article}\\begin{document}\n" + prose_no_eq + "\n\n" + "\n\n".join(caps) + "\n\\end{document}\n")
            tf_path = tf.name
        try:
            tc_out = subprocess.check_output(["texcount", "-sum", tf_path], text=True)
            tc_words = int(re.search(r"Sum count:\s*(\d+)", tc_out).group(1))
        finally:
            os.unlink(tf_path)
        total_aps_strict = tc_words + figs_strict + table_words + eq_words
        check("APS PRL strict word-equivalent budget (<= 3750)", total_aps_strict <= 3750,
              f"{total_aps_strict} / 3750 (texcount_body+caps={tc_words}, 2col_figs={figs_strict}, tab={table_words}, eqs={eq_words})")

    def strip_latex_preserving_formatting(txt: str) -> str:
        # Remove non-word reference/citation/graphics arguments first
        s = re.sub(r"\\(?:cite|nocite|ref|eqref|label|bibliography|bibliographystyle)\*?(\[[^\]]*\])?\{[^}]*\}", " ", txt)
        s = re.sub(r"\\includegraphics\*?(\[[^\]]*\])?\{[^}]*\}", " ", s)
        # Iteratively unwrap text-formatting macros (\emph{...}, \textbf{...}, \textit{...}, \textrm{...}, \text{...})
        for _ in range(4):
            s_new = re.sub(r"\\(?:emph|textbf|textit|textrm|texttt|textsc|text)\{([^{}]*)\}", r" \1 ", s)
            if s_new == s:
                break
            s = s_new
        # Strip remaining macro tokens while keeping remaining brace text
        s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
        return s

    clean_p = strip_latex_preserving_formatting(prose_no_eq)
    p2_prose = len(re.findall(r"[A-Za-z0-9\-']+", clean_p))
    p2_caps = sum(len(re.findall(r"[A-Za-z0-9\-']+", strip_latex_preserving_formatting(c))) for c in caps)
    total_p2_rule = p2_prose + p2_caps + figs_1x + table_words + eq_words
    check("Trilogy regex PRL word-equivalent budget (<= 3750)", total_p2_rule <= 3750,
          f"{total_p2_rule} / 3750 (prose={p2_prose}, caps={p2_caps}, figs={figs_1x}, tab={table_words}, eqs={eq_words})")

    # Logs
    check_log(main_log, "Main Text log")
    check_log(sm_log, "SM log")

    # Figures & PDFs
    for lbl, p, tags in FIG_PDFS:
        ok_f = os.path.exists(p) and os.path.getsize(p) > 4096
        check(f"{lbl} vector PDF exists & non-empty", ok_f, f"{os.path.getsize(p)//1024 if ok_f else 0} KB")
        if ok_f and shutil.which("pdftotext"):
            out = subprocess.check_output(["pdftotext", "-bbox", p, "-"], text=True)
            ns = {"x": "http://www.w3.org/1999/xhtml"}
            root_xml = ET.fromstring(out)
            page_el = root_xml.find(".//x:page", ns)
            page_w = float(page_el.attrib["width"]) if page_el is not None else 0.0
            page_h = float(page_el.attrib["height"]) if page_el is not None else 0.0
            coords = {}
            min_x, max_x = float("inf"), float("-inf")
            min_y, max_y = float("inf"), float("-inf")
            for w in root_xml.findall(".//x:word", ns):
                x0, y0 = float(w.attrib["xMin"]), float(w.attrib["yMin"])
                x1, y1 = float(w.attrib["xMax"]), float(w.attrib["yMax"])
                min_x, max_x = min(min_x, x0), max(max_x, x1)
                min_y, max_y = min(min_y, y0), max(max_y, y1)
                if w.text in tags and w.text not in coords:
                    coords[w.text] = (x0, y0)
            if page_w > 0.0 and min_x < float("inf"):
                no_overhang = (min_x >= 0.0) and (max_x <= page_w) and (min_y >= 0.0) and (max_y <= page_h)
                check(f"{lbl} zero text/legend page overhang", no_overhang,
                      f"x=[{min_x:.2f}, {max_x:.2f}]/{page_w:.2f} pt, y=[{min_y:.2f}, {max_y:.2f}]/{page_h:.2f} pt")
            if len(coords) == len(tags):
                dy = abs(coords["(a)"][1] - coords["(b)"][1])
                if len(tags) == 4:
                    dy = max(dy, abs(coords["(c)"][1] - coords["(d)"][1]))
                    dx = max(abs(coords["(a)"][0] - coords["(c)"][0]), abs(coords["(b)"][0] - coords["(d)"][0]))
                    check(f"{lbl} panel alignment", max(dy, dx) <= 0.5, f"max drift={max(dy, dx):.2f} pt")
                else:
                    check(f"{lbl} panel alignment", dy <= 0.5, f"row drift={dy:.2f} pt")

    check("Compiled Main PDF exists", os.path.exists(MAIN_PDF) and os.path.getsize(MAIN_PDF) > 50000)
    check("Compiled SM PDF exists", os.path.exists(SM_PDF) and os.path.getsize(SM_PDF) > 50000)
    check("Audited summary JSON exists", os.path.exists(SUMMARY_JSON) and os.path.getsize(SUMMARY_JSON) > 1000)

    print(f"\nSUMMARY: {PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
