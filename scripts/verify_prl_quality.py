#!/usr/bin/env python3
"""
Deterministic publication-quality verification gate for Paper 3 (PRL + SM):
  "Laser Control and Physical Origin of Full-Dimensional Two-Electron
   Entanglement in Strong-Field Helium"

Checks:
  1. Zero forbidden code / CLI / software-jargon / raw-filename / Lean-identifier tokens in Main Text & SM.
  2. Zero dangling trailing 'x' / '\\times' multiplier suffixes, 'a.u..' double periods, or '[VERIFY_REF]' tags.
  3. Strict monotonic citation order for figures, subpanels, and tables in Main Text & SM.
  4. DATA AVAILABILITY integrity (verbatim, no unrequested GitHub URLs) & repo root hygiene.
  5. Real APS PRL word-equivalent budget <= 3,750 (dynamically using texcount + actual PDF figure aspect ratios + actual table/equation counts).
  6. Clean pdflatex + bibtex logs: 0 LaTeX errors, 0 Overfull \\hbox (> 1 pt and total), 0 undefined refs/cites.
  7. Freshness, non-emptiness, zero overhang, 0.00 pt panel-letter alignment, zero subplot titles,
     and print-legible font thresholds (>=14.5 pt panel, >=12.5 pt axis, >=10.8 pt ticks, >=9.8 pt legends).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
MAIN_TEX = os.path.join(PAPER, "manuscript_prl.tex")
SM_TEX = os.path.join(PAPER, "supplemental_prl.tex")
BIB_FILE = os.path.join(PAPER, "refs_prl.bib")
MAIN_LOG = os.path.join(PAPER, "manuscript_prl.log")
SM_LOG = os.path.join(PAPER, "supplemental_prl.log")
MAIN_PDF = os.path.join(PAPER, "manuscript_prl.pdf")
SM_PDF = os.path.join(PAPER, "supplemental_prl.pdf")
FIG_SCRIPT = os.path.join(ROOT, "scripts", "make_paper3_entanglement_figures.py")
SUMMARY_JSON = os.path.join(PAPER, "figures", "paper3_entanglement_summary.json")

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
    errors = [l.strip() for l in log_text.splitlines() if l.startswith("!")]
    overfull_all = [l.strip() for l in log_text.splitlines() if "Overfull \\hbox" in l]
    overfull_gt1 = []
    for line in overfull_all:
        m = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", line)
        if m and float(m.group(1)) > 1.0:
            overfull_gt1.append(line)
    undef = [
        l.strip()
        for l in log_text.splitlines()
        if re.search(
            r"Warning:.*(?:Citation .* undefined|Reference .* undefined|multiply-defined|There were undefined)",
            l,
            re.I,
        )
    ]
    check(f"{label}: 0 LaTeX errors", len(errors) == 0, f"{len(errors)} found: {errors[:2]}")
    check(
        f"{label}: 0 Overfull \\hbox (> 1 pt)",
        len(overfull_gt1) == 0,
        f"{len(overfull_gt1)} >1pt ({len(overfull_all)} total): {overfull_gt1[:2]}",
    )
    check(f"{label}: 0 undefined refs/citations", len(undef) == 0, f"{len(undef)} found: {undef[:3]}")


def extract_included_figures(tex_text):
    """Return list of (rel_path, is_two_col) for every \\includegraphics in tex_text."""
    figs = []
    for m in re.finditer(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", tex_text, flags=re.S):
        is_2col = m.group(1) == "figure*"
        block = m.group(2)
        for im in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block):
            rel = im.group(1).strip()
            if not rel.endswith(".pdf"):
                rel += ".pdf"
            figs.append((rel, is_2col))
    return figs


def inspect_pdf_bbox(pdf_path):
    """Return (page_w, page_h, min_x, max_x, min_y, max_y, panel_coords)."""
    out = subprocess.check_output(["pdftotext", "-bbox", pdf_path, "-"], text=True)
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    root_xml = ET.fromstring(out)
    page_el = root_xml.find(".//x:page", ns)
    page_w = float(page_el.attrib["width"]) if page_el is not None else 0.0
    page_h = float(page_el.attrib["height"]) if page_el is not None else 0.0
    coords = {}
    min_x, max_x = float("inf"), float("-inf")
    min_y, max_y = float("inf"), float("-inf")
    panel_re = re.compile(r"^\([a-f]\)$")
    for w in root_xml.findall(".//x:word", ns):
        x0, y0 = float(w.attrib["xMin"]), float(w.attrib["yMin"])
        x1, y1 = float(w.attrib["xMax"]), float(w.attrib["yMax"])
        min_x, max_x = min(min_x, x0), max(max_x, x1)
        min_y, max_y = min(min_y, y0), max(max_y, y1)
        if w.text and panel_re.match(w.text) and w.text not in coords:
            coords[w.text] = (x0, y0)
    return page_w, page_h, min_x, max_x, min_y, max_y, coords


def count_table_rows(tex_body):
    """Count total tabular rows across all tables in main text for APS length estimate."""
    total_tables = 0
    total_rows = 0
    for m in re.finditer(r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", tex_body, flags=re.S):
        is_2col = m.group(1) == "table*"
        block = m.group(2)
        tm = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, flags=re.S)
        if tm:
            rows = [r.strip() for r in tm.group(1).split(r"\\") if r.strip() and not re.fullmatch(r"(\\hline|\\toprule|\\midrule|\\bottomrule|\s)+", r.strip())]
            n_rows = len(rows)
            total_tables += 1
            # APS Length Guide: 2-col table = 26 + 13*rows, 1-col table = 13 + 6.5*rows
            total_rows += (26 + 13 * n_rows) if is_2col else int(13 + 6.5 * n_rows)
    return total_tables, total_rows


def check_figure_script_hygiene(script_path):
    """Check zero subplot titles and print-legible font thresholds in figure-generation script."""
    if not os.path.exists(script_path):
        return
    src = open(script_path, encoding="utf-8").read()
    # Remove comments and docstrings crudely before checking set_title / suptitle
    code_lines = [re.sub(r"#.*$", "", ln) for ln in src.splitlines()]
    code = "\n".join(code_lines)
    title_hits = re.findall(r"\.(?:set_title|suptitle)\s*\(", code)
    check("Figure script zero subplot titles (.set_title/.suptitle)", len(title_hits) == 0, f"hits={title_hits}")

    # Parse rcParams font sizes
    def find_rc(key):
        m = re.search(rf'"{re.escape(key)}"\s*:\s*([0-9.]+)', code)
        return float(m.group(1)) if m else None

    ax_fs = find_rc("axes.labelsize")
    xt_fs = find_rc("xtick.labelsize")
    yt_fs = find_rc("ytick.labelsize")
    lg_rc = find_rc("legend.fontsize")
    def extract_call_fontsizes(src_code, call_pat):
        vals = []
        for m in re.finditer(call_pat, src_code):
            idx = m.end()
            depth = 1
            start = idx
            while idx < len(src_code) and depth > 0:
                if src_code[idx] == "(":
                    depth += 1
                elif src_code[idx] == ")":
                    depth -= 1
                idx += 1
            body = src_code[start:idx - 1]
            for fm in re.finditer(r"\bfontsize\s*=\s*([0-9.]+)", body):
                vals.append(float(fm.group(1)))
        return vals

    panel_fs = extract_call_fontsizes(code, r"fig\.text\s*\(")
    leg_calls = extract_call_fontsizes(code, r"\.legend\s*\(")
    all_leg_fs = ([lg_rc] if lg_rc is not None else []) + leg_calls

    if panel_fs:
        check("Figure panel-letter font >= 14.5 pt", min(panel_fs) >= 14.5, f"min={min(panel_fs):.1f} pt")
    if ax_fs is not None:
        check("Figure axis-label font >= 12.5 pt", ax_fs >= 12.5, f"axes.labelsize={ax_fs:.1f} pt")
    if xt_fs is not None and yt_fs is not None:
        check("Figure tick-label font >= 10.8 pt", min(xt_fs, yt_fs) >= 10.8, f"xtick={xt_fs:.1f}, ytick={yt_fs:.1f} pt")
    if all_leg_fs:
        check("Figure legend font >= 10.0 pt", min(all_leg_fs) >= 10.0, f"min={min(all_leg_fs):.1f} pt (all={sorted(set(all_leg_fs))})")


def main():
    main_tex = strip_comments(open(MAIN_TEX, encoding="utf-8").read())
    sm_tex = strip_comments(open(SM_TEX, encoding="utf-8").read())
    bib_text = open(BIB_FILE, encoding="utf-8").read() if os.path.exists(BIB_FILE) else ""
    main_log = open(MAIN_LOG, encoding="utf-8", errors="ignore").read() if os.path.exists(MAIN_LOG) else ""
    sm_log = open(SM_LOG, encoding="utf-8", errors="ignore").read() if os.path.exists(SM_LOG) else ""

    print("=== Paper 3 (Full-Dimensional Two-Electron Entanglement PRL + SM) Quality Gate ===")

    # 1. Forbidden code / CLI / software jargon / raw filename / Lean identifier tokens
    common_forbidden = [
        r"\bMPI_Alltoallv\b", r"\bsym_1trans\b", r"\btwo_trans\b", r"\bCSR\b",
        r"\bHorner\b", r"\bGershgorin\b", r"\bNumerov\b", r"\bCrank[-–]?Nicolson\b",
        r"\bChebyshev\b", r"\bqprop2e(?:_ellip)?\b", r"\bqprop1e\b", r"\btdse2e_1d1d\b",
        r"\bunknowns\b", r"\bdB\b", r"\baudit\b", r"\blive\b", r"\binvolution\b",
        r"\bprlimit\b", r"\bflock\b", r"\bscipy\b", r"\bnumpy\b", r"\bmatplotlib\b",
        r"github\.com", r"a\.u\.\.",
        r"\b[\w-]+\.(?:py|csv|json|cpp|lean|ckpt)\b",
        r"\b(?:EntanglementModel|EllipticalHHG|threeModeM|threeModeSlinQ|local_unitary_|spin_singlet_|pfaffian4|cap_conditioning_|singletSpinOrbitalMat|matTrace|CRat)\w*\b",
    ]
    main_hits = [pat for pat in common_forbidden if re.search(pat, main_tex, re.I)]
    check("Main Text free of forbidden/code/CLI/Lean tokens", len(main_hits) == 0, f"hits={main_hits}")

    sm_hits = [pat for pat in common_forbidden if re.search(pat, sm_tex, re.I)]
    check("Supplemental Material free of forbidden/code/CLI/Lean tokens", len(sm_hits) == 0, f"hits={sm_hits}")

    verify_ref_hits = (
        re.findall(r"\[VERIFY_REF\]", main_tex)
        + re.findall(r"\[VERIFY_REF\]", sm_tex)
        + re.findall(r"\[VERIFY_REF\]", bib_text)
    )
    check("Zero unresolved [VERIFY_REF] markers", len(verify_ref_hits) == 0, f"{len(verify_ref_hits)} found")

    stray_zero = [
        fn for fn in os.listdir(ROOT)
        if os.path.isfile(os.path.join(ROOT, fn)) and os.path.getsize(os.path.join(ROOT, fn)) == 0
    ]
    check("Repo root free of stray 0-byte files", len(stray_zero) == 0, f"found={stray_zero}")

    # 2. Zero dangling trailing 'x' / '\times' suffixes
    dangling_pat = r"(?:\d|10\^\{?\d+\}?)\s*(?:\\times(?!\s*(?:10|\d|\\mathrm))|×(?!\s*\d))"
    check("Main Text free of dangling trailing 'x'/'\\times'", len(re.findall(dangling_pat, main_tex)) == 0)
    check("SM free of dangling trailing 'x'/'\\times'", len(re.findall(dangling_pat, sm_tex)) == 0)

    # 3. Strict citation order in Main Text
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
        [
            r"\\ref\{fig:static_intensity\}\(a\)",
            r"\\ref\{fig:static_intensity\}\(b\)",
            r"\\ref\{fig:static_intensity\}\(c\)",
            r"\\ref\{fig:static_intensity\}\(d\)",
        ],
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
    ok, msg = check_monotonic_order(
        main_prose,
        [r"\\ref\{eq:rdm\}", r"\\ref\{eq:entropies\}", r"\\ref\{eq:three_mode\}"],
        "Main Eqs",
    )
    check("Main Text equation citation order (Eq. 1 -> 2 -> 3)", ok, msg)

    # Strict citation order in SM (dynamically checks all declared SM tables & figures in order)
    sm_body = sm_tex.split(r"\maketitle")[1].split(r"\bibliography")[0]
    sm_prose = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", " ", sm_body, flags=re.S)
    sm_tab_labels = re.findall(r"\\begin\{table\*?\}.*?\\label\{([^}]+)\}.*?\\end\{table\*?\}", sm_body, flags=re.S)
    if sm_tab_labels:
        ok, msg = check_monotonic_order(sm_prose, [rf"\\ref\{{{re.escape(l)}\}}" for l in sm_tab_labels], "SM Tables")
        check(f"SM table citation order ({len(sm_tab_labels)} tables)", ok, msg)
    sm_fig_labels = re.findall(r"\\begin\{figure\*?\}.*?\\label\{([^}]+)\}.*?\\end\{figure\*?\}", sm_body, flags=re.S)
    if sm_fig_labels:
        ok, msg = check_monotonic_order(sm_prose, [rf"\\ref\{{{re.escape(l)}\}}" for l in sm_fig_labels], "SM Figs")
        check(f"SM figure citation order ({len(sm_fig_labels)} figs)", ok, msg)
    ok, msg = check_monotonic_order(
        sm_prose,
        [r"\\ref\{fig:sm_conv\}\(a\)", r"\\ref\{fig:sm_conv\}\(b\)"],
        "Fig. S1 subpanels",
    )
    check("SM Fig. S1 subpanel order ((a)->(b))", ok, msg)
    ok, msg = check_monotonic_order(
        sm_prose,
        [r"\\ref\{fig:sm_cap_gauge\}\(a\)", r"\\ref\{fig:sm_cap_gauge\}\(b\)"],
        "Fig. S2 subpanels",
    )
    check("SM Fig. S2 subpanel order ((a)->(b))", ok, msg)

    # 4. DATA AVAILABILITY integrity
    da_ok = "The data that support the findings of this study are available from the authors upon reasonable request." in main_tex
    check("Main Text Data Availability preserved verbatim", da_ok)

    # 5. Inspect ALL included Main + SM figure PDFs (also obtain exact aspect ratios for APS word count)
    main_figs = extract_included_figures(main_body)
    sm_figs = extract_included_figures(sm_body)
    figs_strict = 0
    figs_1x = 0
    all_fig_paths_main = []
    all_fig_paths_sm = []

    for idx_scope, (scope, flist) in enumerate([("Main", main_figs), ("SM", sm_figs)]):
        for rel, is_2col in flist:
            p = os.path.join(PAPER, rel)
            lbl = f"{scope} {os.path.basename(rel)}"
            if scope == "Main":
                all_fig_paths_main.append(p)
            else:
                all_fig_paths_sm.append(p)
            ok_f = os.path.exists(p) and os.path.getsize(p) > 4096
            check(f"{lbl} exists & non-empty", ok_f, f"{os.path.getsize(p)//1024 if ok_f else 0} KB")
            if ok_f and shutil.which("pdftotext"):
                pw, ph, min_x, max_x, min_y, max_y, coords = inspect_pdf_bbox(p)
                if scope == "Main" and pw > 0 and ph > 0:
                    aspect = pw / ph
                    if is_2col:
                        figs_strict += int(300.0 / (0.5 * aspect) + 40.0)
                        figs_1x += int(300.0 / aspect + 40.0)
                    else:
                        figs_strict += int(150.0 / aspect + 20.0)
                        figs_1x += int(150.0 / aspect + 20.0)
                if pw > 0.0 and min_x < float("inf"):
                    no_overhang = (min_x >= 0.0) and (max_x <= pw) and (min_y >= 0.0) and (max_y <= ph)
                    check(
                        f"{lbl} zero text/legend page overhang",
                        no_overhang,
                        f"x=[{min_x:.2f}, {max_x:.2f}]/{pw:.2f} pt, y=[{min_y:.2f}, {max_y:.2f}]/{ph:.2f} pt",
                    )
                if "(a)" in coords and "(b)" in coords:
                    dy = abs(coords["(a)"][1] - coords["(b)"][1])
                    if "(c)" in coords and "(d)" in coords:
                        dy = max(dy, abs(coords["(c)"][1] - coords["(d)"][1]))
                        dx = max(
                            abs(coords["(a)"][0] - coords["(c)"][0]),
                            abs(coords["(b)"][0] - coords["(d)"][0]),
                        )
                        drift = max(dy, dx)
                        check(f"{lbl} 0.00 pt panel alignment", drift <= 0.05, f"max drift={drift:.2f} pt")
                    else:
                        check(f"{lbl} 0.00 pt panel alignment", dy <= 0.05, f"row drift={dy:.2f} pt")

    # 6. APS PRL word-equivalent budget <= 3750
    eqs = re.findall(r"\\begin\{(?:equation|align|eqnarray)\*?\}.*?\\end\{(?:equation|align|eqnarray)\*?\}", main_prose, flags=re.S)
    prose_no_eq = re.sub(r"\\begin\{(?:equation|align|eqnarray)\*?\}.*?\\end\{(?:equation|align|eqnarray)\*?\}", " ", main_prose, flags=re.S)
    eq_lines = sum(1 + len(re.findall(r"\\\\", e)) for e in eqs)
    eq_words = eq_lines * 16
    _, table_words = count_table_rows(main_body)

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

    has_texcount = shutil.which("texcount") is not None
    check("texcount available for APS PRL word count", has_texcount)
    if has_texcount:
        with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False) as tf:
            tf.write(
                "\\documentclass{article}\\begin{document}\n"
                + prose_no_eq
                + "\n\n"
                + "\n\n".join(caps)
                + "\n\\end{document}\n"
            )
            tf_path = tf.name
        try:
            tc_out = subprocess.check_output(["texcount", "-sum", tf_path], text=True)
            tc_words = int(re.search(r"Sum count:\s*(\d+)", tc_out).group(1))
        finally:
            os.unlink(tf_path)
        total_aps_strict = tc_words + figs_strict + table_words + eq_words
        check(
            "APS PRL strict word-equivalent budget (<= 3750)",
            total_aps_strict <= 3750,
            f"{total_aps_strict} / 3750 (texcount_body+caps={tc_words}, 2col_figs={figs_strict}, tab={table_words}, eqs={eq_words})",
        )

    def strip_latex_preserving_formatting(txt: str) -> str:
        s = re.sub(r"\\(?:cite|nocite|ref|eqref|label|bibliography|bibliographystyle)\*?(\[[^\]]*\])?\{[^}]*\}", " ", txt)
        s = re.sub(r"\\includegraphics\*?(\[[^\]]*\])?\{[^}]*\}", " ", s)
        for _ in range(4):
            s_new = re.sub(r"\\(?:emph|textbf|textit|textrm|texttt|textsc|text)\{([^{}]*)\}", r" \1 ", s)
            if s_new == s:
                break
            s = s_new
        s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
        return s

    clean_p = strip_latex_preserving_formatting(prose_no_eq)
    p2_prose = len(re.findall(r"[A-Za-z0-9\-']+", clean_p))
    p2_caps = sum(len(re.findall(r"[A-Za-z0-9\-']+", strip_latex_preserving_formatting(c))) for c in caps)
    total_p2_rule = p2_prose + p2_caps + figs_1x + table_words + eq_words
    check(
        "Trilogy regex PRL word-equivalent budget (<= 3750)",
        total_p2_rule <= 3750,
        f"{total_p2_rule} / 3750 (prose={p2_prose}, caps={p2_caps}, figs={figs_1x}, tab={table_words}, eqs={eq_words})",
    )

    # 7. Logs & figure-script font/title hygiene
    check_log(main_log, "Main Text log")
    check_log(sm_log, "SM log")
    check_figure_script_hygiene(FIG_SCRIPT)

    # 8. Compiled PDF existence & freshness
    main_ok = os.path.exists(MAIN_PDF) and os.path.getsize(MAIN_PDF) > 50000
    sm_ok = os.path.exists(SM_PDF) and os.path.getsize(SM_PDF) > 50000
    check("Compiled Main PDF exists", main_ok)
    check("Compiled SM PDF exists", sm_ok)
    if main_ok:
        m_pdf_t = os.path.getmtime(MAIN_PDF)
        deps = [MAIN_TEX, BIB_FILE] + [p for p in all_fig_paths_main if os.path.exists(p)]
        stale = [os.path.basename(d) for d in deps if os.path.getmtime(d) > m_pdf_t + 1.0]
        check("Compiled Main PDF fresh vs tex/bib/figs", len(stale) == 0, f"stale={stale}")
    if sm_ok:
        s_pdf_t = os.path.getmtime(SM_PDF)
        deps = [SM_TEX, BIB_FILE] + [p for p in all_fig_paths_sm if os.path.exists(p)]
        stale = [os.path.basename(d) for d in deps if os.path.getmtime(d) > s_pdf_t + 1.0]
        check("Compiled SM PDF fresh vs tex/bib/figs", len(stale) == 0, f"stale={stale}")
    check("Audited summary JSON exists", os.path.exists(SUMMARY_JSON) and os.path.getsize(SUMMARY_JSON) > 1000)

    print(f"\nSUMMARY: {PASSED} passed, {FAILED} failed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
