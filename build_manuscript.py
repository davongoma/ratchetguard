import os
import json
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

LOG_DIR = "artifacts/file_generation/ttl=63d/intermediate/exp_results_v3"
FIG_DIR = "artifacts/file_generation/ttl=63d/intermediate/figs"
OUT_DOCX = "artifacts/file_generation/ttl=63d/output/RatchetGuard_FL_IEEE_IoTJ_Manuscript.docx"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
COL_TWIPS = 4920  # 3.417 in exact fixed width inside 3.50 in IEEE column

# ------------------------------------------------------------------
# Helper: Strict Fixed-Width XML & OMML Utilities (LibreOffice + Word safe)
# ------------------------------------------------------------------
def set_font(run, name="Times New Roman", size_pt=10.0, bold=False, italic=False, color_rgb=(0,0,0)):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color_rgb)
    return run

def set_para_spacing(p, before=0, after=0, line=1.0, align=None, first_indent=0):
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if align is not None:
        p.alignment = align
    if first_indent:
        pf.first_line_indent = Inches(first_indent)
    return p

def set_two_columns(section, num=2, space_twips=300):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(space_twips))
    cols.set(qn("w:equalWidth"), "1")

def enforce_fixed_table_widths(tbl, col_widths_in):
    """Explicitly sets tblW, tblLayout=fixed, tblGrid/gridCol, and tcW in twips so LibreOffice & Word never overflow."""
    widths_twips = [int(round(w * 1440)) for w in col_widths_in]
    total_twips = sum(widths_twips)
    tbl_el = tbl._tbl
    tblPr = tbl_el.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_twips}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    old_grid = tbl_el.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl_el.remove(old_grid)
    grid_xml = f'<w:tblGrid {nsdecls("w")}>' + "".join(f'<w:gridCol w:w="{wt}"/>' for wt in widths_twips) + '</w:tblGrid>'
    tblPr.addnext(parse_xml(grid_xml))

    for row in tbl.rows:
        for j, wt in enumerate(widths_twips):
            tcPr = row.cells[j]._tc.get_or_add_tcPr()
            old_tcW = tcPr.find(qn("w:tcW"))
            if old_tcW is not None:
                tcPr.remove(old_tcW)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{wt}" w:type="dxa"/>'))

def mr(text, italic=False, bold=False, sz=15):
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    if not italic and not bold:
        sty = '<m:rPr><m:sty m:val="p"/></m:rPr>'
    elif bold and not italic:
        sty = '<m:rPr><m:sty m:val="b"/></m:rPr>'
    elif bold and italic:
        sty = '<m:rPr><m:sty m:val="bi"/></m:rPr>'
    else:
        sty = ''
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="{sz}"/></w:rPr><m:t>{esc}</m:t></m:r>'

def msub(base, sub):
    return f'<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>'

def msup(base, sup):
    return f'<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>'

def msubsup(base, sub, sup):
    return f'<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>'

def mfrac(num, den):
    return f'<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>'

def msqrt(e):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{e}</m:e></m:rad>'

def add_omml_equation(doc, omml_inner_xml, eq_num_str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))
    tblPr.append(parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        '<w:top w:w="28" w:type="dxa"/><w:bottom w:w="28" w:type="dxa"/>'
        '<w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/>'
        '</w:tblCellMar>'
    ))
    c0, c1 = tbl.cell(0, 0), tbl.cell(0, 1)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p0 = c0.paragraphs[0]
    set_para_spacing(p0, before=1, after=1, line=1.02, align=WD_ALIGN_PARAGRAPH.CENTER)
    omml_xml = f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}"><m:oMath>{omml_inner_xml}</m:oMath></m:oMathPara>'
    p0._p.append(parse_xml(omml_xml))
    p1 = c1.paragraphs[0]
    set_para_spacing(p1, before=1, after=1, line=1.0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    r = p1.add_run(f"({eq_num_str})")
    set_font(r, size_pt=8.2)
    enforce_fixed_table_widths(tbl, [3.08, 0.34])
    return tbl

def add_section_heading(doc, text):
    p = doc.add_paragraph()
    set_para_spacing(p, before=9.5, after=3.5, line=1.04, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text.upper())
    set_font(r, size_pt=9.6, bold=False)
    return p

def add_subsection_heading(doc, text):
    p = doc.add_paragraph()
    set_para_spacing(p, before=5.8, after=2.0, line=1.04, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_font(r, size_pt=9.4, italic=True, bold=False)
    return p

def add_body(doc, text, indent=0.14, after=2.8, size_pt=9.95, line=1.14):
    p = doc.add_paragraph()
    set_para_spacing(p, before=0, after=after, line=line, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=indent)
    r = p.add_run(text)
    set_font(r, size_pt=size_pt)
    return p

def add_rich_body(doc, segments, indent=0.14, after=2.6, size_pt=9.95, line=1.14, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    set_para_spacing(p, before=0, after=after, line=line, align=align, first_indent=indent)
    for seg in segments:
        txt = seg[0]
        b = seg[1] if len(seg) > 1 else False
        it = seg[2] if len(seg) > 2 else False
        r = p.add_run(txt)
        set_font(r, size_pt=size_pt, bold=b, italic=it)
    return p

def style_ieee_table(tbl, headers, rows, col_widths_in, font_pt=6.1, header_fill="E8EEF5", align_cols=None):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="CCCCCC"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))
    tblPr.append(parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        '<w:top w:w="22" w:type="dxa"/><w:bottom w:w="22" w:type="dxa"/>'
        '<w:left w:w="24" w:type="dxa"/><w:right w:w="24" w:type="dxa"/>'
        '</w:tblCellMar>'
    ))

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{header_fill}"/>'))
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'))
        p = cell.paragraphs[0]
        al = align_cols[j] if align_cols else WD_ALIGN_PARAGRAPH.CENTER
        set_para_spacing(p, before=0.5, after=0.5, line=0.95, align=al)
        r = p.add_run(h)
        set_font(r, size_pt=font_pt, bold=True)

    for rdata in rows:
        row = tbl.add_row()
        rtrPr = row._tr.get_or_add_trPr()
        rtrPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        is_highlight = (len(rdata) > 0 and str(rdata[0]).startswith("RatchetGuard"))
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_highlight:
                cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F6FC"/>'))
            p = cell.paragraphs[0]
            al = align_cols[j] if align_cols else (WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            set_para_spacing(p, before=0.35, after=0.35, line=0.94, align=al)
            r = p.add_run(str(val))
            set_font(r, size_pt=font_pt, bold=is_highlight and j in (0, 1))

    enforce_fixed_table_widths(tbl, col_widths_in)

def add_caption(doc, text, is_table=False):
    p = doc.add_paragraph()
    set_para_spacing(p, before=3.5 if is_table else 1.5, after=1.6 if is_table else 3.5, line=0.96,
                     align=WD_ALIGN_PARAGRAPH.CENTER if is_table else WD_ALIGN_PARAGRAPH.JUSTIFY)
    p.paragraph_format.keep_with_next = is_table
    r = p.add_run(text)
    set_font(r, size_pt=7.2, bold=False)
    return p

def set_clean_page_footer(section, is_first_page=False):
    footer = section.first_page_footer if is_first_page else section.footer
    footer.is_linked_to_previous = False
    for p in list(footer.paragraphs):
        p.clear()
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_para_spacing(p, before=0, after=0, line=1.0)
    r1 = p.add_run()
    r1._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))
    r2 = p.add_run()
    r2._r.append(parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>'))
    r3 = p.add_run()
    r3._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))
    r4 = p.add_run("1")
    set_font(r4, size_pt=8.0)
    r5 = p.add_run()
    r5._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))

def add_header_text(section, text):
    hdr = section.header
    hdr.is_linked_to_previous = False
    p = hdr.paragraphs[0]
    p.clear()
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_para_spacing(p, before=0, after=0, line=1.0)
    r = p.add_run(text)
    set_font(r, size_pt=6.8, italic=True, color_rgb=(90,90,90))

# ------------------------------------------------------------------
# Load live v3 stats
# ------------------------------------------------------------------
df = pd.read_csv(os.path.join(LOG_DIR, "summary_metrics.csv"))
with open(os.path.join(LOG_DIR, "stats_tti.json")) as f:
    stats_tti = json.load(f)
with open(os.path.join(LOG_DIR, "validation_selection.json")) as f:
    val_sel = json.load(f)

def agg(ds, sc, mf, m, col):
    sub = df[(df["dataset"] == ds) & (df["scenario"] == sc) & (np.isclose(df["mal_frac"], mf)) & (df["method"] == m)][col]
    return sub.mean(), sub.std()

def fmt_ms(ds, sc, mf, m, col, dec=2):
    mu, sd = agg(ds, sc, mf, m, col)
    return f"{mu:.{dec}f}±{sd:.{dec}f}"

# ------------------------------------------------------------------
# Build Document
# ------------------------------------------------------------------
doc = Document()

# Section 0: US Letter, IEEE IoT-J margins, single column
sec0 = doc.sections[0]
sec0.page_width = Inches(8.5)
sec0.page_height = Inches(11.0)
sec0.left_margin = Inches(0.65)
sec0.right_margin = Inches(0.65)
sec0.top_margin = Inches(0.70)
sec0.bottom_margin = Inches(0.70)
sec0.header_distance = Inches(0.28)
sec0.footer_distance = Inches(0.30)
sec0.different_first_page_header_footer = True
set_clean_page_footer(sec0, is_first_page=True)
set_clean_page_footer(sec0, is_first_page=False)

# Title
p_title = doc.add_paragraph()
set_para_spacing(p_title, before=0, after=3.5, line=1.06, align=WD_ALIGN_PARAGRAPH.CENTER)
rt = p_title.add_run(
    "RatchetGuard-FL: Stateful Post-Quantum Double-Ratchet Authentication and "
    "Spectral Discontinuity Defense Against Hijacked-Key Sybil Poisoning in IoT Federated Learning"
)
set_font(rt, size_pt=16.5, bold=True)

# Author Block (verbatim from Author Block.docx)
p_auth = doc.add_paragraph()
set_para_spacing(p_auth, before=1.5, after=1.5, line=1.02, align=WD_ALIGN_PARAGRAPH.CENTER)
ra = p_auth.add_run("David Shiala Ongoma¹, Muliaro Wafula², and Tobias Mwalili³")
set_font(ra, size_pt=9.6, bold=False)

p_aff = doc.add_paragraph()
set_para_spacing(p_aff, before=0, after=4.5, line=0.98, align=WD_ALIGN_PARAGRAPH.CENTER)
raff = p_aff.add_run(
    "¹Corresponding Author, davongoma@gmail.com, Computing Department, Jomo Kenyatta University of Agriculture and Technology, "
    "Nairobi, Kenya. ORCID iD: 0009-0008-0290-6291\n"
    "²muliaro@icsit.jkuat.ac.ke, Computing Department, Jomo Kenyatta University of Agriculture and Technology, Nairobi, Kenya. "
    "ORCID iD: 0000-0002-1346-3659\n"
    "³tmwalili@jkuat.ac.ke, Computing Department, Jomo Kenyatta University of Agriculture and Technology, Nairobi, Kenya."
)
set_font(raff, size_pt=7.3, italic=True)

# Abstract
p_abs = doc.add_paragraph()
set_para_spacing(p_abs, before=1.5, after=2.5, line=1.02, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
p_abs.paragraph_format.left_indent = Inches(0.18)
p_abs.paragraph_format.right_indent = Inches(0.18)
r_ab1 = p_abs.add_run("Abstract—")
set_font(r_ab1, size_pt=8.8, bold=True, italic=True)
r_ab2 = p_abs.add_run(
    "Post-quantum federated learning (PQ-FL) secures edge-to-server gradients against harvest-now-decrypt-later adversaries, "
    "yet existing frameworks treat cryptographic identity and Byzantine-robust aggregation as loosely coupled layers. Consequently, "
    "an adversary who compromises a legitimate device's credentials can inject coordinated Sybil or hijacked-key poisoning updates "
    "for multiple rounds before exponential-moving-average (EMA) or cosine-alignment detectors react. This paper proposes "
    "RatchetGuard-FL (MRD-Guard), a cross-layer defense that binds continuous post-quantum double-ratchet key state (modeled on "
    "NIST FIPS 203 ML-KEM-768 and SHAKE256) directly to a keyed Subsampled Randomized Hadamard Transform (SRHT) update fingerprint, "
    "hinged median-absolute-deviation (MAD) spectral discontinuity scoring, quadratic reputation reset, and selective NIST FIPS 204 "
    "ML-DSA-65 re-attestation. Formal analysis establishes epoch-bounded hijacked-key detection (Theorem 1), Johnson–Lindenstrauss "
    "projection fidelity (Theorem 2), and bounded trust-reset convergence (Theorem 3). Evaluated over five random seeds on two "
    "real-world IoT/IoMT intrusion-detection benchmarks—WUSTL-EHMS-2020 and TON_IoT—against six strong baselines (Rahmati-EMA, "
    "PriRoAgg, AlignIns, LASA, MASA, and FLTrust) under frozen validation-selected hyperparameters, RatchetGuard-FL isolates 20% "
    "cloned-key hijackers in 1.15 ± 0.49 rounds on WUSTL-EHMS-2020 (7.1× faster than Rahmati-EMA, Cliff's δ = −0.74, p = 5.59×10⁻⁵) "
    "and 0.95 ± 0.21 rounds on TON_IoT (13.1× faster, δ = −1.00, p = 2.76×10⁻⁸), while keeping benign false-positive rates (FPR) "
    "under 30% sleep/churn at 8.03% and 9.92%, respectively—less than half of PriRoAgg, AlignIns, and LASA. Keyed SRHT and KDF "
    "ratcheting add 0.135 ms and 0.992 µs locally, with ML-DSA-65 triggered only on quarantined nodes."
)
set_font(r_ab2, size_pt=8.7, bold=True)

p_kw = doc.add_paragraph()
set_para_spacing(p_kw, before=0, after=4.5, line=1.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
p_kw.paragraph_format.left_indent = Inches(0.18)
p_kw.paragraph_format.right_indent = Inches(0.18)
rk1 = p_kw.add_run("Index Terms—")
set_font(rk1, size_pt=8.5, bold=True, italic=True)
rk2 = p_kw.add_run(
    "Byzantine-robust aggregation, federated learning, Internet of Things (IoT), Internet of Medical Things (IoMT), "
    "ML-DSA-65, ML-KEM-768, post-quantum cryptography, Sybil poisoning, double ratchet."
)
set_font(rk2, size_pt=8.4, italic=True)

# ------------------------------------------------------------------
# Section 1: Two-Column Body
# ------------------------------------------------------------------
sec1 = doc.add_section(WD_SECTION.CONTINUOUS)
sec1.page_width = Inches(8.5)
sec1.page_height = Inches(11.0)
sec1.left_margin = Inches(0.65)
sec1.right_margin = Inches(0.65)
sec1.top_margin = Inches(0.70)
sec1.bottom_margin = Inches(0.70)
sec1.header_distance = Inches(0.28)
sec1.footer_distance = Inches(0.30)
set_two_columns(sec1, num=2, space_twips=300)
add_header_text(sec1, "IEEE INTERNET OF THINGS JOURNAL — PREPRINT MANUSCRIPT (RATCHETGUARD-FL)")
set_clean_page_footer(sec1, is_first_page=False)

# -------- I. INTRODUCTION --------
add_section_heading(doc, "I. Introduction")
add_body(doc,
    "Federated learning (FL) enables distributed Internet of Things (IoT) and Internet of Medical Things (IoMT) devices "
    "to train collaborative intrusion-detection systems (IDS) without centralizing raw telemetry [1], [2], [10]. "
    "Simultaneously, NIST's standardization of ML-KEM (FIPS 203) [1] and ML-DSA (FIPS 204) [2] has accelerated the migration "
    "of IoT security protocols toward post-quantum cryptography (PQC) to counter harvest-now-decrypt-later threats [12], [17]. "
    "Recent PQ-FL architectures pair lattice-based key exchange or secure aggregation with statistical outlier filtering to "
    "protect both confidentiality and model integrity [3], [19], [20]."
)
add_body(doc,
    "However, an architectural gap persists between cryptographic authentication and statistical Byzantine defense. "
    "Existing PQ-FL frameworks treat PQC keys as static per-session envelopes and update trust scores via slow "
    "exponential moving averages (EMA) [3] or layer-wise geometric norms [36]–[38]. When an adversary steals or clones "
    "a previously authenticated node's credentials mid-training—a hijacked-key Sybil attack—the poisoned gradients arrive "
    "carrying valid session signatures. Because slow trust-decay functions retain historical reputation, compromised "
    "identities continue injecting malicious updates for 8–20 rounds before isolation. Conversely, aggressive norm-based "
    "filters such as LASA [37], AlignIns [36], and PriRoAgg [21] achieve lower latency on static poisoning but suffer "
    "elevated benign false-positive rates (FPR) of 19.8%–27.7% under realistic IoMT sleep/churn and non-IID data."
)
add_body(doc,
    "This paper asks three research questions: (RQ1) How can continuous post-quantum key state be cryptographically "
    "bound to model-update geometry to expose cloned-key hijacks within one communication round? (RQ2) How can spectral "
    "anomaly scoring and trust updates remain sensitive to stealthy synchronized hijackers while tolerating benign packet-loss "
    "desynchronization and device sleep/churn? (RQ3) What is the computational and PQC re-attestation overhead compared to "
    "recent Byzantine-robust and PQ-FL baselines? Addressing RQ1–RQ3, the main contributions of this work are fourfold:"
)
contribs = [
    ("1) Cross-Layer Stateful PQ-FL Architecture: ",
     "RatchetGuard-FL (MRD-Guard) couples a continuous ML-KEM-768/SHAKE256 double ratchet with a keyed Subsampled "
     "Randomized Hadamard Transform (SRHT) update fingerprint, forcing any cloned-key attacker into an unforgeable "
     "state-sequence or projection mismatch."),
    ("2) Hinged Spectral Discontinuity and Quadratic Reset: ",
     "A median-absolute-deviation (MAD)-normalized spectral drift score with hinge threshold κ = 3.0 suppresses benign "
     "non-IID variance, while quadratic reputation decay paired with a one-round quarantine and selective ML-DSA-65 "
     "re-attestation isolates attackers rapidly without permanently banning sleeping honest nodes."),
    ("3) Formal Analysis: ",
     "Three theorems prove epoch-bounded cloned-key detection under PRF/KDF security (Theorem 1), Johnson–Lindenstrauss "
     "embedding fidelity for keyed SRHT fingerprints (Theorem 2), and bounded convergence error under trust-weighted "
     "aggregation (Theorem 3)."),
    ("4) Reproducible Five-Seed Empirical Evaluation: ",
     "All methods are evaluated on real WUSTL-EHMS-2020 and TON_IoT datasets against six strong baselines under frozen "
     "validation-only tuning, with non-parametric significance tests (Mann–Whitney U, Cliff's δ), four-scenario "
     "robustness and ablation studies, and transparent disclosure of local NumPy/KDF vs. published FIPS 203/204 benchmarks.")
]
for b_lbl, txt in contribs:
    add_rich_body(doc, [(b_lbl, True, False), (txt, False, False)], indent=0.10, after=1.8, size_pt=9.65, line=1.12)

# -------- II. RELATED WORK --------
add_section_heading(doc, "II. Related Work and Research Gap")
add_body(doc,
    "Prior defenses span three converging threads: post-quantum secure aggregation, Byzantine-robust aggregation, "
    "and reputation- or authentication-backed IoT FL. In PQ-FL, Rahmati and Rahmati [3] combine post-quantum secure "
    "aggregation with EMA-based anomaly screening for threat intelligence sharing in critical IoT, while PQSecAgg [20] "
    "establishes lattice-based masking resilience and Holgado-Moreno et al. [17] quantify PQC energy cost on constrained "
    "IoT nodes. Adeli et al. [5] and Rishiwal et al. [12] further motivate FIPS 203/204 adoption in IoMT and quantum-era "
    "IoT. Yet none of these works bind evolving per-round ratchet state to gradient-projection integrity, leaving "
    "mid-training credential cloning outside their threat models."
)
add_body(doc,
    "Among Byzantine-robust aggregators, geometric and alignment defenses dominate recent venues: AlignIns [36] "
    "filters updates via directional alignment inspection; LASA [37] applies layer-wise adaptive sparsified aggregation; "
    "MASA [38] integrates sign- and magnitude-level scoring; PriRoAgg [21] and Hu et al. [22] exploit privacy-preserving "
    "and frequency-domain signatures; and Guo et al. [28], Yang et al. [6], and Li et al. [9] (FedCon) enforce model "
    "stability or consistency. While effective against naive label-flipping [31], [32], these stateless filters ignore "
    "device cryptographic continuity and degrade under severe non-IID IoMT churn. Trust-aware IoT FL schemes—including "
    "SecureDyn-FL [19], TAFL [23], SHIELD [27], embedded-MAC traceability [29], and blockchain-backed FL [16], [18]—"
    "introduce reputation ledgers or authentication, yet rely on static keys or linear/EMA trust decay. Table I "
    "contrasts RatchetGuard-FL against the closest verified prior works."
)

# TABLE I: Prior-Work Comparison (fixed total width = 3.42 in)
add_caption(doc, "TABLE I. COMPARISON OF RATCHETGUARD-FL WITH CLOSEST PRIOR WORKS (2023–2026)", is_table=True)
t1 = doc.add_table(rows=1, cols=6)
style_ieee_table(
    t1,
    headers=["Framework", "Venue", "PQ", "Key-Grad", "Recovery", "Hijack"],
    rows=[
        ["Rahmati-EMA [3]", "arXiv '26", "Yes", "No", "None", "Slow EMA"],
        ["PQSecAgg [20]", "JCP '26", "Yes", "No", "Dropout", "No"],
        ["SecureDyn-FL [19]", "TNSM '26", "No", "No", "Dynamic", "Partial"],
        ["PriRoAgg [21]", "TIFS '25", "No", "No", "Limited", "Stateless"],
        ["FreqSig [22]", "TIFS '26", "No", "No", "Limited", "Stateless"],
        ["AlignIns [36]", "CVPR '25", "No", "No", "Limited", "Stateless"],
        ["LASA [37]", "WACV '25", "No", "No", "Limited", "Stateless"],
        ["MASA [38]", "WACV '25", "No", "No", "Limited", "Stateless"],
        ["FedCon [9]", "IoT-J '25", "No", "No", "Partial", "Stateless"],
        ["EmbdMAC [29]", "TDSC '25", "No", "Static", "None", "Trace only"],
        ["RatchetGuard-FL", "This work", "FIPS", "SRHT", "Re-attest", "1-rd+Spec"],
    ],
    col_widths_in=[0.91, 0.53, 0.34, 0.50, 0.54, 0.60],
    font_pt=5.85,
    align_cols=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER]*5
)

# -------- III. SYSTEM & THREAT MODEL --------
add_section_heading(doc, "III. System Model, Threat Model, and Problem Formulation")
add_body(doc,
    "Consider a synchronous cross-silo/cross-device IoT or IoMT FL deployment with N = 20 registered edge clients "
    "C = {1, …, N} and a semi-trusted honest-but-curious edge coordinator (server). In round t ∈ {1, …, T}, each active "
    "client i trains a local classifier parameterized by w ∈ ℝᵈ (d = 1,217 for WUSTL-EHMS-2020; d = 3,105–3,201 for TON_IoT "
    "depending on seed-aligned categorical encoding) on non-IID private data Dᵢ partitioned via Dirichlet(α = 0.5) and "
    "uploads its model update Δwᵢ⁽ᵗ⁾ = wᵢ⁽ᵗ⁾ − w⁽ᵗ⁾. Clients authenticate during enrollment using NIST FIPS 204 ML-DSA-65 "
    "identity keys [2] and maintain pairwise post-quantum sessions established via NIST FIPS 203 ML-KEM-768 [1]."
)
add_body(doc,
    "Threat Model. A computationally bounded (including quantum-capable) adversary controls a fraction β ∈ {0.10, 0.20, 0.25} "
    "of clients beginning at hijack round t_h = 15, reflecting delayed credential compromise after honest participation. "
    "Two adversarial modes are modeled: (1) S1 Cloned-Key Hijack, where the adversary steals a client's enrollment material "
    "and sends poisoned (sign-flipped/scaled) updates from a forked or stale ratchet state without the legitimate evolving "
    "chain key; and (2) S2 Stealthy Synchronized Hijack, where the adversary compromises the live device in-memory, keeps "
    "the ratchet sequence synchronized (resync = 0), and injects poisoned gradients intended to mimic benign variance. "
    "Under S3 Benign Sleep/Churn, 0% of clients are malicious, 30% drop out per round (IoMT duty cycling), and 2% of active "
    "transmissions experience benign packet-loss desynchronization."
)
add_body(doc,
    "Defense Objectives. The protocol must minimize Time-to-Isolation (TTI, rounds from t_h until compromised client "
    "weight stays below quarantine threshold τ), keep Post-Hijack Attack Success Rate (ASR) low, preserve final Macro-F1 "
    "utility, maintain low benign FPR (counting single-round false quarantines of honest clients divided by total honest "
    "active client-rounds), and keep per-round cryptographic and server latency practical for IoT edge gateways."
)

# -------- IV. METHOD --------
add_section_heading(doc, "IV. The RatchetGuard-FL (MRD-Guard) Framework")

p_f1 = doc.add_paragraph()
set_para_spacing(p_f1, before=2.0, after=1.0, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
p_f1.add_run().add_picture(os.path.join(FIG_DIR, "fig1_architecture.png"), width=Inches(3.40))
add_caption(doc, "Fig. 1. RatchetGuard-FL (MRD-Guard) cross-layer architecture coupling PQ double-ratchet key evolution, keyed SRHT update fingerprints, hinged spectral discontinuity scoring, quadratic trust reset, and selective ML-DSA-65 re-attestation.")

add_subsection_heading(doc, "A. Continuous Post-Quantum Double-Ratchet State")
add_body(doc,
    "Each client i shares an evolving root key rᵢ⁽ᵗ⁾ with the server. Every K_dh rounds (or on re-attestation), "
    "an ML-KEM-768 encapsulation yields a fresh shared secret ssᵢ⁽ᵗ⁾ ∈ {0,1}²⁵⁶; between KEM steps, a symmetric KDF "
    "ratchet advances the chain key via SHAKE256, ensuring forward secrecy and post-compromise security:"
)
# Eq (1) — clean non-empty bases
add_omml_equation(doc,
    msubsup(mr("r", True, sz=14), mr("i", sz=11), mr("(t)", sz=11)) + mr(" = H(", sz=14) +
    msubsup(mr("r", True, sz=14), mr("i", sz=11), mr("(t−1)", sz=11)) + mr(" ‖ ", sz=14) +
    msubsup(mr("ss", True, sz=14), mr("i", sz=11), mr("(t)", sz=11)) + mr(" ‖ t)", sz=14), "1")

add_body(doc,
    "where H(·) denotes SHAKE256. From rᵢ⁽ᵗ⁾, client and server derive a per-round MAC tag τᵢ⁽ᵗ⁾ and a keyed "
    "permutation/sign seed πᵢ⁽ᵗ⁾. A ratchet mismatch flag sᵢ⁽ᵗ⁾ ∈ {0,1} is raised immediately whenever the submitted "
    "sequence counter or tag fails verification against the server's expected state:"
)
# Eq (2)
add_omml_equation(doc,
    msubsup(mr("s", True, sz=14), mr("i", sz=11), mr("(t)", sz=11)) + mr(" = 𝟙[", sz=14) +
    msubsup(mr("τ̂", True, sz=14), mr("i", sz=11), mr("(t)", sz=11)) + mr(" ≠ ", sz=14) +
    msubsup(mr("τ", True, sz=14), mr("i", sz=11), mr("(t)", sz=11)) + mr(" ∨ seq", sz=14) +
    mr("ᵢ ≠ t]", sz=14), "2")

add_subsection_heading(doc, "B. Keyed SRHT Update-Fingerprint Projection")
add_body(doc,
    "To detect model-update tampering or replay without transmitting O(d) extra metadata, client i computes a compact "
    "m-dimensional (m = 64) keyed Subsampled Randomized Hadamard Transform (SRHT) projection of its update Δwᵢ⁽ᵗ⁾ "
    "using a random diagonal Rademacher matrix D(πᵢ⁽ᵗ⁾) ∈ {−1,+1}ᵖ and subsampling matrix P(πᵢ⁽ᵗ⁾) ∈ ℝ^{m×p} "
    "(zero-padded to p = 2^⌈log₂ d⌉):"
)
# Eq (3)
add_omml_equation(doc,
    msubsup(mr("f", True, sz=13), mr("i", sz=10), mr("(t)", sz=10)) + mr("=", sz=13) +
    msqrt(mfrac(mr("p", sz=12), mr("m", sz=12))) + mr("·P(", sz=13) +
    msubsup(mr("π", sz=13), mr("i", sz=10), mr("(t)", sz=10)) + mr(")", sz=13) +
    msub(mr("H", sz=13), mr("p", sz=10)) + mr("D(", sz=13) +
    msubsup(mr("π", sz=13), mr("i", sz=10), mr("(t)", sz=10)) + mr(")Δ", sz=13) +
    msubsup(mr("w", True, sz=13), mr("i", sz=10), mr("(t)", sz=10)), "3")
add_body(doc,
    "Here H_p is the normalized Walsh–Hadamard matrix executed via Fast Walsh–Hadamard Transform (FWHT) in O(p log p) "
    "time. The server recomputes f̂ᵢ⁽ᵗ⁾ from the received Δwᵢ⁽ᵗ⁾ and verifies ‖fᵢ⁽ᵗ⁾ − f̂ᵢ⁽ᵗ⁾‖₂ ≤ ε_proj."
)

add_subsection_heading(doc, "C. Hinged MAD Spectral Discontinuity Scoring")
add_body(doc,
    "For stealthy synchronized hijackers (sᵢ⁽ᵗ⁾ = 0), RatchetGuard-FL measures directional and energy drift in the "
    "projected fingerprint space. Let m⁽ᵗ⁾ = median_{j∈Aₜ}(fⱼ⁽ᵗ⁾) be the coordinate-wise median of active clients Aₜ, "
    "and let eᵢ⁽ᵗ⁾ = ‖fᵢ⁽ᵗ⁾ − m⁽ᵗ⁾‖₂ denote client i's residual distance. To prevent benign non-IID drift from "
    "triggering false alarms, the server applies a robust median-absolute-deviation (MAD) z-score with hinge threshold κ:"
)
# Eq (4)
add_omml_equation(doc,
    msubsup(mr("z", True, sz=12), mr("i", sz=9), mr("(t)", sz=9)) + mr(" = ", sz=12) +
    mfrac(
        msubsup(mr("e", True, sz=12), mr("i", sz=9), mr("(t)", sz=9)) + mr(" − med(e)", sz=11),
        mr("1.4826·MAD(e) + ε", sz=11)
    ), "4")
# Eq (5)
add_omml_equation(doc,
    msub(mr("D", True, sz=13), mr("spec,i", sz=10)) + mr(" = max(0,", sz=13) +
    msubsup(mr("z", True, sz=13), mr("i", sz=10), mr("(t)", sz=10)) + mr("−κ) + ", sz=13) +
    msub(mr("λ", sz=13), mr("cos", sz=10)) + mr("(1−cos(fᵢ,m))", sz=13), "5")
add_body(doc,
    "where κ = 3.0 (selected strictly on validation data), ε = 10⁻⁸ prevents division by zero, and λ_cos balances "
    "angular deviation. Unhinged z-scores in preliminary ablations caused excessive benign false alarms under α = 0.5 "
    "Dirichlet heterogeneity; introducing hinge κ = 3.0 isolates heavy-tail poisoning anomalies while keeping honest "
    "clients near zero penalty."
)

add_subsection_heading(doc, "D. Quadratic Reputation Reset, Quarantine, and Re-Attestation")
add_body(doc,
    "Client i maintains a bounded reputation score Rᵢ⁽ᵗ⁾ ∈ [0, 1] initialized to Rᵢ⁽⁰⁾ = 1.0. Unlike slow EMA decay, "
    "RatchetGuard-FL applies an immediate hard reset upon ratchet failure (sᵢ⁽ᵗ⁾ = 1) and a quadratic penalty proportional "
    "to spectral discontinuity otherwise, with gradual recovery λ_d for clean rounds:"
)
# Eq (6)
add_omml_equation(doc,
    msubsup(mr("R", True, sz=13), mr("i", sz=10), mr("(t)", sz=10)) + mr(" = 0 if ", sz=13) +
    msubsup(mr("s", True, sz=13), mr("i", sz=10), mr("(t)", sz=10)) + mr("=1; else [", sz=13) +
    msub(mr("λ", sz=13), mr("d", sz=10)) + mr("Rᵢ", sz=13) + mr("+(1−", sz=13) +
    msub(mr("λ", sz=13), mr("d", sz=10)) + mr(")−η", sz=13) +
    msup(msub(mr("D", True, sz=13), mr("spec,i", sz=10)), mr("2", sz=10)) + mr("]₀¹", sz=13), "6")
add_body(doc,
    "Whenever Rᵢ⁽ᵗ⁾ < τ (frozen τ = 0.70, η = 0.45, λ_d = 0.50), client i enters a one-round quarantine and is excluded "
    "from aggregation for round t. Rather than imposing a permanent ban—which destroys utility under benign IoMT packet "
    "loss—the server issues an ML-DSA-65 re-attestation challenge (FIPS 204: pk = 1,952 B, sig = 3,309 B) [2]. "
    "A legitimate sleeping or desynchronized device completes the challenge and re-establishes a fresh ML-KEM-768 ratchet "
    "root key; a cloned-key attacker lacking the hardware-bound long-term ML-DSA-65 signing key fails re-attestation and "
    "remains excluded. Active non-quarantined updates Q̄ₜ = {i ∈ Aₜ : Rᵢ⁽ᵗ⁾ ≥ τ} are aggregated with normalized trust weights:"
)
# Eq (7)
add_omml_equation(doc,
    msup(mr("w", True, sz=13), mr("(t+1)", sz=10)) + mr(" = ", sz=13) +
    msup(mr("w", True, sz=13), mr("(t)", sz=10)) + mr(" + ", sz=13) +
    mfrac(mr("∑ᵢ∈Q̄ₜ Rᵢ⁽ᵗ⁾ Δwᵢ⁽ᵗ⁾", sz=12), mr("∑ᵢ∈Q̄ₜ Rᵢ⁽ᵗ⁾ + ε", sz=12)), "7")

# Algorithm 1 Box — strictly fixed width 3.42 in
p_alg_t = doc.add_paragraph()
set_para_spacing(p_alg_t, before=3.0, after=0.8, line=0.95)
p_alg_t.paragraph_format.keep_with_next = True
rat = p_alg_t.add_run("Algorithm 1: RatchetGuard-FL Server Round t")
set_font(rat, size_pt=7.6, bold=True)

alg_tbl = doc.add_table(rows=1, cols=1)
alg_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
alg_tbl.autofit = False
ac = alg_tbl.cell(0, 0)
ac._tc.get_or_add_tcPr().append(parse_xml(
    f'<w:tcBorders {nsdecls("w")}>'
    '<w:top w:val="single" w:sz="6" w:color="000000"/>'
    '<w:bottom w:val="single" w:sz="6" w:color="000000"/>'
    '<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>'
))
ac._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
alg_lines = [
    "In: {(Δwᵢ, fᵢ, τᵢ, seqᵢ)}ᵢ∈Aₜ; frozen (τ,η,κ,λ_d,m)",
    "1: for each client i ∈ Aₜ do",
    "2:   Advance rᵢ⁽ᵗ⁾ via Eq.(1); derive πᵢ, τ̂ᵢ",
    "3:   sᵢ ← 𝟙[τ̂ᵢ ≠ τᵢ ∨ seqᵢ ≠ t]   // Eq.(2)",
    "4:   f̂ᵢ ← FWHT(Δwᵢ, πᵢ); if ‖fᵢ−f̂ᵢ‖₂>ε: sᵢ←1",
    "5: Compute med, MAD, D_spec,i via Eqs.(4)–(5)",
    "6: for each client i ∈ Aₜ do",
    "7:   Update Rᵢ⁽ᵗ⁾ via Eq.(6) (0 if sᵢ=1)",
    "8:   if Rᵢ⁽ᵗ⁾ < τ: quarantine; ML-DSA-65 re-attest",
    "9: Aggregate Q̄ₜ={i:Rᵢ≥τ} via Eq.(7); return w⁽ᵗ⁺¹⁾",
]
for k, ln in enumerate(alg_lines):
    pa = ac.paragraphs[0] if k == 0 else ac.add_paragraph()
    set_para_spacing(pa, before=0.25, after=0.25, line=0.95)
    rl = pa.add_run(ln)
    set_font(rl, name="Consolas", size_pt=6.05, bold=(k==0))
enforce_fixed_table_widths(alg_tbl, [3.42])

add_subsection_heading(doc, "E. Theoretical Guarantees and Complexity")
add_rich_body(doc, [
    ("Theorem 1 (Epoch-Bounded Cloned-Key Detection). ", True, False),
    ("Assuming SHAKE256 behaves as a pseudorandom function (PRF) and ML-KEM-768 satisfies IND-CCA2 security [1], any "
     "adversary possessing only a cloned stale root key rᵢ⁽ᵗʰ⁻¹⁾ without the current chain state fails Eq. (2) at the "
     "first post-hijack round t_h with probability at least 1 − 2⁻λ_sec − Adv^IND-CCA2_KEM, achieving TTI ≤ 1 round.", False, False)
], indent=0.10, after=1.6, size_pt=9.55, line=1.10)
add_rich_body(doc, [
    ("Proof sketch. ", False, True),
    ("Because Eq. (1) folds round index t and fresh secret ssᵢ⁽ᵗ⁾ into SHAKE256, predicting τᵢ⁽ᵗʰ⁾ without rᵢ⁽ᵗʰ⁾ "
     "reduces to distinguishing the PRF output from random (advantage ≤ 2⁻λ_sec for λ_sec = 256) or breaking ML-KEM-768. "
     "A mismatch sets sᵢ⁽ᵗʰ⁾ = 1, triggering Rᵢ⁽ᵗʰ⁾ = 0 < τ in Eq. (6) and immediate quarantine within one round. ∎", False, False)
], indent=0.10, after=2.0, size_pt=9.4, line=1.09)

add_rich_body(doc, [
    ("Theorem 2 (Keyed SRHT Projection Fidelity). ", True, False),
    ("For fixed distortion ε_JL ∈ (0,1), failure probability δ_JL ∈ (0,1), and m = Ω(ε_JL⁻² log(|Aₜ|/δ_JL)), the keyed "
     "SRHT projection in Eq. (3) preserves pairwise update distances up to (1 ± ε_JL) with probability ≥ 1 − δ_JL:", False, False)
], indent=0.10, after=0.8, size_pt=9.55, line=1.10)
# Eq (8)
add_omml_equation(doc,
    mr("(1−ε_JL)‖Δwᵢ−Δwⱼ‖² ≤ ‖fᵢ−fⱼ‖² ≤ (1+ε_JL)‖Δwᵢ−Δwⱼ‖²", sz=10), "8")
add_rich_body(doc, [
    ("Proof sketch. ", False, True),
    ("By the randomized Hadamard flattening lemma, H_p D spreads coordinate energy uniformly with coherence "
     "O(√(log(p|Aₜ|)/p)) with high probability. Applying the subsampled Johnson–Lindenstrauss lemma yields Eq. (8), "
     "ensuring that large poisoning perturbations remain separated from honest updates in ℝ^m. ∎", False, False)
], indent=0.10, after=2.0, size_pt=9.4, line=1.09)

add_rich_body(doc, [
    ("Theorem 3 (Bounded Convergence Under Quarantine). ", True, False),
    ("Under L-smooth local losses, bounded honest gradient variance σ², and malicious fraction β < 0.5, if surviving "
     "malicious weight satisfies α_mal⁽ᵗ⁾ = ∑_{i∈M∩Q̄ₜ} R̃ᵢ⁽ᵗ⁾ ≤ γ_max and poisoned update norm is bounded by G_max, "
     "then trust-weighted SGD (Eq. (7)) with step size η_g = 1/(L√T) satisfies:", False, False)
], indent=0.10, after=0.8, size_pt=9.55, line=1.10)
# Eq (9)
add_omml_equation(doc,
    mfrac(mr("1", sz=11), mr("T", sz=11)) + mr("∑𝔼[‖∇F(w⁽ᵗ⁾)‖²] ≤ ", sz=11) +
    mfrac(mr("2L(F₁−F*)+σ²", sz=10), msqrt(mr("T", sz=10))) +
    mr(" + 2γ_max²·G_max²", sz=11), "9")
add_rich_body(doc, [
    ("Proof sketch. ", False, True),
    ("Standard L-smooth descent gives 𝔼[F(w⁽ᵗ⁺¹⁾) − F(w⁽ᵗ⁾)] ≤ −(η_g/2)‖∇F(w⁽ᵗ⁾)‖² + (η_g/2)‖b⁽ᵗ⁾‖² + (Lη_g²/2)σ², "
     "where the aggregation bias satisfies ‖b⁽ᵗ⁾‖ ≤ 2α_mal⁽ᵗ⁾ G_max. Telescoping over t = 1,…,T yields Eq. (9); "
     "because Eq. (6) drives α_mal⁽ᵗ⁾ → 0 within TTI rounds, asymptotic bias vanishes for cloned-key attacks. ∎", False, False)
], indent=0.10, after=2.0, size_pt=9.4, line=1.09)

add_body(doc,
    "Complexity. On each client, SHAKE256 ratcheting takes O(1) time (0.992 µs measured locally) and keyed FWHT takes "
    "O(p log p) time (0.135 ms for d = 2,048, m = 64). On the server, median/MAD scoring and trust updates take O(|Aₜ|m) "
    "time, plus O(|Aₜ|d) for weighted aggregation. Extra upload bandwidth per round is only m = 64 floats (256 B in float32) "
    "plus a 32 B tag—negligible compared to Δwᵢ⁽ᵗ⁾—while ML-DSA-65 (3,309 B signature) is invoked solely upon quarantine."
)

# -------- V. EXPERIMENTS --------
add_section_heading(doc, "V. Experimental Setup and Evaluation")
add_subsection_heading(doc, "A. Datasets, Preprocessing, and Implementation Environment")
add_body(doc,
    "All experiments use two real-world IoT/IoMT intrusion-detection benchmarks: (1) WUSTL-EHMS-2020 (16,318 rows, 45 "
    "columns; 14,272 normal, 2,046 attack [1,124 spoofing, 922 data alteration], zero missing values), split into "
    "train/val/test = (11,422 / 1,632 / 3,264) × 36 standardized features after removing identifiers and leak-prone "
    "fields (Dir, SrcAddr, DstAddr, Sport, Dport, SrcMac, DstMac, Packet_num, SrcGap, DstGap, DIntPktAct, dMinPktSz, "
    "Trans, Attack Category, Label); and (2) TON_IoT network telemetry (train_test_network.csv, 211,043 rows, 44 columns; "
    "161,043 attack across 9 classes, 50,000 normal, no per-device ID column), evaluated on a stratified 40,000-row "
    "subsample split into train/val/test = (28,002 / 4,001 / 8,000) × 95 signed-log1p-transformed features after dropping "
    "high-cardinality/identifier strings (src_ip, dst_ip, src_port, dst_port, dns_query, ssl_subject, ssl_issuer, "
    "http_uri, http_user_agent, weird_addl, label, type). Both datasets are partitioned across N = 20 clients using "
    "Dirichlet(α = 0.5) non-IID sampling."
)
add_body(doc,
    "Environment Disclosure. Experiments executed in an offline Linux VM (2 CPU cores, 7.8 GiB RAM, Python 3.11.2, "
    "NumPy 2.1.3, SciPy 1.15.2) without PyTorch, scikit-learn, or liboqs installed. All defenses share an identical "
    "two-layer NumPy MLP (hidden dim = 32; 1,217 params on WUSTL-EHMS-2020; 3,105–3,201 on TON_IoT), SGD learning rate, "
    "and T = 35 rounds across five seeds {42, 43, 44, 45, 46}. Symmetric ratcheting (SHAKE256) and SRHT (FWHT) were "
    "benchmarked locally; ML-KEM-768 and ML-DSA-65 primitive sizes and microcontroller timings are cited from NIST "
    "FIPS 203/204 [1], [2] and published hardware measurements [4], [17] rather than simulated as native liboqs timings."
)

add_subsection_heading(doc, "B. Validation-Only Hyperparameter Freezing and Baselines")
add_body(doc,
    "Hyperparameters were tuned strictly on the WUSTL-EHMS-2020 validation split (seed 42) over a 6-point grid "
    "(τ ∈ {0.70, 0.85, 1.00}, η ∈ {0.45, 0.60}, κ = 3.0, λ_d = 0.50). The highest-scoring tuple—τ = 0.70, η = 0.45, "
    "κ = 3.0, λ_d = 0.50 (val Macro-F1 = 0.8492, clone TTI = 1.50, stealth TTI = 6.00, FPR = 0.0894)—was frozen before "
    "all final test runs. Six recent baselines were faithfully re-implemented in NumPy under identical model capacity: "
    "Rahmati-EMA [3], PriRoAgg [21], AlignIns [36], LASA [37], MASA [38], and FLTrust."
)

add_subsection_heading(doc, "C. Primary Results: Cloned-Key and Stealthy Hijack (S1 & S2)")
add_body(doc,
    "Table II and Fig. 2 summarize S1 (20% cloned-key hijack) and S2 (20% stealthy synchronized hijack). On S1, "
    "RatchetGuard-FL achieves the lowest TTI on both datasets: 1.15 ± 0.49 rounds on WUSTL-EHMS-2020 (7.1× faster than "
    "Rahmati-EMA at 8.15 ± 1.97, 9.3× faster than PriRoAgg at 10.70 ± 1.19, and 12.4× faster than FLTrust at 14.25 ± 6.40) "
    "and 0.95 ± 0.21 rounds on TON_IoT (13.1× faster than Rahmati-EMA at 12.45 ± 1.23, 21.0× faster than PriRoAgg and "
    "FLTrust at 19.95 ± 2.35). Non-parametric two-sided Mann–Whitney U tests (n = 20 hijacked client instances across 5 "
    "seeds) confirm statistically significant, large-effect superiority on TON_IoT against every baseline (Cliff's "
    "δ ∈ [−1.00, −0.46], all p ≤ 0.0074) and on WUSTL-EHMS-2020 against Rahmati-EMA (p = 5.59×10⁻⁵, δ = −0.74), "
    "PriRoAgg (p = 0.0092, δ = −0.48), MASA (p = 0.0221, δ = −0.39), and FLTrust (p = 3.23×10⁻⁴, δ = −0.65). "
    "Crucially, while LASA and MASA achieve competitive TTI on S1 (1.50–2.40 rounds), they trigger 2.4×–6.5× higher "
    "benign FPR (9.16%–21.10% vs. RatchetGuard-FL's 1.72%–3.83%)."
)

add_caption(doc, "TABLE II. S1 CLONED-KEY AND S2 STEALTHY HIJACK (20% COMPROMISED, 5 SEEDS, MEAN ± SD)", is_table=True)
t2 = doc.add_table(rows=1, cols=7)
rows_t2 = []
for ds, ds_lbl in [("WUSTL-EHMS-2020", "W"), ("TON_IoT", "T")]:
    for m, m_lbl in [("mrd_guard","RatchetGuard"),("lasa","LASA"),("masa","MASA"),("rahmati_ema","Rahmati"),
                     ("priroagg","PriRoAgg"),("alignins","AlignIns"),("fltrust","FLTrust")]:
        rows_t2.append([
            f"{m_lbl} ({ds_lbl})",
            fmt_ms(ds, "cloned_hijack", 0.2, m, "tti_mean", 2),
            fmt_ms(ds, "stealthy_hijack", 0.2, m, "tti_mean", 2),
            f"{agg(ds,'cloned_hijack',0.2,m,'asr_post_mean')[0]:.3f}",
            f"{agg(ds,'cloned_hijack',0.2,m,'macro_f1_final')[0]:.3f}",
            f"{agg(ds,'cloned_hijack',0.2,m,'benign_fpr')[0]*100:.1f}",
            f"{agg(ds,'cloned_hijack',0.2,m,'server_ms_per_round')[0]:.2f}",
        ])
style_ieee_table(
    t2,
    headers=["Method (DS)", "S1 TTI↓", "S2 TTI↓", "ASR", "F1↑", "FPR%", "Srv ms"],
    rows=rows_t2,
    col_widths_in=[0.84, 0.56, 0.56, 0.36, 0.36, 0.36, 0.38],
    font_pt=5.85,
    align_cols=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER]*6
)

p_f2 = doc.add_paragraph()
set_para_spacing(p_f2, before=2.5, after=0.8, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
p_f2.add_run().add_picture(os.path.join(FIG_DIR, "fig2_tti_comparison.png"), width=Inches(3.40))
add_caption(doc, "Fig. 2. Time-to-Isolation (TTI, rounds; mean ± SD, 5 seeds) across seven defenses under S1 (cloned-key hijack, 20%) and S2 (stealthy synchronized hijack, 20%) on (a) WUSTL-EHMS-2020 and (b) TON_IoT.")

add_body(doc,
    "On S2 (stealthy synchronized hijack, where the adversary keeps the ratchet state valid), RatchetGuard-FL relies "
    "solely on its hinged spectral detector and still cuts TTI on TON_IoT to 5.75 ± 1.12 rounds versus 14.25 ± 1.16 "
    "for Rahmati-EMA and 17.85–19.95 for AlignIns, PriRoAgg, and FLTrust. On WUSTL-EHMS-2020, S2 TTI is 9.65 ± 4.93 "
    "(comparable to Rahmati-EMA's 10.40 and PriRoAgg's 10.70, though slower than LASA's 5.60 and MASA's 8.30)—an "
    "honest reflection of the precision-recall trade-off chosen by κ = 3.0 to suppress benign false alarms. Fig. 3 "
    "illustrates Macro-F1 trajectories across rounds 1–35, confirming rapid stability after hijack onset at round 15."
)

p_f3 = doc.add_paragraph()
set_para_spacing(p_f3, before=2.0, after=0.8, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
p_f3.add_run().add_picture(os.path.join(FIG_DIR, "fig3_trajectories.png"), width=Inches(3.40))
add_caption(doc, "Fig. 3. Mean Macro-F1 trajectories (5 seeds; ±1 SD band shaded for RatchetGuard-FL) under S1 cloned-key hijack (20%) injected at round 15 on (a) WUSTL-EHMS-2020 and (b) TON_IoT.")

add_body(doc,
    "Sweeping compromised fraction β ∈ {0.10, 0.20, 0.25} on WUSTL-EHMS-2020 demonstrates invariance: RatchetGuard-FL "
    "maintains TTI = 0.90 ± 0.22 (β = 0.10), 1.15 ± 0.49 (β = 0.20), and 1.04 ± 0.43 (β = 0.25), with Macro-F1 "
    "0.8193–0.8199 and benign FPR 3.71%–3.83%."
)

add_subsection_heading(doc, "D. Benign Sleep/Churn (S3) and Ablation Study (S4)")
add_body(doc,
    "Fig. 4(a) reports benign FPR under S3 (30% round dropout, 2% benign packet-loss desync, 0% attackers). "
    "RatchetGuard-FL holds FPR to 8.03 ± 2.49% on WUSTL-EHMS-2020 (Macro-F1 = 0.8199) and 9.92 ± 7.27% on TON_IoT "
    "(Macro-F1 = 0.9796), outperforming PriRoAgg (27.69% / 19.79%), LASA (23.60% / 25.96%), AlignIns (22.49% / 23.32%), "
    "and MASA (13.16% / 13.37%). Rahmati-EMA achieves lower S3 FPR (6.87% / 0.04%) precisely because its slow EMA "
    "decay reacts sluggishly to genuine attacks (S1 TTI = 8.15–12.45). Table III and Fig. 4(b) dissect each "
    "component of RatchetGuard-FL under S4 (20% cloned-key hijack). Ratchet-only catches cloned keys instantly "
    "(TTI = 1.00, FPR = 0.00%) but offers zero protection against S2 synchronized hijackers; removing the ratchet "
    "(spectral-only) degrades TTI to 6.70 / 2.55 rounds. Replacing quadratic reset with plain quadratic (no hard reset) "
    "or EMA decay worsens TTI to 3.25–3.85 and 7.65–8.20 rounds, respectively, while removing SRHT degrades TTI to "
    "6.40 / 2.95 rounds."
)

add_caption(doc, "TABLE III. S4 ABLATION STUDY (20% CLONED-KEY HIJACK, 5 SEEDS, MEAN)", is_table=True)
t3 = doc.add_table(rows=1, cols=7)
rows_t3 = []
for m, m_lbl in [("mrd_guard","RatchetGuard (Full)"),("abl_ratchet_only","Ratchet only"),
                 ("abl_spectral_only","Spectral only"),("abl_plain_quad","Plain quadratic"),
                 ("abl_ema_decay","EMA decay"),("abl_no_srht","No SRHT")]:
    rows_t3.append([
        m_lbl,
        f"{agg('WUSTL-EHMS-2020','cloned_hijack',0.2,m,'tti_mean')[0]:.2f}",
        f"{agg('WUSTL-EHMS-2020','cloned_hijack',0.2,m,'benign_fpr')[0]*100:.2f}",
        f"{agg('WUSTL-EHMS-2020','cloned_hijack',0.2,m,'macro_f1_final')[0]:.4f}",
        f"{agg('TON_IoT','cloned_hijack',0.2,m,'tti_mean')[0]:.2f}",
        f"{agg('TON_IoT','cloned_hijack',0.2,m,'benign_fpr')[0]*100:.2f}",
        f"{agg('TON_IoT','cloned_hijack',0.2,m,'macro_f1_final')[0]:.4f}",
    ])
style_ieee_table(
    t3,
    headers=["Variant", "W-TTI", "W-FPR%", "W-F1", "T-TTI", "T-FPR%", "T-F1"],
    rows=rows_t3,
    col_widths_in=[0.96, 0.39, 0.42, 0.43, 0.39, 0.41, 0.42],
    font_pt=5.85,
    align_cols=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER]*6
)

p_f4 = doc.add_paragraph()
set_para_spacing(p_f4, before=2.0, after=0.8, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
p_f4.add_run().add_picture(os.path.join(FIG_DIR, "fig4_fpr_ablation.png"), width=Inches(3.40))
add_caption(doc, "Fig. 4. (a) Benign FPR under S3 (30% dropout, 2% benign desync) across seven defenses. (b) S4 ablation study mapping TTI vs. benign FPR (solid: WUSTL-EHMS-2020, faded: TON_IoT; lower-left is optimal).")

add_subsection_heading(doc, "E. Systems Overhead, Statistical Tests, and Validation Grid")
add_body(doc,
    "Table IV pairs locally measured microbenchmarks (offline VM, peak RSS 515.93 MB, total 330-run wall time 205.53 s) "
    "with published NIST FIPS 203/204 parameter sizes and microcontroller timings. Server aggregation takes 3.68 ms/round "
    "(WUSTL) and 5.28 ms/round (TON_IoT)—faster than LASA on TON_IoT (10.61 ms/round) and comparable to AlignIns "
    "(3.83 ms/round). Re-attestation triggers averaged 106.8 (WUSTL) and 93.4 (TON) across 35 rounds under 20% cloned "
    "hijacking, falling to 22.4 and 21.2 under S2. Tables V and VI provide the full Mann–Whitney U test statistics "
    "and validation-only hyperparameter grid, respectively."
)

add_caption(doc, "TABLE IV. SYSTEMS OVERHEAD: LOCAL MEASUREMENTS & CITED FIPS 203/204 BENCHMARKS", is_table=True)
t4 = doc.add_table(rows=1, cols=4)
style_ieee_table(
    t4,
    headers=["Primitive / Metric", "Size / Dim.", "Latency / Cost", "Source"],
    rows=[
        ["SHAKE256 KDF ratchet", "32 B root", "0.992 µs", "Local VM"],
        ["Keyed SRHT (FWHT)", "d=2048, m=64", "0.135 ms", "Local VM"],
        ["Server agg. (WUSTL / TON)", "d=1217 / 3169", "3.68 / 5.28 ms", "Local VM"],
        ["ML-KEM-768 (ek/dk/c/ss)", "1184/2400/1088/32 B", "42–47 µs (AVX2)*", "FIPS 203 [1]"],
        ["ML-KEM-768 (RP2040)", "17.7 KB RAM", "56.6 ms / 4.48 mJ", "Lit. [4]"],
        ["ML-DSA-65 (pk / sig)", "1952 / 3309 B", "256.6 ms avg (M0+)", "FIPS 204 [2],[4]"],
    ],
    col_widths_in=[1.10, 0.85, 0.84, 0.63],
    font_pt=5.8,
    align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER]
)

add_caption(doc, "TABLE V. MANN–WHITNEY U TESTS & CLIFF'S δ ON S1 TTI (RATCHETGUARD-FL VS. BASELINES, n=20)", is_table=True)
t5 = doc.add_table(rows=1, cols=6)
rows_t5 = []
for b_key, b_lbl in [("rahmati_ema","Rahmati-EMA"),("priroagg","PriRoAgg"),("alignins","AlignIns"),
                     ("lasa","LASA"),("masa","MASA"),("fltrust","FLTrust")]:
    sw = stats_tti["WUSTL-EHMS-2020"][b_key]
    st = stats_tti["TON_IoT"][b_key]
    rows_t5.append([b_lbl, f"{sw['U_two']:.1f}", f"{sw['p_two_sided']:.2e}", f"{sw['cliffs_delta']:.3f}",
                    f"{st['p_two_sided']:.2e}", f"{st['cliffs_delta']:.3f}"])
style_ieee_table(
    t5,
    headers=["Baseline", "W-U", "W-p (2-s)", "W-δ", "T-p (2-s)", "T-δ"],
    rows=rows_t5,
    col_widths_in=[0.80, 0.42, 0.62, 0.46, 0.62, 0.50],
    font_pt=5.85,
    align_cols=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER]*5
)

add_caption(doc, "TABLE VI. VALIDATION-ONLY HYPERPARAMETER GRID (WUSTL-EHMS-2020, SEED 42)", is_table=True)
t6 = doc.add_table(rows=1, cols=6)
rows_t6 = []
for g in val_sel["grid"]:
    tag = "★ " if (abs(g["tau"]-0.7)<1e-6 and abs(g["eta"]-0.45)<1e-6) else ""
    rows_t6.append([f"{tag}({g['tau']:.2f}, {g['eta']:.2f})", f"{g['val_f1']:.4f}", f"{g['val_tti_clone']:.2f}",
                    f"{g['val_tti_stealth']:.2f}", f"{g['val_fpr']*100:.2f}", f"{g['score']:.4f}"])
style_ieee_table(
    t6,
    headers=["(τ, η)", "Val F1", "Clone TTI", "Stlth TTI", "FPR %", "Score"],
    rows=rows_t6,
    col_widths_in=[0.78, 0.53, 0.54, 0.54, 0.48, 0.55],
    font_pt=5.85,
    align_cols=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER]*5
)

# -------- VI. DISCUSSION & LIMITATIONS --------
add_section_heading(doc, "VI. Discussion and Limitations")
add_body(doc,
    "The empirical evidence reveals a sharp complementarity between cryptographic state binding and statistical "
    "filtering. Stateless norm/alignment filters (AlignIns, LASA, PriRoAgg, MASA) must guess attacker intent from "
    "gradient geometry alone, forcing a harsh trade-off between slow detection and high benign FPR under non-IID IoMT "
    "churn. RatchetGuard-FL decouples the two threats: continuous double-ratchet verification eliminates cloned-key "
    "Sybil injection in ~1 round with negligible false alarms, leaving the hinged MAD spectral detector calibrated "
    "conservatively (κ = 3.0) to catch stealthy in-memory hijackers without alienating sleeping honest nodes. "
    "Three grouped limitations bound the current study:"
)
lims = [
    ("1) Simulation Environment and PQC Execution: ",
     "Because the offline evaluation VM lacked liboqs, PyTorch, and scikit-learn, neural training and baselines were "
     "implemented in NumPy with a compact 2-layer MLP (1,217–3,201 parameters), and ML-KEM-768/ML-DSA-65 costs were "
     "taken from FIPS 203/204 specifications and published hardware studies rather than native liboqs execution on "
     "physical IoMT motes."),
    ("2) Dataset Partitioning and Stealthy-Hijack Sensitivity: ",
     "TON_IoT lacks a per-device identifier column, requiring synthetic Dirichlet(α = 0.5) partitioning of a stratified "
     "40,000-row subsample; real-world device-level telemetry may exhibit stronger temporal drift. Moreover, under "
     "in-memory S2 stealthy hijacks on WUSTL-EHMS-2020 (where the adversary bypasses ratchet mismatch), RatchetGuard-FL's "
     "TTI (9.65 ± 4.93) trails LASA (5.60 ± 5.02) and MASA (8.30 ± 4.53), illustrating the precision–recall boundary "
     "of κ = 3.0."),
    ("3) Scalability and Asynchronous Churn: ",
     "Experiments fixed N = 20 synchronous clients and single-round quarantine; extending RatchetGuard-FL to "
     "hundreds of asynchronous edge nodes, deep convolutional/transformer backbones, and adaptive adversaries who "
     "co-optimize stealthy poisoning below κ = 3.0 remains important future work.")
]
for b_lbl, txt in lims:
    add_rich_body(doc, [(b_lbl, True, False), (txt, False, False)], indent=0.10, after=1.6, size_pt=9.65, line=1.12)

# -------- VII. CONCLUSION --------
add_section_heading(doc, "VII. Conclusion")
add_body(doc,
    "This paper introduced RatchetGuard-FL (MRD-Guard), a stateful post-quantum defense unifying continuous "
    "ML-KEM-768/SHAKE256 double-ratchet key evolution, keyed SRHT update fingerprints, hinged MAD spectral "
    "discontinuity scoring, quadratic trust reset, and selective ML-DSA-65 re-attestation. Across five-seed "
    "evaluations on WUSTL-EHMS-2020 and TON_IoT, RatchetGuard-FL isolates 20% cloned-key hijackers in 1.15 ± 0.49 "
    "and 0.95 ± 0.21 rounds—7.1× to 21.0× faster than Rahmati-EMA, PriRoAgg, and FLTrust—while cutting benign FPR "
    "under 30% sleep/churn by more than half relative to PriRoAgg, AlignIns, and LASA. Future work will deploy native "
    "liboqs ML-KEM-768/ML-DSA-65 on ARM Cortex-M and Raspberry Pi testbeds and investigate adaptive threshold tuning "
    "against stealthy in-memory adversaries."
)

# -------- STATEMENTS --------
add_section_heading(doc, "Statements and Declarations")
stmts = [
    ("Ethics Statement: ", "This study uses only publicly available, anonymized network and physiological telemetry datasets (WUSTL-EHMS-2020 and TON_IoT); no new human-subjects data were collected."),
    ("Data and Code Availability: ", "All experiment scripts (v1–v3), raw 330-run JSON/CSV logs, figure generation scripts, and frozen configurations are provided in the companion reproducibility package (RatchetGuard_FL_Reproducibility.zip)."),
    ("Funding: ", "[AUTHOR INPUT: Specify funding agency and grant number, or state that no external funding was received.]"),
    ("Conflict of Interest: ", "The authors declare no competing financial or non-financial interests."),
    ("AI-Use Disclosure: ", "Generative AI assistance was used for code scaffolding, figure formatting, LaTeX/OMML drafting, and mechanical consistency auditing; all experimental executions, logs, calculations, and final author approvals remain the responsibility of the authors.")
]
for lbl, txt in stmts:
    add_rich_body(doc, [(lbl, True, False), (txt, False, False)], indent=0.0, after=1.2, size_pt=8.85, line=1.07)

# -------- REFERENCES (39 IEEE-formatted entries) --------
add_section_heading(doc, "References")
refs = [
    "[1] NIST, \"Module-Lattice-Based Key-Encapsulation Mechanism Standard,\" FIPS 203, Aug. 2024, doi: 10.6028/NIST.FIPS.203.",
    "[2] NIST, \"Module-Lattice-Based Digital Signature Standard,\" FIPS 204, Aug. 2024, doi: 10.6028/NIST.FIPS.204.",
    "[3] M. Rahmati and N. Rahmati, \"Byzantine-robust federated learning framework with post-quantum secure aggregation for real-time threat intelligence sharing in critical IoT infrastructure,\" arXiv:2601.01053, Jan. 2026.",
    "[4] [UNVERIFIED authors], \"Post-quantum cryptography benchmarking on ARM Cortex-M0+ (RP2040) microcontrollers,\" arXiv:2603.19340v2, Mar. 2026.",
    "[5] M. Adeli et al., \"A post-quantum compliant authentication scheme for IoT healthcare systems,\" IEEE Internet Things J., vol. 11, no. 4, pp. 6111–6118, Feb. 2024, doi: 10.1109/JIOT.2023.3309931.",
    "[6] H. Yang, D. Gu, and J. He, \"A robust and efficient federated learning algorithm against adaptive model poisoning attacks,\" IEEE Internet Things J., vol. 11, no. 9, pp. 16289–16302, 2024, doi: 10.1109/JIOT.2024.3351371.",
    "[7] [UNVERIFIED authors], \"PSFL: Ensuring data privacy and model security for federated learning,\" IEEE Internet Things J., vol. 11, no. 15, pp. 26234–26252, 2024, doi: 10.1109/JIOT.2024.3394168.",
    "[8] G. Chen et al., \"A data poisoning resistible and privacy protection federated-learning mechanism for ubiquitous IoT,\" IEEE Internet Things J., 2025, doi: 10.1109/JIOT.2024.3514637.",
    "[9] X. Li et al., \"FedCon: A model consistency-based mechanism to safeguard federated learning in vulnerable and heterogeneous IoT environments,\" IEEE Internet Things J., 2025, doi: 10.1109/JIOT.2025.3573910.",
    "[10] [UNVERIFIED authors], \"Trust-aware authentication and authorization for IoT: A federated machine learning approach,\" IEEE Internet Things J., vol. 12, no. 8, pp. 9889–9904, Apr. 2025, doi: 10.1109/JIOT.2024.3512657.",
    "[11] I. U. Din et al., \"Federated learning for trust enhancement in UAV-enabled IoT networks: A unified approach,\" IEEE Internet Things J., vol. 12, no. 8, pp. 9596–9603, Apr. 2025, doi: 10.1109/JIOT.2025.3542268.",
    "[12] V. Rishiwal, U. Agarwal, et al., \"A new alliance of machine learning and quantum computing: Concepts, attacks, and challenges in IoT networks,\" IEEE Internet Things J., vol. 12, no. 12, pp. 18865–18886, Jun. 2025, doi: 10.1109/JIOT.2025.3535414.",
    "[13] R. Kalakoti, H. Bahsi, and S. Nõmm, \"Synthetic data-driven explainability for federated learning-based intrusion detection system,\" IEEE Internet Things J., 2026, doi: 10.1109/JIOT.2025.3633946.",
    "[14] D. Chulerttiyawong et al., \"Sybil attack detection in Internet of Flying Things-IoFT: A machine learning approach,\" IEEE Internet Things J., vol. 10, no. 14, pp. 12854–12866, Jul. 2023, doi: 10.1109/JIOT.2023.3257848.",
    "[15] S. Jiao et al., \"Foundation-model-based federated learning for intrusion detection in drone-aided industrial IoT,\" IEEE Internet Things J., vol. 12, no. 22, pp. 46889–46901, Nov. 2025.",
    "[16] M. Fan et al., \"Lightweight privacy and security computing for blockchained federated learning in IoT,\" IEEE Internet Things J., vol. 10, no. 18, pp. 16048–16060, 2023.",
    "[17] D. Holgado-Moreno et al., \"Energy consumption benchmarking of post-quantum cryptography on resource-constrained IoT nodes,\" IEEE Internet Things J., vol. 13, no. 9, pp. 19562–19573, May 2026, doi: 10.1109/JIOT.2026.3663839.",
    "[18] Z. Jiang et al., \"BSFL: Secure and efficient blockchain-based split federated learning for Internet of Vehicles,\" IEEE Internet Things J., vol. 13, pp. 33337–33349, 2026, doi: 10.1109/JIOT.2026.3695964.",
    "[19] I. A. Soomro et al., \"SecureDyn-FL: A robust privacy-preserving federated learning framework,\" IEEE Trans. Netw. Serv. Manag., vol. 23, pp. 1742–1765, 2026, doi: 10.1109/TNSM.2025.3647642.",
    "[20] R. Badreddine et al., \"PQSecAgg: Post-quantum secure aggregation for federated learning,\" J. Cybersecur. Priv., vol. 6, no. 6, Art. 215, Dec. 2026, doi: 10.3390/jcp6060215.",
    "[21] S. Hou et al., \"PriRoAgg: Achieving privacy-preserving and Byzantine-robust federated learning,\" IEEE Trans. Inf. Forensics Security, 2025.",
    "[22] F. Hu et al., \"Frequency-domain signatures for proactive defense against model poisoning attacks in federated learning,\" IEEE Trans. Inf. Forensics Security, vol. 21, pp. 4640–4655, 2026, doi: 10.1109/TIFS.2026.3689720.",
    "[23] M. M. Rashid et al., \"TAFL: Trust-aware federated learning,\" IEEE Trans. Inf. Forensics Security, vol. 21, pp. 9202–9216, 2026, doi: 10.1109/TIFS.2026.3744607.",
    "[24] S. Sun et al., \"Partner in crime: Boosting targeted poisoning attacks against federated learning,\" IEEE Trans. Inf. Forensics Security, vol. 20, pp. 4152–4167, 2025.",
    "[25] B. Yu et al., \"Lightweight and dynamic privacy-preserving federated learning via functional encryption,\" IEEE Trans. Inf. Forensics Security, vol. 20, pp. 2496–2508, 2025.",
    "[26] X. Li, X. Yang, and R.-X. Lu, \"Efficiently achieving privacy preservation and poisoning attack resistance in federated learning,\" IEEE Trans. Inf. Forensics Security, vol. 19, pp. 4358–4373, 2024, doi: 10.1109/TIFS.2024.3378006.",
    "[27] Y. Siriwardhana et al., \"SHIELD: A framework for secure federated learning,\" IEEE Trans. Dependable Secure Comput., vol. 22, no. 2, pp. 1845–1863, 2025, doi: 10.1109/TDSC.2024.3472869.",
    "[28] Q. Guo et al., \"Model stability defense against model poisoning in federated learning,\" IEEE Trans. Dependable Secure Comput., vol. 23, no. 1, pp. 1543–1559, 2025, doi: 10.1109/TDSC.2025.3618769.",
    "[29] Y. Ke et al., \"Federated learning with security authentication and traceability of poisoning by embedded MAC,\" IEEE Trans. Dependable Secure Comput., vol. 22, no. 5, pp. 4927–4941, 2025, doi: 10.1109/TDSC.2025.3557199.",
    "[30] [UNVERIFIED authors], \"FLARE: Defending federated learning against poisoning attacks,\" IEEE Trans. Dependable Secure Comput., 2024, doi: 10.1109/TDSC.2024.3521297.",
    "[31] L. Lavaur, Y. Busnel, and F. Autrel, \"Investigating the impact of label-flipping attacks against federated learning for collaborative IDS,\" Comput. Secur., vol. 156, 104462, 2025, doi: 10.1016/j.cose.2025.104462.",
    "[32] Y.-D. Lin et al., \"Poisoning attacks on FL-based IDS,\" Comput. Secur., vol. 151, 104322, 2025, doi: 10.1016/j.cose.2025.104322.",
    "[33] R. Kalakoti, S. Nõmm, and H. Bahsi, \"FedXAI: Explainable federated learning for intrusion detection,\" Comput. Netw., 111479, 2025, doi: 10.1016/j.comnet.2025.111479.",
    "[34] [UNVERIFIED authors], \"Defending poisoning attacks in FL under system and data heterogeneity (Fed-Beta),\" IEEE Trans. Mobile Comput., vol. 25, pp. 18150–18168, 2026.",
    "[35] [UNVERIFIED authors], \"Communication-efficient multimodal FL,\" IEEE Trans. Mobile Comput., vol. 25, no. 8, pp. 12780–12795, 2026, doi: 10.1109/TMC.2026.3673697.",
    "[36] J. Xu, Z. Zhang, and R. Hu, \"AlignIns: Byzantine-robust federated learning via alignment inspection,\" in Proc. IEEE/CVF CVPR, 2025, pp. 20654–20664.",
    "[37] [UNVERIFIED authors], \"LASA: Achieving Byzantine robustness in federated learning,\" in Proc. IEEE/CVF WACV, 2025, doi: 10.1109/WACV61041.2025.00154.",
    "[38] J. Xu, Z. Zhang, and R. Hu, \"MASA: Byzantine-robust federated learning,\" in Proc. IEEE/CVF WACV, 2025, pp. 7949–7958.",
    "[39] [UNVERIFIED authors], \"Incentive mechanism design for FL with dynamic network pricing,\" IEEE Trans. Mobile Comput., vol. 24, pp. 7206–7222, 2025, doi: 10.1109/TMC.2025.3546977.",
]
for rf in refs:
    pr = doc.add_paragraph()
    set_para_spacing(pr, before=0, after=2.2, line=1.09, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    pr.paragraph_format.left_indent = Inches(0.18)
    pr.paragraph_format.first_line_indent = Inches(-0.18)
    rr = pr.add_run(rf)
    set_font(rr, size_pt=8.3)

os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
doc.save(OUT_DOCX)
print(f"Saved manuscript to {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")
