#!/usr/bin/env python3
"""Generate the split architecture diagram set.

One overview sheet with numbered blocks, then one detail sheet per numbered
stage. Each sheet is sized for a single printed page and uses type large
enough to stay legible on paper.

This writes the vector intermediates into diagrams/svg/ and the self-contained
printable page diagrams/print.html. The published artefacts are the PNGs beside
them, produced from the SVGs by build.sh.

Run:  sh diagrams/build.sh          (everything)
      python3 diagrams/make_diagrams.py   (vector step only)
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "svg")
W = 1400

FONT = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
        "Helvetica, Arial, sans-serif")

# palette ------------------------------------------------------------------
PAL = {
    "physics":  ("#e8f1fb", "#2563eb", "#1d4ed8", "#1e3a5f"),
    "data":     ("#fef6e7", "#d97706", "#b45309", "#78350f"),
    "xai":      ("#f3ecfd", "#7c3aed", "#6d28d9", "#4c1d95"),
    "secure":   ("#eaf7ef", "#059669", "#065f46", "#047857"),
    "adv":      ("#fdeaea", "#dc2626", "#b91c1c", "#7f1d1d"),
    "neutral":  ("#f1f5f9", "#64748b", "#334155", "#475569"),
    "paper":    ("#f8fafc", "#94a3b8", "#334155", "#475569"),
    "white":    ("#ffffff", "#94a3b8", "#1e293b", "#475569"),
}

def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

def header(h, title, subtitle, tag=None, tag_tone="neutral"):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
         'width="%d" height="%d" font-family="%s">' % (W, h, W, h, FONT)]
    p.append('<defs>')
    for name, col in (("aGray", "#475569"), ("aRed", "#dc2626"),
                      ("aBlue", "#2563eb"), ("aAmb", "#d97706"),
                      ("aPur", "#7c3aed"), ("aGrn", "#059669")):
        p.append('<marker id="%s" markerWidth="12" markerHeight="12" refX="9" '
                 'refY="4" orient="auto"><path d="M0,0 L9,4 L0,8 z" '
                 'fill="%s"/></marker>' % (name, col))
    p.append('</defs>')
    p.append('<rect width="%d" height="%d" fill="#ffffff"/>' % (W, h))
    if tag is not None:
        fill, stroke, dark, _ = PAL[tag_tone]
        p.append('<rect x="44" y="34" width="76" height="76" rx="16" fill="%s" '
                 'stroke="%s" stroke-width="3"/>' % (fill, stroke))
        p.append('<text x="82" y="88" text-anchor="middle" font-size="42" '
                 'font-weight="700" fill="%s">%s</text>' % (dark, tag))
        tx = 142
    else:
        tx = 44
    p.append('<text x="%d" y="72" font-size="32" font-weight="700" '
             'fill="#0f172a">%s</text>' % (tx, esc(title)))
    p.append('<text x="%d" y="102" font-size="17" fill="#475569">%s</text>'
             % (tx, esc(subtitle)))
    p.append('<line x1="44" y1="126" x2="%d" y2="126" stroke="#cbd5e1" '
             'stroke-width="2"/>' % (W - 44))
    return p

def _content_bottom(parts):
    """Lowest y coordinate used by any element, so sheets can be trimmed."""
    import re as _re
    body = "\n".join(parts)
    ys = [0.0]
    for m in _re.finditer(r'<rect[^>]*\by="([-\d.]+)"[^>]*height="([\d.]+)"', body):
        ys.append(float(m.group(1)) + float(m.group(2)))
    for m in _re.finditer(r'\by="([-\d.]+)"', body):
        ys.append(float(m.group(1)))
    for m in _re.finditer(r'\bcy="([-\d.]+)"', body):
        ys.append(float(m.group(1)) + 20)
    for m in _re.finditer(r'V(-?[\d.]+)', body):
        ys.append(float(m.group(1)))
    for m in _re.finditer(r'[ML](-?[\d.]+),(-?[\d.]+)', body):
        ys.append(float(m.group(2)))
    return max(y for y in ys if y < 10000)


def footer(p, h, note):
    """Trim the sheet to its content, then stamp the caption and close."""
    h = int(_content_bottom(p) + 64)
    p[0] = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
            'width="%d" height="%d" font-family="%s">' % (W, h, W, h, FONT))
    for i, part in enumerate(p):
        if part.startswith('<rect width="%d"' % W):
            p[i] = '<rect width="%d" height="%d" fill="#ffffff"/>' % (W, h)
            break
    p.append('<text x="%d" y="%d" text-anchor="middle" font-size="13" '
             'fill="#94a3b8">%s</text>' % (W // 2, h - 24, esc(note)))
    p.append('</svg>')
    return "\n".join(p)

def box(p, x, y, w, h, tone, title=None, lines=(), title_size=19,
        line_size=15, badge=None, dashed=False, stroke_w=2.5, italic_from=None):
    fill, stroke, dark, body = PAL[tone]
    dash = ' stroke-dasharray="8 5"' if dashed else ""
    # never let text run past the frame — grow the box instead
    needed = 34 + (12 if title else 0) + len(lines) * (line_size + 8) + 16
    h = max(h, needed)
    p.append('<rect x="%g" y="%g" width="%g" height="%g" rx="10" fill="%s" '
             'stroke="%s" stroke-width="%g"%s/>'
             % (x, y, w, h, fill, stroke, stroke_w, dash))
    ty = y + 34
    tx = x + 22
    if badge is not None:
        p.append('<circle cx="%g" cy="%g" r="17" fill="%s"/>'
                 % (x + 34, ty - 7, stroke))
        p.append('<text x="%g" y="%g" text-anchor="middle" font-size="16" '
                 'font-weight="700" fill="#fff">%s</text>' % (x + 34, ty, badge))
        tx = x + 62
    if title:
        p.append('<text x="%g" y="%g" font-size="%g" font-weight="700" '
                 'fill="%s">%s</text>' % (tx, ty, title_size, dark, esc(title)))
        ty += 12
    for i, ln in enumerate(lines):
        ty += line_size + 8
        it = ' font-style="italic"' if (italic_from is not None
                                        and i >= italic_from) else ""
        col = dark if (italic_from is not None and i >= italic_from) else body
        p.append('<text x="%g" y="%g" font-size="%g" fill="%s"%s>%s</text>'
                 % (x + 22, ty, line_size, col, it, esc(ln)))
    return y + h

def label(p, x, y, text, size=15, weight="400", color="#475569",
          anchor="start", italic=False):
    it = ' font-style="italic"' if italic else ""
    p.append('<text x="%g" y="%g" font-size="%g" font-weight="%s" fill="%s" '
             'text-anchor="%s"%s>%s</text>'
             % (x, y, size, weight, color, anchor, it, esc(text)))

def arrow(p, d, color="#475569", marker="aGray", w=2.6, dashed=False):
    dash = ' stroke-dasharray="8 5"' if dashed else ""
    p.append('<path d="%s" stroke="%s" stroke-width="%g" fill="none"%s '
             'marker-end="url(#%s)"/>' % (d, color, w, dash, marker))

def table(p, x, y, w, cols, rows, tone="neutral", head_size=14, row_size=14.5,
          row_h=34):
    """Simple two/three column table with a header band."""
    fill, stroke, dark, body = PAL[tone]
    n = len(cols)
    cw = [w * c for c in ([0.42, 0.58] if n == 2 else [0.34, 0.33, 0.33])]
    xs = [x]
    for c in cw[:-1]:
        xs.append(xs[-1] + c)
    p.append('<rect x="%g" y="%g" width="%g" height="%g" rx="8" fill="%s" '
             'stroke="%s" stroke-width="2"/>' % (x, y, w, 36, fill, stroke))
    for i, c in enumerate(cols):
        p.append('<text x="%g" y="%g" font-size="%g" font-weight="700" '
                 'fill="%s" letter-spacing="0.6">%s</text>'
                 % (xs[i] + 16, y + 24, head_size, dark, esc(c.upper())))
    ry = y + 36
    for r_i, r in enumerate(rows):
        bg = "#ffffff" if r_i % 2 == 0 else "#f8fafc"
        p.append('<rect x="%g" y="%g" width="%g" height="%g" fill="%s" '
                 'stroke="#e2e8f0"/>' % (x, ry, w, row_h, bg))
        for i, cell in enumerate(r):
            bold = cell.startswith("*")
            txt = cell[1:] if bold else cell
            p.append('<text x="%g" y="%g" font-size="%g" fill="%s"%s>%s</text>'
                     % (xs[i] + 16, ry + row_h / 2 + 5, row_size,
                        dark if bold or i == 0 else body,
                        ' font-weight="700"' if bold or i == 0 else "",
                        esc(txt)))
        ry += row_h
    p.append('<rect x="%g" y="%g" width="%g" height="%g" rx="8" fill="none" '
             'stroke="%s" stroke-width="2"/>' % (x, y, w, ry - y, stroke))
    return ry

def write(name, svg):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write(svg + "\n")
    return path

FOOT = "Overview sheet 00 shows how this block connects. Full specification in ARCHITECTURE.md"

# ===========================================================================
# 00 — OVERVIEW  (numbered blocks only)
# ===========================================================================
def overview():
    h = 1250
    p = header(h, "System Architecture — Overview",
               "Eight numbered stages on the data path — stage 7 splits into 7a "
               "and 7b. Each number has its own detail sheet.")
    # vehicle
    box(p, 500, 156, 400, 86, "paper", "VEHICLE / PACK",
        ["sensors V·I·T  ·  secure element signs each message"], title_size=18)
    arrow(p, "M700,242 V270")

    y = 270
    stages = [
        ("1", "L0 — SECURE INGESTION", "signature · replay window · mTLS", "secure"),
        ("2", "L1 — PREPROCESSING", "normalise · resample · features", "neutral"),
    ]
    for badge, t, sub, tone in stages:
        box(p, 440, y, 520, 86, tone, t, [sub], badge=badge, title_size=19)
        y += 86
        if badge == "1":
            arrow(p, "M700,%d V%d" % (y, y + 28)); y += 30
    # split
    arrow(p, "M700,%d V%d H520 V%d" % (y, y + 30, y + 58))
    arrow(p, "M700,%d V%d H880 V%d" % (y, y + 30, y + 58))
    label(p, 716, y + 24, "same live telemetry to both", 14, italic=True)
    y += 60

    box(p, 360, y, 320, 118, "physics", "M1 — PHYSICS + CHEMISTRY",
        ["formula-driven · parameters frozen", "the trust anchor"],
        badge="3", title_size=17, italic_from=1)
    box(p, 720, y, 320, 118, "data", "M2 — DATA-DRIVEN",
        ["learned from data · offline only", "the strongest fit to data"],
        badge="4", title_size=17, italic_from=1)

    # side blocks
    box(p, 44, 300, 270, 118, "adv", "ADVERSARY",
        ["corrupts the live stream", "injection · drift · replay"],
        title_size=17)
    arrow(p, "M314,330 H408 V%d H%d" % (y - 32, 486), "#dc2626", "aRed")
    box(p, 44, 500, 270, 108, "physics", "TIER T — TRUSTED CORPUS",
        ["offline · quarantined", "calibrates M1 once"], title_size=15,
        line_size=14, italic_from=1)
    arrow(p, "M314,560 H352", "#2563eb", "aBlue")
    p.append('<path d="M180,418 V500" stroke="#dc2626" stroke-width="2.6" '
             'fill="none" stroke-dasharray="7 5"/>')
    p.append('<circle cx="180" cy="452" r="15" fill="#fff" stroke="#dc2626" '
             'stroke-width="3"/>')
    p.append('<path d="M172,444 L188,460 M188,444 L172,460" stroke="#dc2626" '
             'stroke-width="3.4" stroke-linecap="round"/>')
    label(p, 204, 458, "NO PATH", 14, "700", "#dc2626")

    box(p, 1086, 156, 270, 226, "paper", "LEGEND", [], title_size=16)
    for i, (tone, txt) in enumerate([
            ("physics", "physics / trusted path"),
            ("data", "data-driven path"),
            ("xai", "explainability + repair"),
            ("secure", "security / platform"),
            ("adv", "adversary")]):
        f2, s2, _, _ = PAL[tone]
        yy = 202 + i * 34
        p.append('<rect x="1108" y="%g" width="22" height="22" rx="5" '
                 'fill="%s" stroke="%s" stroke-width="2.4"/>' % (yy, f2, s2))
        label(p, 1142, yy + 17, txt, 14, "400", "#334155")
    box(p, 1086, 500, 270, 108, "data", "TIER V — TRAINING",
        ["offline · attested", "no online retraining"], title_size=15,
        line_size=14, italic_from=1)
    arrow(p, "M1086,560 H1048", "#d97706", "aAmb")

    y += 118
    arrow(p, "M520,%d V%d H640 V%d" % (y, y + 32, y + 58), "#2563eb", "aBlue")
    arrow(p, "M880,%d V%d H760 V%d" % (y, y + 32, y + 58), "#d97706", "aAmb")
    label(p, 508, y + 26, "r_A + consistency", 13.5, "700", "#2563eb", "end")
    label(p, 892, y + 26, "r_B + uncertainty", 13.5, "700", "#b45309")
    y += 60
    fusion_mid = y + 38
    box(p, 500, y, 400, 86, "neutral", "M3 — FUSION",
        ["residual · PINN loss · uncertainty-weighted"], badge="5",
        title_size=19, line_size=14)
    y += 86
    arrow(p, "M700,%d V%d" % (y, y + 30)); y += 32
    box(p, 440, y, 520, 88, "xai", "M4 — XAI 1 · PROVENANCE",
        ["is this fault REAL, or FABRICATED?"], badge="6", title_size=19,
        stroke_w=3.5, line_size=15.5, italic_from=0)
    y += 88
    arrow(p, "M560,%d V%d H360 V%d" % (y, y + 30, y + 56), "#dc2626", "aRed")
    arrow(p, "M840,%d V%d H1040 V%d" % (y, y + 30, y + 56), "#059669", "aGrn")
    label(p, 572, y + 24, "corrupted", 14, "700", "#dc2626")
    label(p, 828, y + 24, "genuine", 14, "700", "#059669", "end")
    y += 58
    box(p, 180, y, 360, 84, "xai", "M6 — REPAIR",
        ["physics-constrained reconstruction"], badge="7a", title_size=17,
        line_size=14)
    box(p, 860, y, 360, 84, "xai", "M5 — XAI 2 · DIAGNOSIS",
        ["where · why · which parameter drifted"], badge="7b", title_size=17,
        line_size=14)
    arrow(p, "M180,%d H110 V%d H494" % (y + 42, fusion_mid), "#7c3aed", "aPur",
          dashed=True)
    label(p, 120, fusion_mid - 12, "repaired data re-enters fusion", 13,
          "700", "#7c3aed", italic=True)
    y += 84
    arrow(p, "M1040,%d V%d H700 V%d" % (y, y + 28, y + 52))
    y += 54
    box(p, 440, y, 520, 86, "secure", "L5 — CLOUD BMS PLATFORM",
        ["audit log · role separation · no remote immobilise"], badge="8",
        title_size=19, line_size=14)
    return footer(p, h,
                  "Blocks carry numbers only. Sheets 1–8 expand each one. "
                  "Full specification in ARCHITECTURE.md")

# ===========================================================================
# detail sheets
# ===========================================================================
def sheet1():
    h = 900
    p = header(h, "L0 — Secure Telemetry Ingestion",
               "The trust boundary. Everything downstream assumes these "
               "guarantees hold.", "1", "secure")
    box(p, 44, 158, 620, 96, "paper", "IN  —  from the vehicle",
        ["signed telemetry frames: V · I · T, sequence counter, timestamp"],
        title_size=17, line_size=15)
    box(p, 736, 158, 620, 96, "secure", "OUT  —  to stage 2",
        ["authenticated, in-order, schema-valid stream  +  attestation flag"],
        title_size=17, line_size=15)
    arrow(p, "M664,206 H726")
    y = table(p, 44, 288, 1312,
              ["Control", "What it defeats"],
              [["Per-message signature (on-board secure element)",
                "forged origin — data must come from the real pack"],
               ["Monotonic sequence counter + timestamp window",
                "replay of an earlier healthy window"],
               ["Per-device rate limiting", "flooding"],
               ["Schema and range validation",
                "malformed payloads, impossible values"],
               ["Mutual TLS + certificate pinning", "man-in-the-middle"],
               ["Signed firmware + secure boot on the BMS node",
                "a tampered node using a legitimate signing key"]],
              tone="secure", row_h=40)
    y += 40
    box(p, 44, y, 640, 190, "adv",
        "SEPARATION OF PLANES — telemetry (read) vs. command (write)",
        ["Different credentials, different authorisation policy.",
         "No safety-critical actuation command originates in the cloud.",
         "The vehicle-side BMS keeps local authority to refuse any command",
         "that would violate its safety envelope.",
         "The cloud advises; it does not immobilise."],
        title_size=16, line_size=15, italic_from=4)
    box(p, 716, y, 640, 190, "physics", "WHY THIS IS SPECIFIED FIRST",
        ["Every later stage is stated as a conditional: if L0 holds, then …",
         "M4's provenance verdict is only meaningful for data that",
         "arrived authenticated and in order — otherwise 'corrupted' and",
         "'never really from this vehicle' become indistinguishable.",
         "L0 does not stop corruption at the sensor. It stops corruption",
         "in transit, and that is a different, provable claim."],
        title_size=16, line_size=15, italic_from=4)
    return footer(p, h, FOOT)

def sheet2():
    h = 760
    p = header(h, "L1 — Preprocessing",
               "Turns heterogeneous cycler and field records into one feature "
               "frame.", "2", "neutral")
    box(p, 44, 158, 400, 130, "paper", "IN  —  from stage 1",
        ["authenticated raw stream", "mixed units, mixed sample rates"],
        title_size=17, line_size=15)
    arrow(p, "M444,222 H500")
    box(p, 510, 158, 380, 130, "neutral", "TRANSFORMS",
        ["unit normalisation", "resampling to a common time base",
         "cycle segmentation"], title_size=17, line_size=15)
    arrow(p, "M890,222 H946")
    box(p, 956, 158, 400, 130, "neutral", "OUT  —  to stages 3 and 4",
        ["one feature frame,", "identical for both predictors"],
        title_size=17, line_size=15)
    y = table(p, 44, 330, 660, ["Engineered feature", "Why it is carried"],
              [["SOC, SOH, capacity fade", "the prediction targets and their history"],
               ["internal-resistance growth", "tracks SEI thickness in stage 3"],
               ["temperature gradient", "feeds the thermal-inertia bound"],
               ["voltage gradient", "cross-sensor coherence check"],
               ["dQ/dV", "degradation-mode signature"],
               ["Coulombic efficiency", "charge-balance consistency"],
               ["energy throughput, C-rate", "cycling-stress terms"]],
              tone="neutral", row_h=36)
    box(p, 736, 330, 620, y - 330, "physics", "THE ONE RULE THAT MATTERS HERE",
        ["Stage 3 and stage 4 must receive the *same* frame.",
         "If preprocessing differs between the two predictors, their",
         "disagreement stops being a security signal and becomes an",
         "artefact of the pipeline.",
         "",
         "Preprocessing is therefore shared code, versioned with the",
         "model release, and never branched per model."],
        title_size=16, line_size=15, italic_from=5)
    return footer(p, h, FOOT)

def sheet3():
    h = 1000
    p = header(h, "M1 — Physics + Chemistry Informed Model",
               "Formula-driven. Parameters come from governing equations plus "
               "one offline calibration — never from field data.", "3",
               "physics")
    box(p, 44, 158, 400, 118, "physics", "IN",
        ["live V · I · T from stage 2", "frozen parameter set"],
        title_size=17, line_size=15)
    box(p, 956, 158, 400, 118, "physics", "OUT  —  to stage 5",
        ["V̂, T̂, SOC, SOH, fade trajectory",
         "residual r_A  +  consistency vector"],
        title_size=17, line_size=15)
    box(p, 480, 158, 440, 118, "physics", "TIER T — CALIBRATION CORPUS",
        ["CALCE OCV · Tongji EIS · NASA · Oxford · CALB",
         "fitted once, offline, then version-pinned"],
        title_size=16, line_size=14.5, italic_from=1)
    arrow(p, "M444,206 H472", "#2563eb", "aBlue")
    arrow(p, "M920,206 H948", "#2563eb", "aBlue")

    y = 310
    box(p, 44, y, 420, 210, "white", "M1a — ELECTROCHEMICAL",
        ["2RC Thevenin equivalent circuit",
         "terminal V from OCV(SOC), ohmic R0,",
         "and two RC branches (R1C1, R2C2)",
         "for charge-transfer and diffusion",
         "OCV–SOC from low-rate pseudo-OCV",
         "escalate to reduced-order SPM only",
         "if the ECM residual proves too coarse"],
        title_size=17, line_size=14.5, italic_from=5)
    box(p, 490, y, 420, 210, "white", "M1b — THERMAL",
        ["lumped-capacitance energy balance",
         "mc·dT/dt = I²R_int + entropic − hA(T−T_amb)",
         "",
         "gives a hard bound on how fast",
         "temperature can physically change",
         "thermal mass makes step changes",
         "impossible — the sharpest single check"],
        title_size=17, line_size=14.5, italic_from=5)
    box(p, 936, y, 420, 210, "physics", "M1c — CHEMICAL KINETICS",
        ["SEI growth: diffusion-limited √t term",
         "Arrhenius: k = A·exp(−Ea/RT)",
         "cycle fade f(DOD, C-rate, mean SOC)",
         "lithium plating onset condition",
         "fade = calendar + cycling;",
         "resistance growth tied to SEI thickness"],
        title_size=17, line_size=14.5, stroke_w=3)
    p.append('<rect x="1230" y="322" width="106" height="24" rx="12" '
             'fill="#2563eb"/>')
    label(p, 1283, 339, "NOVELTY", 13, "700", "#fff", "center")

    y = 560
    yy = table(p, 44, y, 640, ["Consistency check", "Physical basis"],
               [["charge balance", "coulomb counting vs. current integral"],
                ["energy balance", "power in/out vs. stored energy"],
                ["thermal rate", "|dT/dt| bounded by thermal mass"],
                ["degradation monotonicity", "capacity does not recover"]],
               tone="physics", row_h=38)
    label(p, 44, yy + 30, "This consistency vector — not the prediction — is "
          "stage 6's most important input.", 15.5, "700", "#1d4ed8")

    box(p, 736, y, 620, yy - y, "adv", "SCOPE NOTE — read this before claiming immunity",
        ["M1 is immune at the *parameter* level, not the input level. It",
         "still consumes live V/I/T, so corrupt input gives a corrupt state",
         "estimate. What an attacker cannot do is shift M1's parameters.",
         "Its strength is that every constraint must hold at once.",
         "A consistency oracle — not an incorruptible sensor."],
        title_size=15.5, line_size=14.5, italic_from=4)
    return footer(p, h, FOOT)

def sheet4():
    h = 940
    p = header(h, "M2 — Data-Driven Model",
               "The strongest predictor we can fit from data. Architecture is "
               "an empirical bake-off, not a prior commitment.", "4", "data")
    box(p, 44, 158, 400, 118, "data", "IN",
        ["feature frame from stage 2", "weights from offline training"],
        title_size=17, line_size=15)
    box(p, 956, 158, 400, 118, "data", "OUT  —  to stage 5",
        ["SOH / RUL / fault probability",
         "residual r_B  +  calibrated uncertainty"],
        title_size=17, line_size=15)
    box(p, 480, 158, 440, 118, "data", "TIER V — TRAINING CORPUS",
        ["Stanford · HUST · ISU-ILCC · Farasis · XJTU · Tongji",
         "offline, attested, human sign-off on every retrain"],
        title_size=16, line_size=14.5, italic_from=1)
    arrow(p, "M444,206 H472", "#d97706", "aAmb")
    arrow(p, "M920,206 H948", "#d97706", "aAmb")

    y = 310
    box(p, 44, y, 420, 172, "white", "GRADIENT-BOOSTED TREES",
        ["XGBoost · LightGBM · Random Forest",
         "strong tabular baselines on per-cycle",
         "features, and natively SHAP-friendly",
         "if LightGBM wins, LightGBM ships"],
        title_size=17, line_size=14.5, italic_from=3)
    box(p, 490, y, 420, 172, "white", "SEQUENCE + ATTENTION",
        ["LSTM · GRU · Temporal Conv. Networks",
         "Transformer",
         "the conventional comparison set for",
         "long telemetry windows"],
        title_size=17, line_size=14.5, italic_from=2)
    box(p, 936, y, 420, 172, "data", "STATE-SPACE  —  Mamba / S4",
        ["near-linear scaling in sequence length",
         "battery telemetry is exactly the long-",
         "sequence regime where quadratic",
         "attention becomes the bottleneck"],
        title_size=17, line_size=14.5, stroke_w=3, italic_from=3)
    p.append('<rect x="1214" y="322" width="122" height="24" rx="12" '
             'fill="#d97706"/>')
    label(p, 1275, 339, "NOVELTY AXIS", 12.5, "700", "#fff", "center")

    y = 522
    yy = table(p, 44, y, 640, ["Selection rule", "Detail"],
               [["held-out cell-level splits", "never cycle-level — that leaks"],
                ["metric", "SOH MAE/RMSE, RUL MAE, early-cycle error"],
                ["tie-break", "explainability, then inference cost"],
                ["novelty is not a criterion", "a boring winner is a finding"]],
               tone="data", row_h=38)
    box(p, 736, y, 620, yy - y, "adv", "DESIGN RULE — no online learning",
        ["M2 must never be retrained on unattested field telemetry.",
         "Online learning re-opens the parameter-poisoning channel the",
         "whole architecture exists to close.",
         "Retraining happens offline, on attested data, with sign-off.",
         "Unlike M1, M2 has a learned decision surface — and that surface",
         "is exactly what an adversarial input walks along."],
        title_size=15.5, line_size=14.5, italic_from=4)
    return footer(p, h, FOOT)

def sheet5():
    h = 820
    p = header(h, "M3 — Fusion",
               "Combines the physics prediction and the learned prediction, "
               "and carries both residuals forward.", "5", "neutral")
    box(p, 44, 158, 400, 110, "physics", "IN  —  from stage 3",
        ["V̂, SOH, r_A, consistency vector"], title_size=16, line_size=15)
    box(p, 956, 158, 400, 110, "data", "IN  —  from stage 4",
        ["SOH/RUL, r_B, uncertainty"], title_size=16, line_size=15)
    box(p, 500, 158, 400, 110, "neutral", "M3  —  OUT to stage 6",
        ["fused prediction  +  both residuals,", "passed through untouched"],
        title_size=16, line_size=15)
    arrow(p, "M444,213 H492", "#2563eb", "aBlue")
    arrow(p, "M956,213 H908", "#d97706", "aAmb")

    y = 320
    box(p, 44, y, 420, 250, "physics",
        "1 · RESIDUAL FUSION",
        ["M1 predicts the physics-explainable",
         "part; M2 is trained to predict the",
         "residual M1 leaves behind.",
         "",
         "Interpretable, and degrades",
         "gracefully — if M2 is compromised or",
         "out of distribution, M1 still carries",
         "the prediction.",
         "recommended starting point"],
        title_size=17, line_size=14.5, stroke_w=3.5, italic_from=8)
    box(p, 490, y, 420, 250, "white", "2 · PHYSICS-INFORMED LOSS",
        ["M2 trained with a penalty term for",
         "violating M1's governing equations",
         "(PINN-style).",
         "",
         "Tighter coupling, and physically",
         "plausible outputs by construction.",
         "",
         "",
         "evaluated as a comparison"],
        title_size=17, line_size=14.5, italic_from=8)
    box(p, 936, y, 420, 250, "white", "3 · UNCERTAINTY-WEIGHTED",
        ["Weight M1 and M2 by their respective",
         "confidences.",
         "",
         "Under suspected tampering the weight",
         "shifts toward M1 automatically —",
         "attractive, but the weighting itself",
         "becomes an attack surface.",
         "",
         "evaluated as a comparison"],
        title_size=17, line_size=14.5, italic_from=8)
    label(p, 44, 622, "Why strategy 1 is the defensible default:", 17, "700",
          "#0f172a")
    label(p, 44, 652, "the physics term is never learned from the attackable "
          "stream, so an attacker who fully controls the telemetry still cannot "
          "move it.", 15.5)
    label(p, 44, 682, "Strategies 2 and 3 both let learned quantities mediate "
          "the physics contribution, which weakens exactly the property "
          "stage 6 depends on.", 15.5)
    box(p, 44, 706, 1312, 60, "neutral", None,
        ["Fusion must not average away disagreement. r_A and r_B reach "
         "stage 6 individually — the fused number is for the user, the "
         "residual pair is for the detector."],
        line_size=15.5)
    return footer(p, h, FOOT)

def sheet6():
    h = 960
    p = header(h, "M4 — XAI Layer 1 · Provenance",
               "Is this fault real, or fabricated? The architecturally novel "
               "stage.", "6", "xai")
    box(p, 44, 158, 640, 116, "xai", "IN  —  from stage 5",
        ["r_A · r_B · M1 consistency vector · fused prediction",
         "plus a short temporal window of each"],
        title_size=17, line_size=15)
    box(p, 736, 158, 620, 116, "xai", "OUT",
        ["verdict · confidence · attribution over the violated constraint",
         "→ corrupted goes to 7a, genuine goes to 7b"],
        title_size=17, line_size=15)
    arrow(p, "M684,214 H726", "#7c3aed", "aPur")

    y = table(p, 44, 306, 1312,
              ["Signature", "Genuine degradation", "Data corruption"],
              [["M1 consistency vector", "satisfied — physics holds",
                "*violated — constraints break"],
               ["r_A vs. r_B", "drift together, slowly",
                "*diverge sharply, inconsistently"],
               ["temporal profile", "monotonic, gradual, irreversible",
                "*abrupt, or implausibly reversible"],
               ["cross-sensor coherence", "V, I, T stay mutually consistent",
                "*one channel moves alone"],
               ["rate of change", "bounded by degradation kinetics",
                "*can exceed physical limits"]],
              tone="xai", row_h=42)
    y += 40
    box(p, 44, y, 640, 200, "white", "IMPLEMENTATION",
        ["A classifier over these features, trained on labelled pairs",
         "from the attack simulator, with a VAE trained on attested-clean",
         "data supplying a reconstruction-error term.",
         "",
         "Four classes:  genuine · injected · sensor-fault · ambiguous",
         "",
         "Open decision: a rule-based constraint checker with learned",
         "thresholds may be the better story — it is far more explainable."],
        title_size=17, line_size=14.5, italic_from=6)
    box(p, 736, y, 620, 200, "adv", "AMBIGUOUS IS A FIRST-CLASS OUTPUT",
        ["Forcing a binary verdict on genuinely uncertain evidence is",
         "how safety systems lose trust. Ambiguous escalates for human",
         "review rather than guessing.",
         "",
         "The critical evaluation number is not detection rate — it is the",
         "false-positive rate on genuine degradation. A detector that",
         "calls real ageing an attack is worse than no detector."],
        title_size=15.5, line_size=14.5, italic_from=4)
    return footer(p, h, FOOT)

def sheet7a():
    h = 800
    p = header(h, "M6 — Physics-Constrained Repair",
               "When stage 6 says 'corrupted', reconstruct the data rather than "
               "discard it.", "7a", "xai")
    box(p, 44, 158, 400, 110, "adv", "IN", ["windows judged corrupted",
                                            "+ which channel was flagged"],
        title_size=17, line_size=15)
    arrow(p, "M444,213 H500", "#7c3aed", "aPur")
    box(p, 510, 158, 380, 110, "xai", "RECONSTRUCT",
        ["M1 as the process model"], title_size=17, line_size=15)
    arrow(p, "M890,213 H946", "#7c3aed", "aPur")
    box(p, 956, 158, 400, 110, "xai", "OUT  —  back into stage 5",
        ["repaired samples, permanently flagged"], title_size=17, line_size=15)

    y = 310
    box(p, 44, y, 640, 230, "white", "METHOD",
        ["Moving-horizon estimation, or an Extended / Unscented Kalman",
         "filter, with M1 as the process model: the physics propagates the",
         "state forward, and only measurements consistent with it are",
         "allowed to correct the estimate.",
         "",
         "Corrupted channels are treated as missing and reconstructed from",
         "the physics model plus the surviving channels — current and",
         "voltage strongly constrain each other through the ECM."],
        title_size=17, line_size=14.5)
    box(p, 736, y, 620, 230, "adv", "WHY NOT STATISTICAL IMPUTATION",
        ["An imputer learned from possibly-poisoned data reintroduces",
         "exactly the problem the architecture exists to remove: the",
         "repair would inherit the attacker's influence.",
         "",
         "Physics-based state reconstruction has no such channel — its",
         "process model was calibrated offline on Tier T.",
         "",
         "Baseline to beat in evaluation: naive interpolation."],
        title_size=15.5, line_size=14.5, italic_from=7)
    box(p, 44, 576, 1312, 96, "xai", "THE NON-NEGOTIABLE FLAG",
        ["Repaired samples are flagged for the rest of their life. Repaired "
         "data never enters a training set,",
         "never becomes ground truth, and is always marked as repaired "
         "wherever it is displayed."],
        title_size=17, line_size=15.5, stroke_w=3.5)
    return footer(p, h, FOOT)

def sheet7b():
    h = 910
    p = header(h, "M5 — XAI Layer 2 · Diagnosis",
               "Where is the fault, and why? Runs on data stage 6 judged "
               "trustworthy.", "7b", "xai")
    box(p, 44, 158, 640, 110, "secure", "IN",
        ["windows judged genuine — or 7a-repaired data, flagged as such"],
        title_size=17, line_size=15)
    box(p, 736, 158, 620, 110, "xai", "OUT  —  to stage 8",
        ["fault type · location · mechanism · severity · trajectory · action"],
        title_size=17, line_size=15)
    arrow(p, "M684,213 H726", "#7c3aed", "aPur")

    y = 306
    box(p, 44, y, 640, 220, "data", "STATISTICAL VIEW  —  SHAP / LIME over M2",
        ["Which measured features drove the prediction.",
         "",
         "Answers: 'these inputs mattered most.'",
         "",
         "Necessary, but on its own it yields a correlation, not a",
         "mechanism — 'feature 7 had a high SHAP value' is not an",
         "actionable maintenance instruction."],
        title_size=16, line_size=14.5, italic_from=4)
    box(p, 736, y, 620, 220, "physics", "PHYSICAL VIEW  —  parameter attribution over M1",
        ["Which physical parameter drifted: ohmic resistance, charge-",
         "transfer resistance, SEI thickness, usable capacity, thermal",
         "conductance.",
         "",
         "Answers: 'charge-transfer resistance is up 40 % and capacity",
         "fade is tracking the SEI √t curve.'",
         "That is a mechanism, and it is actionable."],
        title_size=16, line_size=14.5, italic_from=6)
    arrow(p, "M684,%d H726" % (y + 110), "#475569", "aGray")
    y += 250
    box(p, 44, y, 1312, 96, "xai", "THE TWO VIEWS MUST AGREE",
        ["Requiring statistical and physical attribution to point at the "
         "same mechanism is a strong internal consistency check.",
         "Disagreement is not noise to be smoothed over — it is itself "
         "diagnostic, and escalates."],
        title_size=17, line_size=15.5, stroke_w=3.5)
    y += 126
    table(p, 44, y, 1312, ["Also produced", "Detail"],
          [["localisation", "cell / module identification within the pack, where topology permits"],
           ["severity + trajectory", "projected path to threshold, from M1's fade model"],
           ["maintenance recommendation", "the operator-facing output"],
           ["known limitation", "datasets are cell-level, so pack localisation is partly architectural"]],
          tone="neutral", row_h=38)
    return footer(p, h, FOOT)

def sheet8():
    h = 880
    p = header(h, "L5 — Cloud BMS Platform",
               "Serves the result, and records everything in a form that "
               "cannot be quietly rewritten.", "8", "secure")
    box(p, 44, 158, 640, 100, "xai", "IN",
        ["diagnoses from 7b, verdicts from 6, repair flags from 7a"],
        title_size=17, line_size=15)
    box(p, 736, 158, 620, 100, "secure", "OUT",
        ["web console  ·  mobile app  —  over one authenticated API"],
        title_size=17, line_size=15)
    arrow(p, "M684,208 H726", "#059669", "aGrn")

    y = table(p, 44, 292, 1312, ["Control", "Purpose"],
              [["Append-only, hash-chained audit log",
                "every reading, verdict and command — non-repudiation"],
               ["Role separation: fleet owner vs. driver",
                "neither role is granted a remote-disable capability"],
               ["Least privilege, scoped tokens, short expiry",
                "no shared or long-lived API keys"],
               ["Server-side authorisation on every request",
                "never trust a client-side role claim"]],
              tone="secure", row_h=42)
    y += 36
    box(p, 44, y, 640, 168, "white", "FLEET OWNER CONSOLE",
        ["diagnostics · fault history · maintenance scheduling",
         "provenance verdicts, with repaired data marked",
         "audit-log export",
         "",
         "no remote immobilise, at any privilege level"],
        title_size=17, line_size=15, italic_from=4)
    box(p, 736, y, 620, 168, "white", "DRIVER APP",
        ["read-mostly health summary and alerts",
         "plain-language explanation of any active fault",
         "",
         "",
         "no command authority over the pack"],
        title_size=17, line_size=15, italic_from=4)
    y += 198
    box(p, 44, y, 1312, 92, "adv", "THE ATTACK CLASS THIS ANSWERS",
        ["The Indian auto-rickshaw incident was not data poisoning — it was "
         "control-plane abuse: an app issuing immobilise commands.",
         "It works precisely where the server trusts the client's claim about "
         "who it is. Here the server never does."],
        title_size=16, line_size=15.5, stroke_w=3)
    return footer(p, h, FOOT)

def sheet_sim():
    h = 910
    p = header(h, "Attack Simulator — research harness",
               "Not part of the production system. The instrument that "
               "generates labelled data for stage 6.", "S", "adv")
    y = table(p, 44, 158, 1312, ["Attack", "Description"],
              [["False data injection", "constant bias, ramp, or scaling on V / I / T"],
               ["Sensor drift", "slow bias accumulation — mimics genuine degradation, the hardest case"],
               ["Replay", "re-transmission of an earlier healthy window"],
               ["Spoofed anomaly", "fabricating a fault where none exists"],
               ["Masked fault", "hiding a genuine fault behind healthy-looking data — safety-critical"],
               ["Dropout / stuck-at", "frozen or missing channels"],
               ["Coordinated multi-channel", "consistent injection across V, I and T at once — the strongest adversary"]],
              tone="adv", row_h=42)
    y += 40
    box(p, 44, y, 640, 200, "white", "HOW IT IS SWEPT",
        ["Attack strength is swept, and detection rate is reported as a",
         "function of injection magnitude — not as a single number.",
         "",
         "Every attack experiment carries genuine-degradation negative",
         "controls, so the false-positive rate is measured alongside the",
         "detection rate.",
         "",
         "Cell-level splits throughout."],
        title_size=17, line_size=14.5)
    box(p, 736, y, 620, 200, "adv", "THE ADAPTIVE ADVERSARY",
        ["The honest test is an attacker who knows M1's constraint set and",
         "crafts injections that satisfy it.",
         "",
         "Coordinated multi-channel attack directly probes whether the",
         "constraint set is sufficient — if a physically self-consistent",
         "forgery exists, that is the finding, and it must be reported.",
         "",
         "Reviewers will ask for this. Include it from the start."],
        title_size=16, line_size=14.5, italic_from=7)
    box(p, 44, y + 274, 1312, 92, "physics", "HEADLINE EXPERIMENT",
        ["M2 alone versus M1 + M2 + M4, under identical attacks. If the "
         "hybrid holds its diagnostic accuracy where the pure",
         "data-driven model is fooled, the thesis is demonstrated. That "
         "single comparison is the paper."],
        title_size=17, line_size=15.5, stroke_w=3.5)
    return footer(p, h, FOOT)

SHEETS = [
    ("00-overview.svg", overview),
    ("01-secure-ingestion.svg", sheet1),
    ("02-preprocessing.svg", sheet2),
    ("03-m1-physics-chemistry.svg", sheet3),
    ("04-m2-data-driven.svg", sheet4),
    ("05-m3-fusion.svg", sheet5),
    ("06-m4-provenance.svg", sheet6),
    ("07a-m6-repair.svg", sheet7a),
    ("07b-m5-diagnosis.svg", sheet7b),
    ("08-cloud-platform.svg", sheet8),
    ("09-attack-simulator.svg", sheet_sim),
]

# ===========================================================================
# printable page — every sheet inlined, so the file stands on its own
# ===========================================================================
TITLES = {
    "00-overview.svg": "Overview — the numbered map",
    "01-secure-ingestion.svg": "1 · L0 — Secure telemetry ingestion",
    "02-preprocessing.svg": "2 · L1 — Preprocessing",
    "03-m1-physics-chemistry.svg": "3 · M1 — Physics + chemistry informed model",
    "04-m2-data-driven.svg": "4 · M2 — Data-driven model",
    "05-m3-fusion.svg": "5 · M3 — Fusion",
    "06-m4-provenance.svg": "6 · M4 — XAI layer 1, provenance",
    "07a-m6-repair.svg": "7a · M6 — Physics-constrained repair",
    "07b-m5-diagnosis.svg": "7b · M5 — XAI layer 2, diagnosis",
    "08-cloud-platform.svg": "8 · L5 — Cloud BMS platform",
    "09-attack-simulator.svg": "S · Attack simulator (research harness)",
}

PRINT_HEAD = """<!doctype html>
<meta charset="utf-8">
<title>Architecture — printable sheet set</title>
<style>
  @page { size: A4 landscape; margin: 10mm; }
  html, body { margin: 0; background: #fff; color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                 Helvetica, Arial, sans-serif; }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 24px; }
  .sheet { page-break-after: always; break-after: page; margin: 0 0 48px; }
  .sheet:last-child { page-break-after: auto; break-after: auto; }
  .sheet svg { width: 100%; height: auto; display: block; }
  .cap { font-size: 12px; color: #94a3b8; margin: 6px 0 0; }
  .cover { page-break-after: always; break-after: page; }
  .cover h1 { font-size: 30px; margin: 0 0 6px; }
  .cover p { color: #475569; margin: 0 0 22px; font-size: 15px; }
  .cover ul { font-size: 15px; line-height: 2; padding-left: 20px;
              list-style: none; }
  .cover li b { display: inline-block; min-width: 42px; }
  .hint { border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px 18px;
          font-size: 14px; color: #475569; margin-top: 24px; }
  @media print { .hint { display: none; } .wrap { padding: 0; } }
</style>
<div class="wrap">
<div class="cover">
  <h1>Secure and Explainable AI Framework for EV Battery Diagnostics</h1>
  <p>Architecture, one stage per page. Sheet 00 is the map; every numbered
     block on it has its own sheet.</p>
  <ul>"""


def write_print_page(svgs):
    """One self-contained HTML page: cover, then a sheet per printed page."""
    import re as _re
    parts = [PRINT_HEAD]
    for name, _ in SHEETS[1:]:
        num, rest = TITLES[name].split(" · ", 1)
        parts.append("    <li><b>%s</b> %s</li>" % (num, rest))
    parts.append("""  </ul>
  <div class="hint">To print: File &rarr; Print, choose <b>A4 landscape</b>,
     margins <b>default</b>, and enable <b>background graphics</b>.
     &ldquo;Save as PDF&rdquo; from the same dialog gives you the whole set as
     one file. Every sheet is embedded in this page, so it works offline and
     can be moved on its own.</div>
</div>""")
    for name, svg in svgs:
        body = _re.sub(r'\swidth="\d+"\sheight="\d+"', '', svg.strip(), count=1)
        parts.append('<div class="sheet">\n%s\n<p class="cap">%s</p></div>'
                     % (body, TITLES[name]))
    parts.append("</div>")
    path = os.path.join(HERE, "print.html")
    with open(path, "w") as f:
        f.write("\n".join(parts) + "\n")
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    built = []
    for name, fn in SHEETS:
        svg = fn()
        write(name, svg)
        built.append((name, svg))
        print("  svg/" + name)
    write_print_page(built)
    print("  print.html")
