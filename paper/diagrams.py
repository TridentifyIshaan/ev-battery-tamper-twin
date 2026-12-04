"""Diagrams of the paper (Fig. 1 framework, Supplementary Fig. S1 threat model) as SVG.

paper/export_figures.py converts them to PDF with rsvg-convert; {{svgcite:...}} markers are
replaced there with the main paper's reference numbers.
"""


SVG_STYLE = 'font-family="Times New Roman, Times, serif"'
ARROW = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#3a3a3a"/></marker><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" '
         'markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b23a3a"/></marker></defs>')


def box(x, y, w, h, fill, lines, size=10.5, dash=False, stroke="#3a3a3a", text_fill="#111"):
    d = ' stroke-dasharray="4 3"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>']
    y0 = y + h / 2 - (len(lines) - 1) * size * 0.62
    for k, ln in enumerate(lines):
        wt = ' font-weight="bold"' if k == 0 else ""
        out.append(f'<text x="{x + w / 2}" y="{y0 + k * size * 1.24 + size * 0.35:.1f}" font-size="{size}" '
                   f'text-anchor="middle" fill="{text_fill}"{wt}>{ln}</text>')
    return "".join(out)


def arrow(d, red=False, dash=False):
    da = ' stroke-dasharray="3 3"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{"#b23a3a" if red else "#3a3a3a"}" stroke-width="1.1"{da} '
            f'marker-end="url(#{"ar" if red else "ah"})"/>')




def svg_threat():
    p = [f'<svg viewBox="0 0 720 200" xmlns="http://www.w3.org/2000/svg" {SVG_STYLE}>{ARROW}']
    nodes = [(6, ["Cells", "Li-ion string"]), (122, ["Sensors", "shunt / Hall (I),", "front end (V), NTC (T)"]),
             (238, ["BMS controller", "SoX, protection,", "balancing"]), (354, ["In-vehicle bus", "CAN / isoSPI,", "gateway"]),
             (470, ["Telematics unit", "cellular / Wi-Fi"]), (586, ["Cloud BMS", "fleet analytics,", "battery passport"])]
    for x, lines in nodes:
        p.append(box(x, 42, 110, 66, "#eef2f8" if x != 586 else "#f3f3f3", lines, size=9.8))
    for x, _ in nodes[:-1]:
        p.append(arrow(f"M{x + 111},75 H{x + 120}"))
    attacks = [(177, ["Bias, drift, gain or", "offset at the sensor"]), (409, ["Freeze or replay of bus", "messages; coordinated V-I"]),
               (641, ["Record manipulation,", "data poisoning"])]
    for x, lines in attacks:
        p.append(f'<path d="M{x - 7},4 l9,0 l-4,8 l7,0 l-12,14 l3,-10 l-6,0 z" fill="#b23a3a"/>')
        p.append(arrow(f"M{x},26 V40", red=True))
        tx, anc = (x - 12, "end") if x > 600 else (x + 10, "start")
        p.append(f'<text x="{tx}" y="12" font-size="9" fill="#b23a3a" text-anchor="{anc}">{lines[0]}</text>'
                 f'<text x="{tx}" y="24" font-size="9" fill="#b23a3a" text-anchor="{anc}">{lines[1]}</text>')
    p.append(box(238, 142, 466, 48, "#e8f3ea", ["Defence studied here: open-loop references (twin, charge-consistency and replay checks),",
                                               "run in the BMS controller or in the cloud, independent of the voltage channel under test"],
                 size=9.8, stroke="#3d9a5b"))
    p.append(arrow("M293,140 V110", dash=True))
    p.append(arrow("M641,140 V110", dash=True))
    p.append('<text x="10" y="160" font-size="9.5" fill="#555">Attack points (red) follow</text>'
             '<text x="10" y="173" font-size="9.5" fill="#555">the surfaces in main Refs. {{svgcite:murlidharan,naseri}}</text></svg>')
    return "".join(p)


def svg_framework():
    p = [f'<svg viewBox="0 0 720 300" xmlns="http://www.w3.org/2000/svg" {SVG_STYLE}>{ARROW}']
    p.append(box(4, 112, 98, 76, "#eef2f8", ["Telemetry", "V, I, T, time", "391 cells", "527,846 cycles"], size=10))
    p.append(box(122, 104, 118, 92, "#eef2f8", ["Ingestion and", "preprocessing", "trust tiers, SI units,", "clock repair,", "Q(V) alignment"], size=10))
    p.append(box(122, 228, 118, 56, "#f9e9e9", ["Attack injector", "evaluation copies", "of permitted tiers"], size=10, dash=True))
    p.append(box(264, 20, 154, 74, "#e8f3ea", ["Data-driven judge (M2)", "SoH from partial", "voltage-aligned curves"], size=10))
    p.append(box(264, 150, 154, 84, "#fbefe3", ["Open-loop references (M1)", "per-cell twin,", "charge-consistency check,", "repeat check vs. archive"], size=10))
    p.append(box(442, 150, 114, 84, "#fbefe3", ["Fused detector (M3)", "one 1% budget,", "onset-free scores", "per cycle"], size=10))
    p.append(box(264, 250, 292, 44, "#f3f3f3", ["Reference history: gated refit, re-baseline only if", "the anchor agrees, anchor twin at verified check-ups"], size=9.4))
    p.append(box(442, 20, 114, 74, "#f3f3f3", ["SoH gate", "estimate withheld", "on an alarm"], size=10))
    p.append(box(580, 20, 136, 84, "#1f4e9c", ["Outputs", "SoH, tamper flag,", "family, subsystem,", "explanation, repaired V"], size=10, text_fill="#fff"))
    p.append(box(580, 132, 136, 60, "#fbefe3", ["Diagnosis (M5)", "family, subsystem,", "rule tree, novelty"], size=10))
    p.append(box(580, 204, 136, 60, "#fbefe3", ["Repair (M6)", "debias, detrend or", "predict; flagged"], size=10))
    p += [arrow("M103,150 H120"), arrow("M241,135 C252,135 252,57 262,57"), arrow("M241,165 C252,165 252,192 262,192"),
          arrow("M181,226 V198", dash=True), arrow("M419,192 H440"), arrow("M419,57 H440"), arrow("M557,57 H578"),
          arrow("M557,180 C568,180 568,162 578,162"), arrow("M557,210 C568,210 568,234 578,234"),
          arrow("M499,148 V96", dash=True), arrow("M648,130 V106"), arrow("M340,248 V236", dash=True)]
    p.append('<text x="505" y="126" font-size="9" fill="#555">alarm</text></svg>')
    return "".join(p)
