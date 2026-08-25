const fs = require('fs');
const path = require('path');
const d = require('docx');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, HeadingLevel, PageBreak,
  AlignmentType, PageOrientation, BorderStyle,
} = d;

const DIR = process.argv[2];
const OUT = process.argv[3];

const sheets = [
  ["00-overview.png", "Overview — the numbered map", null,
   "The whole data path. Each major block is reduced to a number; the sheets that follow expand them one at a time. Stage 7 splits into 7a (repair) and 7b (diagnosis) because M5 and M6 are siblings rather than a sequence."],
  ["01-secure-ingestion.png", "L0 — Secure telemetry ingestion", "1",
   "The trust boundary. Everything downstream is stated as a conditional on these guarantees holding. Also where the telemetry (read) and command (write) planes are separated."],
  ["02-preprocessing.png", "L1 — Preprocessing", "2",
   "Turns heterogeneous cycler and field records into one feature frame. The one rule that matters: stages 3 and 4 must receive the same frame, or their disagreement stops being a security signal."],
  ["03-m1-physics-chemistry.png", "M1 — Physics + chemistry informed model", "3",
   "Formula-driven, calibrated once offline on the quarantined Tier T corpus. Three coupled sub-models, and the consistency vector that stage 6 depends on. The chemical-kinetics component is the novelty focus."],
  ["04-m2-data-driven.png", "M2 — Data-driven model", "4",
   "The strongest predictor we can fit from data — an empirical bake-off, not a prior commitment. Selection is by held-out cell-level performance, and there is no online retraining."],
  ["05-m3-fusion.png", "M3 — Fusion", "5",
   "Three candidate strategies compared. Residual fusion is the defensible default because the physics term is never learned from the attackable stream."],
  ["06-m4-provenance.png", "M4 — XAI layer 1 · Provenance", "6",
   "Is this fault real, or fabricated? The architecturally novel stage. The signature table is the discriminating logic; 'ambiguous' is a first-class output."],
  ["07a-m6-repair.png", "M6 — Physics-constrained repair", "7a",
   "When stage 6 says corrupted, reconstruct rather than discard — physics-based state reconstruction, not statistical imputation. Repaired samples stay flagged for life."],
  ["07b-m5-diagnosis.png", "M5 — XAI layer 2 · Diagnosis", "7b",
   "Where is the fault, and why? SHAP over the learned features plus physics-parameter attribution, required to agree. Disagreement between the two views is itself diagnostic."],
  ["08-cloud-platform.png", "L5 — Cloud BMS platform", "8",
   "Serves the result and records it in a form that cannot be quietly rewritten. Append-only audit log, role separation, and no remote immobilise at any privilege level."],
  ["09-attack-simulator.png", "Attack simulator — research harness", "S",
   "Not part of the production system: the offline instrument that generates labelled data for stage 6. Includes the adaptive adversary that knows M1's constraint set."],
];

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// A4 landscape, 12 mm margins → usable 273 mm wide
const MAX_W = 1010;   // px at 96 dpi
const MAX_H = 545;

const children = [];

// ---- cover -------------------------------------------------------------
children.push(new Paragraph({
  heading: HeadingLevel.TITLE,
  spacing: { after: 120 },
  children: [new TextRun("Secure and Explainable AI Framework for EV Battery Diagnostics")],
}));
children.push(new Paragraph({
  spacing: { after: 360 },
  border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "CBD5E1", space: 8 } },
  children: [new TextRun({
    text: "System architecture, one stage per page. Sheet 00 is the map; every numbered block on it has its own sheet.",
    color: "475569", size: 22,
  })],
}));
children.push(new Paragraph({
  spacing: { after: 200 },
  children: [new TextRun({ text: "Contents", bold: true, size: 26 })],
}));
for (const [, title, num] of sheets) {
  children.push(new Paragraph({
    spacing: { after: 100 },
    children: [
      new TextRun({ text: (num ? num : "00").padEnd(4, " ") + "\t", bold: true, size: 22 }),
      new TextRun({ text: title, size: 22 }),
    ],
  }));
}
children.push(new Paragraph({
  spacing: { before: 400 },
  children: [new TextRun({
    text: "Generated from diagrams/*.svg — see diagrams/make_diagrams.py in the repository. "
        + "Edit this document freely; the source sheets are regenerated separately.",
    italics: true, color: "94A3B8", size: 18,
  })],
}));
children.push(new Paragraph({ children: [new PageBreak()] }));

// ---- one page per sheet -------------------------------------------------
sheets.forEach(([file, title, num, blurb], i) => {
  const p = path.join(DIR, file);
  const { w, h } = pngSize(p);
  const scale = Math.min(MAX_W / w, MAX_H / h);

  children.push(new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { after: 60 },
    children: [new TextRun(num ? `${num} · ${title}` : title)],
  }));
  children.push(new Paragraph({
    spacing: { after: 200 },
    children: [new TextRun({ text: blurb, color: "475569", size: 20 })],
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 120 },
    children: [new ImageRun({
      type: "png",
      data: fs.readFileSync(p),
      transformation: { width: Math.round(w * scale), height: Math.round(h * scale) },
    })],
  }));
  children.push(new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({
      text: `Sheet ${file.replace(/\.png$/, "")}`,
      color: "94A3B8", size: 16, italics: true,
    })],
  }));
  if (i < sheets.length - 1) {
    children.push(new Paragraph({ children: [new PageBreak()] }));
  }
});

const doc = new Document({
  creator: "EV Battery Framework",
  title: "System architecture — sheet set",
  styles: {
    default: {
      document: { run: { font: "Calibri", size: 22 } },
      heading1: { run: { font: "Calibri", size: 34, bold: true, color: "0F172A" },
                  paragraph: { spacing: { after: 80 } } },
      title: { run: { font: "Calibri", size: 44, bold: true, color: "0F172A" } },
    },
  },
  sections: [{
    properties: {
      page: {
        size: { orientation: PageOrientation.LANDSCAPE },
        margin: { top: 680, right: 680, bottom: 680, left: 680 },
      },
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log("wrote", OUT, (buf.length / 1024).toFixed(0) + " KB");
});
