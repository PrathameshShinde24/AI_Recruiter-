#!/usr/bin/env python3
"""Generate the approach deck as a 16:9 PDF (and an editable PPTX).

    python docs/build_deck.py

Outputs:
    docs/Redrob_Ranker_Approach.pdf
    docs/Redrob_Ranker_Approach.pptx
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor, Color
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

# ---- 16:9 canvas -----------------------------------------------------------
W, H = 13.333 * inch, 7.5 * inch
M = 0.7 * inch

INK = HexColor("#0F2330")
NAVY = HexColor("#143850")
ACCENT = HexColor("#2EC4B6")
ACCENT2 = HexColor("#FF6B6B")
AMBER = HexColor("#F4A261")
LIGHT = HexColor("#F4F7F9")
CARD = HexColor("#FFFFFF")
GREY = HexColor("#5A6B75")
LINE = HexColor("#D7E0E5")
WHITE = HexColor("#FFFFFF")

OUT = Path(__file__).resolve().parent


def _wrap(c, text, font, size, max_w):
    c.setFont(font, size)
    max_w *= 0.95  # safety margin: some glyphs (em-dash, curly quotes) mis-measure
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if c.stringWidth(t, font, size) <= max_w:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


class Deck:
    def __init__(self, path):
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.n = 0

    def _bg(self):
        self.c.setFillColor(LIGHT)
        self.c.rect(0, 0, W, H, fill=1, stroke=0)

    def _footer(self):
        self.c.setFillColor(GREY)
        self.c.setFont("Helvetica", 8)
        self.c.drawString(M, 0.32 * inch, "Redrob Intelligent Candidate Ranker")
        self.c.drawRightString(W - M, 0.32 * inch, f"{self.n}")

    def header(self, kicker, title):
        self._bg()
        self.c.setFillColor(ACCENT)
        self.c.rect(0, H - 0.18 * inch, W, 0.18 * inch, fill=1, stroke=0)
        self.c.setFillColor(GREY)
        self.c.setFont("Helvetica-Bold", 11)
        self.c.drawString(M, H - 0.78 * inch, kicker.upper())
        self.c.setFillColor(INK)
        self.c.setFont("Helvetica-Bold", 26)
        for i, line in enumerate(_wrap(self.c, title, "Helvetica-Bold", 26, W - 2 * M)):
            self.c.drawString(M, H - (1.18 + i * 0.42) * inch, line)
        self.c.setStrokeColor(LINE)
        self.c.setLineWidth(1)
        self.c.line(M, H - 1.5 * inch, W - M, H - 1.5 * inch)

    def card(self, x, y, w, h, fill=CARD, radius=10, stroke=LINE):
        self.c.setFillColor(fill)
        self.c.setStrokeColor(stroke)
        self.c.setLineWidth(1)
        self.c.roundRect(x, y, w, h, radius, fill=1, stroke=1)

    def chip(self, x, y, text, color):
        w = self.c.stringWidth(text, "Helvetica-Bold", 9) + 14
        self.c.setFillColor(color)
        self.c.roundRect(x, y, w, 16, 8, fill=1, stroke=0)
        self.c.setFillColor(WHITE)
        self.c.setFont("Helvetica-Bold", 9)
        self.c.drawString(x + 7, y + 4, text)
        return w

    def page(self):
        self._footer()
        self.c.showPage()
        self.n += 1

    def save(self):
        self.c.save()


# ---------------------------------------------------------------------------
def title_slide(d: Deck):
    d.n = 1
    d.c.setFillColor(INK)
    d.c.rect(0, 0, W, H, fill=1, stroke=0)
    d.c.setFillColor(ACCENT)
    d.c.rect(0, 0, 0.22 * inch, H, fill=1, stroke=0)
    d.c.setFillColor(ACCENT)
    d.c.setFont("Helvetica-Bold", 12)
    d.c.drawString(M, H - 1.6 * inch, "INTELLIGENT CANDIDATE DISCOVERY & RANKING CHALLENGE")
    d.c.setFillColor(WHITE)
    d.c.setFont("Helvetica-Bold", 40)
    d.c.drawString(M, H - 2.75 * inch, "Ranking candidates the way")
    d.c.drawString(M, H - 3.35 * inch, "a great recruiter would.")
    d.c.setFillColor(HexColor("#9FB3BD"))
    for i, line in enumerate(_wrap(
        d.c,
        "A transparent, fully-offline ranker that reads what a job description "
        "means — not just the keywords it contains — and defends against "
        "keyword-stuffers, behavioral ghosts, and impossible honeypot profiles.",
        "Helvetica", 14, 9.5 * inch)):
        d.c.setFont("Helvetica", 14)
        d.c.drawString(M, H - (4.15 + i * 0.34) * inch, line)
    # stat chips
    y = 1.4 * inch
    stats = [("Candidates ranked", "100,000", ACCENT),
             ("Runtime on CPU", "~100 s", ACCENT),
             ("Honeypots in top-100", "0%", ACCENT2),
             ("LLM calls at rank time", "0", AMBER)]
    cw = 2.7 * inch
    gap = (W - 2 * M - len(stats) * cw) / (len(stats) - 1)
    for i, (label, val, col) in enumerate(stats):
        x = M + i * (cw + gap)
        d.card(x, y, cw, 0.95 * inch, fill=HexColor("#1B2E3A"), stroke=NAVY)
        d.c.setFillColor(col)
        d.c.setFont("Helvetica-Bold", 22)
        d.c.drawString(x + 0.2 * inch, y + 0.46 * inch, val)
        d.c.setFillColor(HexColor("#9FB3BD"))
        d.c.setFont("Helvetica", 9)
        d.c.drawString(x + 0.2 * inch, y + 0.2 * inch, label)
    d.c.showPage()
    d.n = 2


def problem_slide(d: Deck):
    d.header("The problem", "Keyword filters can't see what actually matters")
    d.c.setFillColor(GREY)
    d.c.setFont("Helvetica", 12.5)
    d.c.drawString(M, H - 1.82 * inch,
                   "The JD says it plainly: the best answer is not the profile with the most "
                   "AI keywords. Four traps punish keyword-only ranking:")

    cards = [
        ("Keyword-stuffers", "“Marketing Manager” listing 9 AI skills",
         "All the right words, none of the substance.", ACCENT2),
        ("Plain-language Tier-5s", "“Built a recommendation system at a product company”",
         "The right substance, none of the buzzwords.", ACCENT),
        ("Behavioral ghosts", "Perfect profile, 5% response rate, inactive 6 months",
         "Looks ideal — but not actually hireable.", AMBER),
        ("Honeypots (~80)", "8 yrs at a 3-yr-old company; expert in 10 unused skills",
         "Impossible profiles. >10% in top-100 = disqualified.", ACCENT2),
    ]
    cw, ch, gap = (W - 2 * M - 0.4 * inch) / 2, 1.55 * inch, 0.4 * inch
    for i, (t, ex, why, col) in enumerate(cards):
        col_i, row_i = i % 2, i // 2
        x = M + col_i * (cw + gap)
        y = H - 3.7 * inch - row_i * (ch + 0.3 * inch)
        d.card(x, y, cw, ch)
        d.c.setFillColor(col)
        d.c.roundRect(x, y, 0.12 * inch, ch, 0, fill=1, stroke=0)
        d.c.setFillColor(INK)
        d.c.setFont("Helvetica-Bold", 14)
        d.c.drawString(x + 0.3 * inch, y + ch - 0.4 * inch, t)
        d.c.setFillColor(GREY)
        d.c.setFont("Helvetica-Oblique", 10.5)
        for j, ln in enumerate(_wrap(d.c, ex, "Helvetica-Oblique", 10.5, cw - 0.5 * inch)):
            d.c.drawString(x + 0.3 * inch, y + ch - (0.68 + j * 0.22) * inch, ln)
        d.c.setFillColor(NAVY)
        d.c.setFont("Helvetica", 10.5)
        for j, ln in enumerate(_wrap(d.c, why, "Helvetica", 10.5, cw - 0.5 * inch)):
            d.c.drawString(x + 0.3 * inch, y + 0.5 * inch - j * 0.22 * inch, ln)
    d.page()


def principle_slide(d: Deck):
    d.header("Design principle", "Read the profile — don’t just embed it")
    y = H - 2.2 * inch
    pts = [
        ("Role & career evidence over keywords",
         "Classify the whole career into job families. A non-technical career scores ~0 "
         "on role fit no matter how many AI skills are listed."),
        ("Trust, not presence",
         "A skill counts only when endorsed, used for a sustained time, and ideally verified "
         "by a Redrob assessment score. Bare “expert” claims barely register."),
        ("Understand intent, not vocabulary",
         "Mine career text for evidence of building ranking / search / recsys systems, so a "
         "plain-language Tier-5 surfaces even without buzzwords."),
        ("Availability is a modifier, not a tiebreaker",
         "Behavioral signals down-weight ghosts within bounds — they never let a weak "
         "profile leapfrog a strong one."),
        ("Explainable by construction",
         "Every score decomposes into named components, so each ranking carries an honest, "
         "grounded reason — and is defensible line by line."),
    ]
    for i, (h, b) in enumerate(pts):
        yy = y - i * 0.92 * inch
        d.c.setFillColor(ACCENT)
        d.c.circle(M + 0.12 * inch, yy + 0.05 * inch, 0.11 * inch, fill=1, stroke=0)
        d.c.setFillColor(WHITE)
        d.c.setFont("Helvetica-Bold", 11)
        d.c.drawCentredString(M + 0.12 * inch, yy + 0.0 * inch, str(i + 1))
        d.c.setFillColor(INK)
        d.c.setFont("Helvetica-Bold", 14)
        d.c.drawString(M + 0.5 * inch, yy, h)
        d.c.setFillColor(GREY)
        d.c.setFont("Helvetica", 11.5)
        for j, ln in enumerate(_wrap(d.c, b, "Helvetica", 11.5, W - 2 * M - 0.5 * inch)):
            d.c.drawString(M + 0.5 * inch, yy - (0.26 + j * 0.22) * inch, ln)
    d.page()


def architecture_slide(d: Deck):
    d.header("Architecture", "How one composite score is built")
    # Pipeline boxes
    cy = H - 2.5 * inch
    boxes = [
        ("Candidate\nJSONL (100K)", NAVY),
        ("Feature\nextraction", ACCENT),
        ("Semantic\nbackend", ACCENT),
        ("Composite\nscoring", ACCENT),
        ("Top-100 CSV\n+ reasoning", ACCENT2),
    ]
    bw, bh = 1.9 * inch, 1.0 * inch
    gap = (W - 2 * M - len(boxes) * bw) / (len(boxes) - 1)
    for i, (t, col) in enumerate(boxes):
        x = M + i * (bw + gap)
        d.card(x, cy, bw, bh, fill=WHITE, stroke=col)
        d.c.setFillColor(col)
        d.c.roundRect(x, cy + bh - 0.14 * inch, bw, 0.14 * inch, 0, fill=1, stroke=0)
        d.c.setFillColor(INK)
        d.c.setFont("Helvetica-Bold", 12)
        for j, ln in enumerate(t.split("\n")):
            d.c.drawCentredString(x + bw / 2, cy + bh / 2 - 0.05 * inch - j * 0.22 * inch + 0.1 * inch, ln)
        if i < len(boxes) - 1:
            d.c.setStrokeColor(GREY)
            d.c.setLineWidth(2)
            ax = x + bw + 0.04 * inch
            d.c.line(ax, cy + bh / 2, ax + gap - 0.08 * inch, cy + bh / 2)
            d.c.setFillColor(GREY)
            tip_x, mid_y = ax + gap - 0.08 * inch, cy + bh / 2
            path = d.c.beginPath()
            path.moveTo(tip_x, mid_y)
            path.lineTo(tip_x - 0.12 * inch, mid_y + 0.06 * inch)
            path.lineTo(tip_x - 0.12 * inch, mid_y - 0.06 * inch)
            path.close()
            d.c.drawPath(path, fill=1, stroke=0)

    # The formula
    fy = cy - 1.5 * inch
    d.card(M, fy, W - 2 * M, 1.1 * inch, fill=HexColor("#EAF6F4"), stroke=ACCENT)
    d.c.setFillColor(INK)
    d.c.setFont("Courier-Bold", 13)
    d.c.drawString(M + 0.4 * inch, fy + 0.78 * inch, "base   = sum( w_i * component_i )      # 8 fit components in [0,1]")
    d.c.drawString(M + 0.4 * inch, fy + 0.52 * inch, "base  -= sum( penalty_j )             # JD 'do-NOT-want' list")
    d.c.drawString(M + 0.4 * inch, fy + 0.26 * inch, "score  = clip(base) * behavioral_multiplier   # bounded availability")
    d.c.drawString(M + 0.4 * inch, fy + 0.02 * inch, "score  = honeypot_floor   if profile is internally impossible")

    d.c.setFillColor(GREY)
    d.c.setFont("Helvetica-Oblique", 11)
    d.c.drawString(M, fy - 0.45 * inch,
                   "Single streaming pass + vectorised semantic scoring + O(N log N) sort → ~100s for 100K on CPU, no network.")
    d.page()


def components_slide(d: Deck):
    d.header("Scoring components", "Eight fit signals — weighted to beat the traps")
    rows = [
        ("Role fit", "0.24", "Is their career actually ML engineering?", "Keyword-stuffers → ~0"),
        ("Career evidence", "0.20", "Did they build ranking/search/recsys for real?", "Surfaces Tier-5s"),
        ("Skill fit", "0.18", "Trust-weighted must-have skills", "Lazy keyword lists"),
        ("Semantic fit", "0.16", "Contextual relevance beyond keywords", "Stuffers & Tier-5s"),
        ("Experience fit", "0.10", "Inside / near the 5–9y band (soft)", "—"),
        ("Location fit", "0.06", "Pune / Noida / India-relocatable", "—"),
        ("Nice-to-have", "0.04", "LoRA/PEFT, learning-to-rank, OSS, HR-tech", "—"),
        ("Education fit", "0.02", "Institution tier + relevant field", "—"),
    ]
    x0, y0 = M, H - 2.05 * inch
    colw = [2.0 * inch, 0.8 * inch, 5.0 * inch, 3.0 * inch]
    heads = ["Component", "Weight", "What it captures", "Trap it beats"]
    d.c.setFillColor(NAVY)
    d.c.roundRect(x0, y0, sum(colw), 0.38 * inch, 5, fill=1, stroke=0)
    d.c.setFillColor(WHITE)
    d.c.setFont("Helvetica-Bold", 11)
    cx = x0 + 0.15 * inch
    for h, w in zip(heads, colw):
        d.c.drawString(cx, y0 + 0.12 * inch, h)
        cx += w
    rh = 0.5 * inch
    for i, r in enumerate(rows):
        ry = y0 - (i + 1) * rh
        if i % 2 == 0:
            d.c.setFillColor(WHITE)
            d.c.rect(x0, ry, sum(colw), rh, fill=1, stroke=0)
        cx = x0 + 0.15 * inch
        for j, (val, w) in enumerate(zip(r, colw)):
            if j == 0:
                d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 11.5)
            elif j == 1:
                d.c.setFillColor(ACCENT); d.c.setFont("Helvetica-Bold", 12)
            elif j == 3:
                d.c.setFillColor(ACCENT2 if val != "—" else LINE); d.c.setFont("Helvetica-Bold", 10.5)
            else:
                d.c.setFillColor(GREY); d.c.setFont("Helvetica", 10.5)
            d.c.drawString(cx, ry + 0.17 * inch, val)
            cx += w
        d.c.setStrokeColor(LINE); d.c.setLineWidth(0.5)
        d.c.line(x0, ry, x0 + sum(colw), ry)
    d.page()


def trust_slide(d: Deck):
    d.header("The decisive idea", "Trust, not presence — and a role gate")
    cw = (W - 2 * M - 0.4 * inch) / 2
    # Left: skill trust
    x = M; y = H - 4.7 * inch; h = 3.0 * inch
    d.card(x, y, cw, h)
    d.c.setFillColor(ACCENT); d.c.setFont("Helvetica-Bold", 15)
    d.c.drawString(x + 0.3 * inch, y + h - 0.45 * inch, "Skill trust")
    d.c.setFillColor(INK); d.c.setFont("Courier-Bold", 11)
    d.c.drawString(x + 0.3 * inch, y + h - 0.95 * inch, "trust = proficiency")
    d.c.setFont("Courier", 10.5); d.c.setFillColor(GREY)
    for j, ln in enumerate([
        "      × (endorsements, log-scaled)",
        "      × (duration used, ~3y = full)",
        "  → 0.4·trust + 0.6·assessment_score",
        "        (if Redrob-verified)",
    ]):
        d.c.drawString(x + 0.3 * inch, y + h - (1.25 + j * 0.26) * inch, ln)
    d.c.setFillColor(NAVY); d.c.setFont("Helvetica", 11)
    for j, ln in enumerate(_wrap(d.c,
        "Guard: “expert” with 0 months used → trust collapses. A 9-skill keyword "
        "list with 0 endorsements earns almost nothing.", "Helvetica", 11, cw - 0.6 * inch)):
        d.c.drawString(x + 0.3 * inch, y + 0.7 * inch - j * 0.24 * inch, ln)
    # Right: role gate
    x2 = M + cw + 0.4 * inch
    d.card(x2, y, cw, h)
    d.c.setFillColor(ACCENT2); d.c.setFont("Helvetica-Bold", 15)
    d.c.drawString(x2 + 0.3 * inch, y + h - 0.45 * inch, "Role / career gate")
    d.c.setFillColor(NAVY); d.c.setFont("Helvetica", 11.5)
    for j, ln in enumerate(_wrap(d.c,
        "role_fit blends current-title alignment, best career-title alignment, and the "
        "fraction of career months spent in aligned work.", "Helvetica", 11.5, cw - 0.6 * inch)):
        d.c.drawString(x2 + 0.3 * inch, y + h - (0.85 + j * 0.24) * inch, ln)
    d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 11.5)
    d.c.drawString(x2 + 0.3 * inch, y + 1.35 * inch, "Result for a keyword-stuffer:")
    d.c.setFillColor(GREY); d.c.setFont("Helvetica", 11)
    d.c.drawString(x2 + 0.3 * inch, y + 1.08 * inch, "Marketing title → role_fit ≈ 0")
    d.c.drawString(x2 + 0.3 * inch, y + 0.84 * inch, "0-month skills → skill_fit low")
    d.c.setFillColor(ACCENT2); d.c.setFont("Helvetica-Bold", 12)
    d.c.drawString(x2 + 0.3 * inch, y + 0.5 * inch, "→ collapses far below the cutoff.")
    d.page()


def defenses_slide(d: Deck):
    d.header("Trap defenses", "Penalties, availability & honeypot quarantine")
    cw = (W - 2 * M - 0.8 * inch) / 3
    h = 3.2 * inch
    y = H - 4.9 * inch
    cards = [
        ("Penalties", ACCENT2, [
            "services_only (no product co.)",
            "pure_research (no production)",
            "langchain_wrapper_only",
            "title_chaser (~1.5y hops)",
            "cv_speech_dominant (no NLP/IR)",
            "stale_no_code",
        ], "Straight from the JD’s explicit “do NOT want” list."),
        ("Behavioral multiplier", AMBER, [
            "last-active recency",
            "recruiter response rate",
            "interview completion",
            "notice period / open-to-work",
        ], "One bounded factor in [0.62, 1.05]: ghosts slip, strong profiles don’t vanish."),
        ("Honeypot quarantine", ACCENT, [
            "tenure > dates allow",
            "tenure > stated experience",
            "expert skills, 0 months used",
            "negative timelines",
        ], "Detect impossibilities, not IDs. ~35/100K flagged, high precision, 0% in top-100."),
    ]
    for i, (t, col, items, foot) in enumerate(cards):
        x = M + i * (cw + 0.4 * inch)
        d.card(x, y, cw, h)
        d.c.setFillColor(col); d.c.roundRect(x, y + h - 0.14 * inch, cw, 0.14 * inch, 0, fill=1, stroke=0)
        d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 13.5)
        d.c.drawString(x + 0.25 * inch, y + h - 0.5 * inch, t)
        d.c.setFillColor(GREY); d.c.setFont("Helvetica", 10.5)
        for j, it in enumerate(items):
            d.c.setFillColor(col)
            d.c.rect(x + 0.27 * inch, y + h - (0.82 + j * 0.30) * inch + 0.02 * inch, 0.08 * inch, 0.08 * inch, fill=1, stroke=0)
            d.c.setFillColor(NAVY)
            d.c.drawString(x + 0.45 * inch, y + h - (0.84 + j * 0.30) * inch, it)
        d.c.setFillColor(GREY); d.c.setFont("Helvetica-Oblique", 9.5)
        fy = y + 0.5 * inch
        for j, ln in enumerate(_wrap(d.c, foot, "Helvetica-Oblique", 9.5, cw - 0.5 * inch)):
            d.c.drawString(x + 0.25 * inch, fy - j * 0.18 * inch, ln)
    d.page()


def semantic_compute_slide(d: Deck):
    d.header("Semantic backend & compute", "Quality where it helps, offline where it counts")
    cw = (W - 2 * M - 0.4 * inch) / 2
    y = H - 4.4 * inch; h = 2.7 * inch
    d.card(M, y, cw, h)
    d.c.setFillColor(ACCENT); d.c.setFont("Helvetica-Bold", 14)
    d.c.drawString(M + 0.3 * inch, y + h - 0.45 * inch, "Two interchangeable backends")
    d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 11.5)
    d.c.drawString(M + 0.3 * inch, y + h - 0.9 * inch, "Dense (optional, best quality)")
    d.c.setFillColor(GREY); d.c.setFont("Helvetica", 10.5)
    for j, ln in enumerate(_wrap(d.c, "Precomputed bge-small embeddings vs. JD-aspect vectors. "
                                 "Embedding happens ahead of time → ranking stays offline.",
                                 "Helvetica", 10.5, cw - 0.6 * inch)):
        d.c.drawString(M + 0.3 * inch, y + h - (1.15 + j * 0.21) * inch, ln)
    d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 11.5)
    d.c.drawString(M + 0.3 * inch, y + 0.85 * inch, "TF-IDF (default, always available)")
    d.c.setFillColor(GREY); d.c.setFont("Helvetica", 10.5)
    for j, ln in enumerate(_wrap(d.c, "Pure scikit-learn hashing TF-IDF on the pool. No downloads, "
                                 "no network, in budget. Structured signals carry trap-avoidance.",
                                 "Helvetica", 10.5, cw - 0.6 * inch)):
        d.c.drawString(M + 0.3 * inch, y + 0.6 * inch - j * 0.21 * inch, ln)

    # compute compliance table
    x2 = M + cw + 0.4 * inch
    d.card(x2, y, cw, h, fill=HexColor("#EAF6F4"), stroke=ACCENT)
    d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 14)
    d.c.drawString(x2 + 0.3 * inch, y + h - 0.45 * inch, "Compute compliance")
    rows = [("Runtime", "≤ 5 min", "~100 s"),
            ("Memory", "≤ 16 GB", "~2–3 GB (streamed)"),
            ("Compute", "CPU only", "no GPU"),
            ("Network", "off", "no API/LLM calls")]
    for j, (a, b, cc) in enumerate(rows):
        ry = y + h - (0.95 + j * 0.45) * inch
        d.c.setFillColor(NAVY); d.c.setFont("Helvetica-Bold", 11)
        d.c.drawString(x2 + 0.3 * inch, ry, a)
        d.c.setFillColor(GREY); d.c.setFont("Helvetica", 10.5)
        d.c.drawString(x2 + 1.5 * inch, ry, b)
        d.c.setFillColor(ACCENT); d.c.setFont("Helvetica-Bold", 11)
        d.c.drawRightString(x2 + cw - 0.3 * inch, ry, cc)
        d.c.setStrokeColor(HexColor("#CDE7E2")); d.c.line(x2 + 0.3 * inch, ry - 0.12 * inch, x2 + cw - 0.3 * inch, ry - 0.12 * inch)
    d.page()


def results_slide(d: Deck):
    d.header("Results", "What the top-100 looks like on the full pool")
    # Big numbers
    stats = [("86", "AI/ML engineers in top-100", ACCENT),
             ("13", "data scientists in top-100", ACCENT),
             ("0%", "non-technical titles", ACCENT2),
             ("0%", "honeypots in top-100", ACCENT2)]
    bw = (W - 2 * M - 0.9 * inch) / 4
    y = H - 3.4 * inch
    for i, (v, l, col) in enumerate(stats):
        x = M + i * (bw + 0.3 * inch)
        d.card(x, y, bw, 1.4 * inch)
        d.c.setFillColor(col); d.c.setFont("Helvetica-Bold", 34)
        d.c.drawString(x + 0.25 * inch, y + 0.7 * inch, v)
        d.c.setFillColor(GREY); d.c.setFont("Helvetica", 10)
        for j, ln in enumerate(_wrap(d.c, l, "Helvetica", 10, bw - 0.4 * inch)):
            d.c.drawString(x + 0.25 * inch, y + 0.42 * inch - j * 0.18 * inch, ln)
    # Example reasoning
    d.c.setFillColor(INK); d.c.setFont("Helvetica-Bold", 13)
    d.c.drawString(M, y - 0.6 * inch, "Grounded, rank-consistent reasoning (verbatim output):")
    examples = [
        ("#1  score 0.972",
         "Staff Machine Learning Engineer (AI/ML engineer), 7.0 yrs. Excellent fit: trusted retrieval/"
         "ranking skills (Semantic Search, pgvector, Pinecone); career shows building search/ranking/"
         "recsys at a product company."),
        ("#100  score 0.802",
         "ML Engineer (AI/ML engineer), 6.9 yrs. Reasonable fit: trusted retrieval/ranking skills; "
         "career shows building recsys at a product company. Main caveat: 90-day notice period."),
    ]
    ey = y - 1.0 * inch
    for tag, ex in examples:
        d.card(M, ey - 0.85 * inch, W - 2 * M, 0.8 * inch, fill=WHITE)
        d.c.setFillColor(ACCENT); d.c.setFont("Helvetica-Bold", 10.5)
        d.c.drawString(M + 0.25 * inch, ey - 0.28 * inch, tag)
        d.c.setFillColor(NAVY); d.c.setFont("Helvetica", 10)
        for j, ln in enumerate(_wrap(d.c, ex, "Helvetica", 10, W - 2 * M - 2.2 * inch)):
            d.c.drawString(M + 1.7 * inch, ey - (0.22 + j * 0.2) * inch, ln)
        ey -= 1.0 * inch
    d.page()


def closing_slide(d: Deck):
    d._bg()
    d.c.setFillColor(INK); d.c.rect(0, 0, W, H, fill=1, stroke=0)
    d.c.setFillColor(ACCENT); d.c.rect(0, 0, 0.22 * inch, H, fill=1, stroke=0)
    d.c.setFillColor(WHITE); d.c.setFont("Helvetica-Bold", 30)
    d.c.drawString(M, H - 2.0 * inch, "Reproduce in one command")
    d.c.setFillColor(HexColor("#1B2E3A")); d.c.roundRect(M, H - 3.0 * inch, 9.5 * inch, 0.7 * inch, 8, fill=1, stroke=0)
    d.c.setFillColor(ACCENT); d.c.setFont("Courier-Bold", 14)
    d.c.drawString(M + 0.3 * inch, H - 2.65 * inch, "python rank.py --candidates ./candidates.jsonl --out ./submission.csv")
    d.c.setFillColor(HexColor("#9FB3BD")); d.c.setFont("Helvetica", 13)
    for j, ln in enumerate([
        "✓  Fully offline, CPU-only, ~100s for 100,000 candidates",
        "✓  Validates clean against the official submission validator",
        "✓  Streamlit sandbox (app.py) for the hosted demo link",
        "✓  Every score decomposes into named, defensible components",
    ]):
        d.c.drawString(M, H - (3.6 + j * 0.42) * inch, ln)
    d.c.setFillColor(ACCENT); d.c.setFont("Helvetica-Bold", 13)
    d.c.drawString(M, 1.0 * inch, "Make hiring smarter — by understanding who fits, not who matches.")
    d.c.showPage()


def build_pdf():
    path = OUT / "Redrob_Ranker_Approach.pdf"
    d = Deck(path)
    title_slide(d)
    problem_slide(d)
    principle_slide(d)
    architecture_slide(d)
    components_slide(d)
    trust_slide(d)
    defenses_slide(d)
    semantic_compute_slide(d)
    results_slide(d)
    closing_slide(d)
    d.save()
    print(f"Wrote {path}")


if __name__ == "__main__":
    build_pdf()
