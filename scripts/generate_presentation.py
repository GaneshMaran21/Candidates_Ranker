"""Generate presentation PDF for hackathon submission."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "presentation.pdf"


class Deck(FPDF):
    def chapter_title(self, title: str) -> None:
        self.set_font("Helvetica", "B", 16)
        self.multi_cell(0, 10, title)
        self.ln(2)

    def body(self, text: str) -> None:
        self.set_font("Helvetica", "", 11)
        self.multi_cell(0, 6, text)
        self.ln(2)


def build_pdf() -> None:
    pdf = Deck()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.chapter_title("Redrob Data & AI Challenge")
    pdf.body(
        "Team submission: Intelligent Candidate Discovery & Ranking for a Senior AI Engineer "
        "role owning search, retrieval, and matching at Redrob."
    )

    sections = [
        (
            "Problem",
            "Recruiters miss strong candidates when systems rely on keyword filters. "
            "The dataset includes keyword stuffers, recycled profiles, behavioral twins, "
            "and about 80 honeypots with subtly impossible records.",
        ),
        (
            "Target role",
            "Senior AI Engineer for Redrob intelligence layer: hybrid retrieval, embeddings, "
            "learning-to-rank, evaluation frameworks, production Python, and product-company experience.",
        ),
        (
            "Architecture",
            "Offline precompute: MiniLM embeddings plus BM25 index. Online rank.py streams 100K candidates, "
            "applies trap penalties, hybrid fit score, behavioral modifier, and fact-based reasoning.",
        ),
        (
            "Why hybrid beats keywords",
            "Title and career coherence are the decisive signal. Skills are weighted by endorsements, "
            "duration, and Redrob assessments to penalize lazy keyword stuffing.",
        ),
        (
            "Trap handling",
            "Penalties for AI-curious templates, title/summary mismatch, recycled career blocks, "
            "consulting-only careers, and honeypot inconsistencies.",
        ),
        (
            "Behavioral signals",
            "Availability multiplier using open-to-work, response rate, notice period, recency, "
            "and recruiter saves - never enough to rescue a poor role fit.",
        ),
        (
            "Compute compliance",
            "rank.py is CPU-only, offline, uses memmapped embeddings, and targets under 5 minutes on 16 GB RAM.",
        ),
        (
            "Deliverables",
            "GitHub repo, submission.csv, HuggingFace Space sandbox, submission_metadata.yaml, and this deck.",
        ),
    ]

    for title, text in sections:
        pdf.chapter_title(title)
        pdf.body(text)

    pdf.chapter_title("Team interview prep")
    pdf.body(
        "Member A: trap detection and role-fit features. "
        "Member B: precompute pipeline and performance. "
        "Member C: Streamlit sandbox and reproducibility docs. "
        "Member D: reasoning audit and presentation."
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build_pdf()
