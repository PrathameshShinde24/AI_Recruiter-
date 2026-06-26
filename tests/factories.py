"""Builders for synthetic candidates matching the Redrob schema (for tests)."""

from __future__ import annotations


def _signals(**over):
    base = dict(
        profile_completeness_score=90.0, signup_date="2025-01-01",
        last_active_date="2026-06-01", open_to_work_flag=True,
        profile_views_received_30d=20, applications_submitted_30d=3,
        recruiter_response_rate=0.7, avg_response_time_hours=12.0,
        skill_assessment_scores={}, connection_count=300,
        endorsements_received=50, notice_period_days=30,
        expected_salary_range_inr_lpa={"min": 20.0, "max": 40.0},
        preferred_work_mode="hybrid", willing_to_relocate=True,
        github_activity_score=55.0, search_appearance_30d=100,
        saved_by_recruiters_30d=6, interview_completion_rate=0.9,
        offer_acceptance_rate=0.7, verified_email=True, verified_phone=True,
        linkedin_connected=True,
    )
    base.update(over)
    return base


def _skill(name, prof="advanced", endo=25, dur=30):
    return {"name": name, "proficiency": prof, "endorsements": endo, "duration_months": dur}


def candidate(cid, *, title, summary, skills, history, yoe, location="Pune",
              country="India", signals=None, education=None):
    return {
        "candidate_id": cid,
        "profile": {
            "anonymized_name": "Test Person", "headline": title, "summary": summary,
            "location": location, "country": country, "years_of_experience": yoe,
            "current_title": title, "current_company": history[0]["company"],
            "current_company_size": "201-500",
            "current_industry": history[0].get("industry", "Software"),
        },
        "career_history": history,
        "education": education or [{
            "institution": "IIT", "degree": "B.Tech", "field_of_study": "Computer Science",
            "start_year": 2012, "end_year": 2016, "grade": "8.5", "tier": "tier_1"}],
        "skills": skills,
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": signals or _signals(),
    }


def _job(company, title, months, industry="Software", current=False,
         start="2020-01-01", end="2023-01-01", desc=""):
    return {"company": company, "title": title, "start_date": start, "end_date": end,
            "duration_months": months, "is_current": current, "industry": industry,
            "company_size": "201-500", "description": desc}


def strong_fit():
    return candidate(
        "CAND_0000001", title="Senior Machine Learning Engineer", yoe=7.0,
        summary="Built and shipped semantic search and ranking systems to real users at a product company. "
                "Owned embeddings retrieval, FAISS index refresh, and NDCG/MRR evaluation and A/B testing.",
        skills=[_skill("Embeddings"), _skill("FAISS"), _skill("Semantic Search"),
                _skill("Learning to Rank"), _skill("NLP"), _skill("PyTorch")],
        history=[
            _job("Flipkart", "Senior Machine Learning Engineer", 36, current=True,
                 end=None, desc="Built embeddings-based retrieval and a learning-to-rank ranker; "
                                "evaluated with NDCG and ran A/B tests."),
            _job("Swiggy", "Machine Learning Engineer", 40,
                 desc="Shipped a recommendation system and search relevance improvements."),
        ],
        signals=_signals(skill_assessment_scores={"Embeddings": 88, "FAISS": 82}),
    )


def keyword_stuffer():
    # A Marketing Manager who listed every AI keyword -- the classic trap.
    return candidate(
        "CAND_0000002", title="Marketing Manager", yoe=8.0,
        summary="Experienced marketing manager driving brand growth and campaigns.",
        skills=[_skill("Embeddings", endo=0, dur=0), _skill("FAISS", endo=0, dur=0),
                _skill("RAG", "expert", 0, 0), _skill("Vector Search", "expert", 0, 0),
                _skill("NLP", "expert", 0, 0), _skill("Pinecone", "expert", 0, 0),
                _skill("Sentence Transformers", "expert", 0, 0)],
        history=[
            _job("BrandCo", "Marketing Manager", 48, industry="Marketing", current=True,
                 end=None, desc="Led marketing campaigns and brand strategy."),
            _job("AdAgency", "Marketing Lead", 48, industry="Advertising",
                 desc="Managed social media and content."),
        ],
    )


def honeypot():
    # Impossible: 'expert' in many skills with 0 months, tenure beyond dates.
    return candidate(
        "CAND_0000003", title="AI Engineer", yoe=2.0,
        summary="AI engineer.",
        skills=[_skill("Embeddings", "expert", 0, 0), _skill("FAISS", "expert", 0, 0),
                _skill("RAG", "expert", 0, 0), _skill("NLP", "expert", 0, 0),
                _skill("Vector Search", "expert", 0, 0)],
        history=[_job("StartupX", "AI Engineer", 96, current=True, end=None,
                      start="2024-01-01", desc="Built ranking systems.")],
    )


def unavailable_ghost():
    # Strong on paper but inactive with a near-zero response rate.
    c = strong_fit()
    c["candidate_id"] = "CAND_0000004"
    c["redrob_signals"] = _signals(
        last_active_date="2025-06-01", recruiter_response_rate=0.03,
        open_to_work_flag=False, interview_completion_rate=0.2, notice_period_days=120,
        skill_assessment_scores={"Embeddings": 88, "FAISS": 82},
    )
    return c
