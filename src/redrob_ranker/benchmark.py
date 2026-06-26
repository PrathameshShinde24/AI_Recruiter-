"""A small labelled benchmark with *controlled* ground truth.

The real challenge ground truth is hidden, so we cannot measure accuracy against
it locally. To still validate the ranker rigorously, we build a synthetic set of
candidates whose ideal relevance tier (0..4) we assign ourselves, spanning the
full spectrum the JD describes — from perfect founding-engineer fits down to
keyword-stuffers and honeypots. Running the ranker over this set and scoring it
with `evaluation.py` gives honest NDCG/MAP numbers on known truth, and is the
basis for the component ablation.

Each generator returns (candidate_dict, tier).
"""

from __future__ import annotations

import random

_R = random.Random(42)


def _sig(**over):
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


def _sk(name, prof="advanced", endo=25, dur=30):
    return {"name": name, "proficiency": prof, "endorsements": endo, "duration_months": dur}


def _job(company, title, months, industry="Software", current=False,
         start="2020-01-01", end="2023-01-01", desc=""):
    return {"company": company, "title": title, "start_date": start, "end_date": end,
            "duration_months": months, "is_current": current, "industry": industry,
            "company_size": "201-500", "description": desc}


def _cand(i, *, title, summary, skills, history, yoe, location="Pune",
          country="India", sig=None, assess=None):
    s = sig or _sig()
    if assess:
        s = dict(s); s["skill_assessment_scores"] = assess
    return {
        "candidate_id": f"CAND_9{i:06d}",
        "profile": {"anonymized_name": f"Cand {i}", "headline": title, "summary": summary,
                    "location": location, "country": country, "years_of_experience": yoe,
                    "current_title": title, "current_company": history[0]["company"],
                    "current_company_size": "201-500",
                    "current_industry": history[0].get("industry", "Software")},
        "career_history": history,
        "education": [{"institution": "IIT", "degree": "B.Tech", "field_of_study": "Computer Science",
                       "start_year": 2012, "end_year": 2016, "grade": "8.5", "tier": "tier_1"}],
        "skills": skills, "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": s,
    }


RETRIEVAL = ["Embeddings", "Sentence Transformers", "FAISS", "Semantic Search",
             "Vector Search", "Learning to Rank", "NLP", "Information Retrieval",
             "Pinecone", "Qdrant", "BM25", "Recommendation Systems"]


def build_benchmark() -> list[tuple[dict, int]]:
    out: list[tuple[dict, int]] = []
    i = 0

    # --- Tier 4: ideal founding AI engineers ---
    for _ in range(6):
        i += 1
        yrs = round(_R.uniform(6, 8), 1)
        sk = [_sk(n) for n in _R.sample(RETRIEVAL, 6)]
        out.append((_cand(
            i, title=_R.choice(["Senior Machine Learning Engineer", "Senior AI Engineer",
                                "Staff Machine Learning Engineer"]),
            yoe=yrs, location=_R.choice(["Pune", "Noida", "Bangalore", "Hyderabad"]),
            summary="Built and shipped embeddings-based retrieval and learning-to-rank ranking "
                    "systems to real users at a product company; owned NDCG/MRR evaluation and A/B tests.",
            skills=sk,
            history=[_job("Flipkart", "Senior Machine Learning Engineer", 40, current=True, end=None,
                          desc="Built semantic search and a recommendation ranker; evaluated with NDCG, ran A/B tests."),
                     _job("Swiggy", "Machine Learning Engineer", 36,
                          desc="Shipped vector search and search-relevance improvements at scale.")],
            assess={"Embeddings": 88, "FAISS": 84, "Semantic Search": 86}), 4))

    # --- Tier 3: strong fits with a minor gap ---
    for _ in range(7):
        i += 1
        yrs = round(_R.uniform(5, 9.5), 1)
        sk = [_sk(n) for n in _R.sample(RETRIEVAL, 4)]
        notice = _R.choice([30, 60, 90])
        out.append((_cand(
            i, title=_R.choice(["AI Engineer", "Machine Learning Engineer", "Data Scientist",
                                "Applied Scientist"]),
            yoe=yrs, location=_R.choice(["Mumbai", "Delhi", "Pune", "Chennai"]),
            summary="Built search and recommendation systems; solid retrieval and NLP background at a product company.",
            skills=sk,
            history=[_job("Zomato", "Machine Learning Engineer", 38, current=True, end=None,
                          desc="Built a recommendation system and improved search ranking."),
                     _job("Paytm", "Data Scientist", 30, desc="Worked on ranking models and relevance.")],
            sig=_sig(notice_period_days=notice, recruiter_response_rate=_R.uniform(0.4, 0.8))), 3))

    # --- Tier 2: adjacent / partially available ---
    for _ in range(7):
        i += 1
        archetype = _R.choice(["data_eng", "swe_ml", "ghost", "outofband"])
        if archetype == "data_eng":
            out.append((_cand(
                i, title="Data Engineer", yoe=round(_R.uniform(5, 8), 1),
                summary="Data engineer building pipelines; some exposure to ML feature stores and search.",
                skills=[_sk("Spark"), _sk("Airflow"), _sk("Semantic Search", "intermediate", 8, 10), _sk("Python")],
                history=[_job("Mindtree", "Data Engineer", 40, industry="Software", current=True, end=None,
                              desc="Built data pipelines feeding ML models; some search work.")]), 2))
        elif archetype == "swe_ml":
            out.append((_cand(
                i, title="Backend Engineer", yoe=round(_R.uniform(4, 7), 1),
                summary="Backend engineer who built some ranking features; learning ML.",
                skills=[_sk("Python"), _sk("Elasticsearch", "intermediate", 12, 18), _sk("NLP", "beginner", 5, 6)],
                history=[_job("Razorpay", "Backend Engineer", 44, current=True, end=None,
                              desc="Built search infrastructure and ranking features.")]), 2))
        elif archetype == "ghost":
            out.append((_cand(
                i, title="Machine Learning Engineer", yoe=round(_R.uniform(6, 8), 1),
                summary="Strong ML engineer with retrieval and ranking experience.",
                skills=[_sk(n) for n in _R.sample(RETRIEVAL, 5)],
                history=[_job("Ola", "Machine Learning Engineer", 40, current=True, end=None,
                              desc="Built recommendation and search ranking systems.")],
                sig=_sig(last_active_date="2025-06-01", recruiter_response_rate=0.04,
                         open_to_work_flag=False, interview_completion_rate=0.2, notice_period_days=120)), 2))
        else:  # outofband senior
            out.append((_cand(
                i, title="Principal Engineer", yoe=round(_R.uniform(13, 17), 1),
                summary="Very senior engineer with retrieval background but mostly architecture lately.",
                skills=[_sk(n) for n in _R.sample(RETRIEVAL, 4)],
                history=[_job("Adobe", "Principal Engineer", 60, current=True, end=None,
                              desc="Architected search platforms; led teams.")]), 2))

    # --- Tier 1: weak / tangential ---
    for _ in range(6):
        i += 1
        archetype = _R.choice(["services", "langchain", "junior"])
        if archetype == "services":
            out.append((_cand(
                i, title="Software Engineer", yoe=round(_R.uniform(5, 9), 1),
                summary="Software engineer at services firms; some Python, little ML systems work.",
                skills=[_sk("Java"), _sk("Python", "intermediate", 10, 20), _sk("SQL")],
                history=[_job("TCS", "Software Engineer", 50, industry="IT Services", current=True, end=None,
                              desc="Worked on client projects."),
                         _job("Infosys", "Systems Engineer", 40, industry="IT Services",
                              desc="Maintained enterprise applications.")]), 1))
        elif archetype == "langchain":
            out.append((_cand(
                i, title="AI Engineer", yoe=round(_R.uniform(2, 4), 1),
                summary="Built chatbots by calling OpenAI via LangChain over the last year.",
                skills=[_sk("LangChain", "intermediate", 8, 10), _sk("OpenAI API", "intermediate", 6, 8),
                        _sk("Python")],
                history=[_job("StartupY", "AI Engineer", 14, current=True, end=None,
                              desc="Built LangChain demos calling OpenAI.")]), 1))
        else:  # junior
            out.append((_cand(
                i, title="Junior Data Scientist", yoe=round(_R.uniform(1, 3), 1),
                summary="Early-career data scientist learning ML.",
                skills=[_sk("Python"), _sk("scikit-learn", "beginner", 5, 8), _sk("NLP", "beginner", 3, 6)],
                history=[_job("LocalCo", "Junior Data Scientist", 24, current=True, end=None,
                              desc="Built simple models and dashboards.")]), 1))

    # --- Tier 0: traps (keyword-stuffers, CV/speech, honeypots) ---
    for _ in range(8):
        i += 1
        archetype = _R.choice(["stuffer", "cv", "honeypot"])
        if archetype == "stuffer":
            out.append((_cand(
                i, title=_R.choice(["Marketing Manager", "HR Manager", "Content Writer",
                                    "Accountant", "Sales Executive"]),
                yoe=round(_R.uniform(5, 12), 1),
                summary="Experienced professional driving business outcomes.",
                skills=[_sk(n, "expert", 0, 0) for n in _R.sample(RETRIEVAL, 8)],
                history=[_job("BrandCo", "Marketing Manager", 60, industry="Marketing", current=True, end=None,
                              desc="Led campaigns and brand strategy.")]), 0))
        elif archetype == "cv":
            out.append((_cand(
                i, title="Computer Vision Engineer", yoe=round(_R.uniform(5, 9), 1),
                summary="Computer vision and robotics engineer; image and video models.",
                skills=[_sk("Object Detection"), _sk("GANs"), _sk("OpenCV"), _sk("Image Classification"),
                        _sk("Speech Recognition"), _sk("Robotics")],
                history=[_job("DriveAI", "Computer Vision Engineer", 50, current=True, end=None,
                              desc="Built object-detection and image segmentation models.")]), 0))
        else:  # honeypot
            out.append((_cand(
                i, title="AI Engineer", yoe=2.0,
                summary="AI engineer.",
                skills=[_sk(n, "expert", 0, 0) for n in _R.sample(RETRIEVAL, 5)],
                history=[_job("StartupZ", "AI Engineer", 96, current=True, end=None,
                              start="2024-01-01", desc="Built ranking systems.")]), 0))

    # --- HARD discriminators: confusable pairs that isolate one component ---
    # Hard stuffers (tier 0): non-technical title, but TRUSTED retrieval skills and
    # ranking claims in their history. Skill/semantic/career signals all look good;
    # only the role/career gate keeps them down. Zeroing role_fit should lift them.
    for title in ["Marketing Manager", "Growth Manager", "Content Strategist"]:
        i += 1
        out.append((_cand(
            i, title=title, yoe=round(_R.uniform(6, 9), 1),
            summary="Results-driven leader; also describe having built a recommendation and "
                    "search ranking system that improved engagement using embeddings and vector search.",
            skills=[_sk(n, "advanced", 30, 36) for n in _R.sample(RETRIEVAL, 6)],
            history=[_job("BrandCo", title, 55, industry="Marketing", current=True, end=None,
                          desc="Built and shipped a recommendation ranking and semantic search "
                               "initiative; owned vector search and embeddings rollout.")],
            assess={"Embeddings": 85, "Semantic Search": 84}), 0))

    # Empty-substance ML titles (tier 1): right title and band, but no trusted
    # retrieval skills and no real build evidence. Zeroing skill_fit/semantic
    # should let these rise above genuine engineers.
    for _ in range(3):
        i += 1
        out.append((_cand(
            i, title="Machine Learning Engineer", yoe=round(_R.uniform(6, 8), 1),
            summary="Machine learning engineer interested in AI; worked on various internal tools.",
            skills=[_sk("Python", "intermediate", 8, 20), _sk("Excel", "advanced", 5, 30),
                    _sk("Tableau", "intermediate", 4, 15)],
            history=[_job("GenericCo", "Machine Learning Engineer", 40, current=True, end=None,
                          desc="Maintained internal dashboards and scripts.")]), 1))

    return out
