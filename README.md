# Redrob Intelligent Candidate Ranker

> Ranks candidates the way a careful recruiter would — by **role & career
> evidence, trustworthy skills, semantic fit, and real availability** — not by
> counting keywords. Fully offline, CPU-only, ~100s for 100,000 candidates.

Built for the **Intelligent Candidate Discovery & Ranking Challenge** (rank the
top-100 of a 100K pool for a *Senior AI Engineer — Founding Team* JD).

---

## TL;DR — reproduce the submission

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

That single command reads the candidate pool and writes a spec-valid top-100
`submission.csv`. It runs **on CPU, with no network and no GPU**, in about
**100 seconds** for the full 100K pool (well inside the 5-minute / 16 GB budget).

Validate the output with the organisers' validator:

```bash
python validate_submission.py submission.csv   # -> "Submission is valid."
```

---

## The problem, and why naïve approaches fail

The dataset is **adversarial by design**. The JD spells it out:

> *"The right answer is not 'find candidates whose skills section contains the
> most AI keywords.' That's a trap we've explicitly built into the dataset."*

A keyword/embedding-only ranker walks straight into four traps:

| Trap | Example | Why keywords fail |
|---|---|---|
| **Keyword-stuffers** | "Marketing Manager" listing 9 AI skills | All the right words, none of the substance |
| **Plain-language Tier-5s** | "Built a recommendation system at a product company" — no buzzwords | The right substance, none of the words |
| **Behavioral ghosts** | Perfect profile, 5% response rate, inactive 6 months | Not actually hireable |
| **Honeypots (~80)** | 8 yrs at a 3-yr-old company; "expert" in 10 skills used 0 months | Impossible profiles; >10% in top-100 = **disqualified** |

So we **read the profile**, not just embed it.

---

## How it works

Every candidate gets a composite score that mirrors recruiter reasoning:

```
base   = Σ wᵢ · componentᵢ          # 8 fit components, all in [0,1]
base  -= Σ penaltyⱼ                  # JD "do-NOT-want" list
score  = clip(base,0,1) · behavioral_multiplier   # availability (bounded)
score  = honeypot_floor   if the profile is internally impossible
```

### Fit components (weights in [`config.py`](src/redrob_ranker/config.py))

| Component | Weight | What it captures | Trap it beats |
|---|---|---|---|
| **Role fit** | 0.24 | Is their *career* actually ML engineering? (title-family classification across job history) | Keyword-stuffers → ~0 |
| **Career evidence** | 0.20 | Did they *build* ranking/search/recsys at a product company? (verb+system phrase mining) | Surfaces plain-language Tier-5s |
| **Skill fit** | 0.18 | Trust-weighted must-have skills | Lazy keyword lists |
| **Semantic fit** | 0.16 | Contextual relevance beyond keywords | Both stuffers & Tier-5s |
| **Experience fit** | 0.10 | Inside / near the 5–9y band (soft) | — |
| **Location fit** | 0.06 | Pune/Noida/India-relocatable | — |
| **Nice-to-have** | 0.04 | LoRA/PEFT, learning-to-rank, OSS, HR-tech | — |
| **Education fit** | 0.02 | Institution tier + relevant field | — |

**The decisive idea — trust, not presence.** A skill earns credit only when it's
*endorsed*, *used for a sustained time*, and ideally *verified by a Redrob
assessment score*. A bare "expert" claim with 0 endorsements and 0 months barely
counts. Combined with the role/career gate, a non-technical keyword-stuffer
collapses to a near-zero score no matter how perfect their skill list looks.

### Penalties (the JD's explicit "do NOT want" list)

`services_only` · `pure_research` (no production) · `langchain_wrapper_only` ·
`title_chaser` (job-hops every ~1.5y) · `cv_speech_dominant` (no NLP/IR) ·
`stale_no_code`.

### Behavioral multiplier ([`signals.py`](src/redrob_ranker/signals.py))

Folds the 23 Redrob signals (last-active recency, recruiter-response rate,
interview-completion, notice period, open-to-work) into **one bounded multiplier
in [0.62, 1.05]** — availability *modifies* fit but never dominates it, exactly
as the JD asks ("down-weight them appropriately").

### Honeypot quarantine ([`honeypot.py`](src/redrob_ranker/honeypot.py))

We don't hard-code IDs — we detect **internal contradictions** a recruiter would
catch: tenure longer than the dates allow, total tenure exceeding stated
experience, "expert/advanced" skills used 0 months, negative timelines. Detected
profiles are floored. Tuned for **high precision** (≈35 flagged out of 100K, ~0%
in the top-100) so we never bury a real candidate.

### Semantic backend ([`semantic.py`](src/redrob_ranker/semantic.py))

* **Dense (optional, best quality):** precomputed sentence-transformer
  embeddings (`BAAI/bge-small-en-v1.5`) vs. precomputed JD-aspect vectors. Used
  automatically if `artifacts/` is present. All embedding happens *ahead of
  time*, so the ranking step stays offline.
* **TF-IDF (default, always available):** a pure-scikit-learn hashing-TF-IDF
  space fitted on the pool. No downloads, no network, comfortably in budget.

Either way, the structured role/career/skill components carry the
trap-avoidance — semantic similarity is an enhancement, not a crutch.

---

## Reading the JD ([`jd.py`](src/redrob_ranker/jd.py))

`analyze_jd(text)` extracts a structured `RequirementProfile` from *any* JD
(experience band, locations, must/nice/negative skill clusters, and
natural-language "aspect" queries for semantic matching). The released JD's
profile is produced by running this analyzer and layering on the prose
disqualifiers — so the encoded requirements are *aligned with*, not invented
apart from, what the JD says.

---

## Optional: dense embeddings (quality boost)

```bash
pip install sentence-transformers
python precompute_embeddings.py --candidates ./candidates.jsonl
# writes artifacts/{candidate_embeddings.npy, candidate_ids.json, jd_aspects.npz}
python rank.py --candidates ./candidates.jsonl --out ./submission.csv  # auto-uses them
```

Pre-computation **may** use the network and exceed 5 minutes (it runs ahead of
time). The ranking step never does. Force the offline path with `--no-dense`.

---

## Sandbox / demo

A Streamlit app provides the required hosted sandbox (accepts ≤100 candidates,
ranks them end-to-end, exports CSV):

```bash
pip install streamlit
streamlit run app.py
```

Deploy the repo to **Streamlit Cloud** or a **HuggingFace Space** and paste the
URL into `submission_metadata.yaml`.

---

## Evaluation & explainability

The JD names *"designing evaluation frameworks for ranking systems — NDCG, MRR,
MAP"* as a must-have, so the repo can **measure** a ranking, not just produce one.

```bash
python evaluate.py     # metrics on a labelled benchmark + component ablation
```

[`evaluation.py`](src/redrob_ranker/evaluation.py) implements NDCG@k, MAP, P@k,
MRR and the **exact official composite** (`0.50·NDCG@10 + 0.30·NDCG@50 +
0.15·MAP + 0.05·P@10`). Because the real ground truth is hidden, `evaluate.py`
scores the ranker on a *controlled* synthetic benchmark
([`benchmark.py`](src/redrob_ranker/benchmark.py)) spanning tiers 0–4 — a
design-validation harness, **not** a claim about the hidden leaderboard. It also
runs a **component ablation** (zero each weight, measure the composite drop),
which shows `role_fit` is the load-bearing signal — removing it lets
keyword-stuffers-with-trusted-skills leak upward. Current run: composite ≈ 0.999,
**0 traps in the top-10**.

Explain any single ranking decision (every number traces to the profile):

```bash
python explain.py --candidates ./sample_input.jsonl --candidate CAND_0012345
python explain.py --candidates ./sample_input.jsonl --top 5
```

## Reproduce via Docker (alternative to the hosted sandbox)

```bash
docker build -t redrob-ranker .
docker run --rm -v "$PWD:/data" redrob-ranker \
    python rank.py --candidates /data/candidates.jsonl --out /data/submission.csv
```

## Compute compliance

| Constraint | Limit | This system |
|---|---|---|
| Runtime | ≤ 5 min | ~100 s (100K, CPU) |
| Memory | ≤ 16 GB | streams JSONL; ~2–3 GB peak |
| Compute | CPU only | no GPU used at ranking time |
| Network | off | no API/LLM calls at ranking time |

---

## Repo layout

```
rank.py                     # single-command entrypoint
evaluate.py                 # metrics + component ablation on a labelled benchmark
explain.py                  # per-candidate score decomposition (CLI)
precompute_embeddings.py    # optional offline dense-embedding step
app.py                      # Streamlit sandbox demo
Dockerfile                  # self-contained CPU reproduction image
sample_input.jsonl          # 80-candidate demo sample
submission_metadata.yaml    # portal metadata mirror
src/redrob_ranker/
  config.py      # weights, penalties, bounds, paths
  ontology.py    # skill clusters, role families, services firms, locations
  jd.py          # JD understanding -> RequirementProfile
  features.py    # profile -> structured features (role/career/skill/...)
  honeypot.py    # impossible-profile detection
  signals.py     # behavioral availability multiplier
  semantic.py    # dense + TF-IDF semantic backends
  scoring.py     # composite scoring
  reasoning.py   # grounded, rank-consistent reasoning strings
  pipeline.py    # end-to-end orchestration
  loading.py     # JSONL streaming + CSV writing
  evaluation.py  # NDCG@k / MAP / P@k / official composite metrics
  benchmark.py   # labelled synthetic benchmark (controlled ground truth)
tests/           # trap-avoidance, honeypot, metrics, format/validator tests
```

## Tests

```bash
pip install pytest && python -m pytest -q
```

Covers: strong-fit beats keyword-stuffer, honeypot detection & quarantine,
skill-trust discounting, behavioral down-weighting, and full validator-format
compliance.

---

## AI-tool transparency

Claude (Claude Code) was used as a pair-programming and code-review assistant.
All architecture, weights, trap logic and thresholds were chosen and validated
against the released dataset. **No candidate data was sent to any hosted LLM,
and the ranking step makes no LLM/API calls.** See `submission_metadata.yaml`.
