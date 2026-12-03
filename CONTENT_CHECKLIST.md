# Pre-publication checklist

## Before the page goes public
- [ ] **Double-blind review.** The manuscript (`liquid-paper/main.tex`) is a CVPR 2027 review copy (paper ID 36592). Check the venue's anonymity policy before making a named page public; until then keep it private and `noindex`.
- [ ] **Paper link.** No public PDF yet: the hero button is disabled. Add arXiv / venue links when available, and Google Scholar `citation_*` meta tags.
- [ ] **BibTeX.** Placeholder `@misc`; switch to the arXiv or venue entry.
- [ ] **Code link.** Page states the code is not released yet. On release, link it in hero, footer and `#scope`.
- [ ] **Release cards** in `#scope` list what we plan to release; confirm with the authors.
- [ ] Remove `<meta name="robots" content="noindex, nofollow">` when the page should be indexed.

## Accuracy
- [x] Text and numbers transcribed from `liquid-paper` commit `afd9b4a` (Tables 1, 2, P14; Secs. 3–5; supplement). Re-diff after any revision.
- [ ] Method-card wording in `#plimb` (cards 02–04) paraphrases the code (`gpu_liquid/coupling.py`, `vehicle_mb/model.py`, `lab_liquid.py`) and the paper; have an author check it.
- [ ] Render captions quote this capture's numbers (6 of 11 plans reach τ, peak 0.89 at 4.72 s); re-check after re-simulating.

## Media
- [ ] Renders are illustrative (lanes spread for display; liquid starts settled). Captions say so; keep it that way.
- [ ] Confirm Isaac Sim / Isaac Lab / Newton / Warp attribution requirements for rendered media.
- [ ] Bump `?v=` query strings when CSS, figures or videos change.
- [ ] Check at real phone width.
