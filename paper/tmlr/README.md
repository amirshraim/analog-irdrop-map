# TMLR submission (double-blind)

* `make_tmlr_tex.py` : regenerates `main.tex` from `paper/arxiv/main.tex` (run from repo root).
* `main.tex` : the arXiv paper in the mandatory TMLR template, anonymized (no author name, contact,
  GitHub link; citations in author-year style). Build: `latexmk -pdf main.tex`.
* `main.pdf` : the compiled anonymized PDF to upload on OpenReview.
* `make_anon_supplement.sh` : builds `supplement_anonymized.zip` (code + raw results, names and
  links scrubbed; the `paper/` folder is left out) to upload as supplementary material.
* Same content as `paper/arxiv/`. TMLR allows the non-anonymous arXiv preprint, as long as the
  submission itself does not link to it.
* Not submitted yet: needs the author's OpenReview profile and his OK before the final submit.
