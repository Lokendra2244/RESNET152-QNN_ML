# Poster (A0 portrait, LaTeX / tikzposter)

* `poster.tex`: the poster.
* `figs/*.pdf`: figures, regenerated from `results/` with `python poster/make_poster_figs.py` (run from repo root).
* `abstract.txt`: short abstract for the submission form.

## Compile

No TeX distribution is installed on the lab workstation. Either:

* **Overleaf**: upload `poster-overleaf.zip` (New Project → Upload Project), compiler pdfLaTeX; or
* locally: `latexmk -pdf poster.tex` (needs TeX Live with `tikzposter`, `enumitem`, `booktabs`).

Everything in the poster (tikzposter class, TikZ, booktabs, enumitem) is in a standard TeX Live / Overleaf
install. The two TikZ diagrams (pipeline, proposed FPGA design) are drawn in the `.tex` and are easy to edit.
