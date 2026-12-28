<!-- How to build the technical report. -->
# Report sources

LaTeX (IEEEtran). Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`, or upload this
folder to Overleaf. `make_figures.py` redraws our charts; the `stab*` figures are crops
from the studies in `docs/studies/`, the `team_*` ones from an earlier team draft; neither has a script.

The built file is `../technical_report.pdf`.
