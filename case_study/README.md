# ETTh1 forecast failures at 24 hours

[Read Section 6](Member_C_Revised.pdf) · [View the case figure](case24.pdf)

This analysis compares coverage across volatility groups and checks whether narrow intervals identify smaller errors. It uses the saved predictions in runs/project_v1 and the ETTh1 data at repository revision ed0e87e.

## Reproduce

From this directory, with Python, NumPy, pandas, SciPy and Matplotlib installed, run:

```sh
python -I recheck_fixed.py ..
python plot.py
pdflatex preview.tex
pdflatex preview.tex
```

Compare the first command's output with recheck_output.txt. The script checks saved forecasts against observations and reconstructs Gaussian member parameters as a diagnostic. It does not retrain models. The plotting script uses data.csv, a local copy of the selected forecast trajectories, to regenerate case24.pdf.

For the group report, place section6.tex and case24.pdf beside the main TeX file and replace the Section 6 placeholder with `\input{section6}`. The report needs graphicx and booktabs.
