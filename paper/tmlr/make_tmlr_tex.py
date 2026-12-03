"""Generate paper/tmlr/main.tex (anonymized, TMLR template) from paper/arxiv/main.tex.
Run from the repo root: python paper/tmlr/make_tmlr_tex.py"""
import re, pathlib
s = pathlib.Path("paper/arxiv/main.tex").read_text()
body = s[s.index("\\sisetup"):]
header = r"""\documentclass[10pt]{article}
\usepackage{tmlr}
% Camera-ready: \usepackage[accepted]{tmlr}; preprint: \usepackage[preprint]{tmlr}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{siunitx}
\usepackage[hidelinks]{hyperref}
\usepackage{url}
\usepackage{microtype}

"""
body, n = re.subn(r"\\author\{Amir Shraim.*?\}\}\n", r"""\\author{\\name Anonymous authors\\\\
      \\addr Paper under double-blind review}

\\def\\month{MM}
\\def\\year{YYYY}
\\def\\openreview{\\url{https://openreview.net/forum?id=XXXX}}
""", body, count=1, flags=re.S)
assert n == 1, "author block not found"
body = body.replace("\\date{}\n", "")
body = re.sub(r"\\cite\{", r"\\citep{", body)
body = re.sub(r"""(Chen|[A-Z][A-Za-z\\"']+\s+et\s+al\.|Zhang\s+and\s+Hu)~\\citep\{([^}]+)\}""", r"\\citet{\2}", body)
body = re.sub(r"Code and data:\s*\\url\{https://github.com/amirshraim/analog-irdrop-map\};",
              "The code and data are provided as anonymized supplementary material and will be released publicly;", body)
body = body.replace("The author set the research goals", "The authors set the research goals")
body = body.replace("\\bibliographystyle{unsrtnat}", "\\bibliographystyle{tmlr}")
a = "\\begin{tabular}{@{}lllll@{}}"
i = body.index(a); j = body.index("\\end{tabular}", i)
body = body[:i] + "\\resizebox{\\textwidth}{!}{%\n" + body[i:j] + "\\end{tabular}}" + body[j + len("\\end{tabular}"):]
for bad in ["Shraim", "github.com/amirshraim", "gmail", "linkedin"]:
    assert bad.lower() not in body.lower(), bad
pathlib.Path("paper/tmlr/main.tex").write_text(header + body)
print("ok")
