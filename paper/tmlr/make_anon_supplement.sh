#!/usr/bin/env bash
# Builds the anonymized code/data supplement for the TMLR (double-blind) submission.
# Output: paper/tmlr/supplement_anonymized.zip
# Removes the paper/ folder (it holds the non-anonymous preprint) and scrubs names, contact
# details, the GitHub URL and the lab name from every text file.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out="$PWD/paper/tmlr/supplement_anonymized.zip"
tmp=$(mktemp -d)
git archive --format=tar HEAD | tar -x -C "$tmp"
rm -rf "$tmp/paper" "$tmp/.github"
cd "$tmp"
# README header: drop the author/contact lines.
python3 - <<'EOF'
import re, pathlib
p = pathlib.Path("README.md"); s = p.read_text()
s = re.sub(r"> \*\*Amir Shraim\.\*\*.*?\n\n", "> *Where Does IR Drop Matter for Analog In-Memory Computing? A Circuit-Validated\n> Design Map, and the Limits of an Approximate IR-Drop Model.* Anonymous submission.\n\n", s, flags=re.S)
s = re.sub(r"Contact:.*\n", "", s)
s = s.replace("git clone https://github.com/amirshraim/analog-irdrop-map\ncd analog-irdrop-map\n",
              "# unpack the supplement, then from its top folder:\n")
s = "".join(l for l in s.splitlines(True) if "paper/" not in l)  # paper/ is not shipped
p.write_text(s)
EOF
grep -rIl . | while read -r f; do
  sed -i -e 's#https://github.com/amirshraim/analog-irdrop-map#[anonymized repository]#g' \
         -e 's/Veqic Analog Lab/Anonymous authors/g' \
         -e 's#/home/user/veqic-analog-lab#<repo>#g' \
         -e 's/VEQIC_DATA/IRDROP_DATA/g' -e 's/veqic/irdrop/g' -e 's/Veqic/Anonymous/g' "$f"
done
if grep -rIi -E "shraim|amirj|linkedin|veqic|github\.com/amir" . ; then
  echo "identifying strings left" >&2; exit 1
fi
rm -f "$out"; zip -qr "$out" .
cd /; rm -rf "$tmp"
echo "wrote $out"
