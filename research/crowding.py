"""Measure how crowded (or forgotten) each research direction is.

Counts papers per publication year in OpenAlex (free, open index of ~250M works)
whose title or abstract matches a fixed query. Queries in TOPICS below were fixed
before any count was fetched. Output: research/crowding.json and a printed table.

    python -m research.crowding            # fetch live (needs access to api.openalex.org)
    python -m research.crowding --from research/counts_2026-11-29.json   # re-analyse saved counts

Limits (read before trusting): keyword matching misses papers that use other words and
catches some off-topic ones; recent years are incomplete (indexing lag); counts measure
publication volume, not quality or whether a problem is solved.
"""
import json, os, sys, time, urllib.parse, urllib.request

# (id, group, OpenAlex title_and_abstract.search query). Phrases in double quotes.
TOPICS = [
    # --- mainstream analog-AI directions (expected crowded) ---
    ("aimc",        "mainstream", '"in-memory computing"'),
    ("hwaware",     "mainstream", '"hardware-aware training"'),
    ("rram_nn",     "mainstream", '"RRAM" "neural network"'),
    ("pcm_nn",      "mainstream", '"phase-change memory" "neural network"'),
    ("irdrop",      "mainstream", '"IR drop" crossbar'),
    ("drift",       "mainstream", '"conductance drift"'),
    ("stuck",       "mainstream", '"stuck-at" crossbar'),
    ("aimc_llm",    "mainstream", '"in-memory computing" transformer'),
    # --- older or neglected directions (candidates for "forgotten") ---
    ("cnn_chua",    "old",        '"cellular neural network"'),
    ("analog_vlsi", "old",        '"analog VLSI" "neural network"'),
    ("floatgate",   "old",        '"floating gate" "neural network"'),
    ("hopfield_hw", "old",        '"Hopfield" "analog circuit"'),
    ("rpu",         "old",        '"resistive processing unit"'),
    ("onchip_lrn",  "old",        '"on-chip learning" analog'),
    ("ode_analog",  "old",        '"analog computer" "differential equations"'),
    ("passive_xb",  "old",        '"passive crossbar"'),
    ("charge_imc",  "old",        '"charge-domain" "in-memory"'),
    # --- newer, small directions ---
    ("eqprop",      "emerging",   '"equilibrium propagation"'),
    ("phys_nn",     "emerging",   '"physical neural network"'),
    ("ecram",       "emerging",   '"electrochemical random-access memory"'),
    ("dr_analog",   "emerging",   '"domain randomization" "in-memory"'),
]
YEARS = (1985, 2026)


def url_for(query):
    f = f"title_and_abstract.search:{query},publication_year:{YEARS[0]}-{YEARS[1]}"
    return "https://api.openalex.org/works?" + urllib.parse.urlencode(
        {"filter": f, "group_by": "publication_year"})


def fetch(query):
    with urllib.request.urlopen(url_for(query), timeout=60) as r:
        data = json.load(r)
    return {int(g["key"]): g["count"] for g in data["group_by"]}


def status(s, peak_year):
    """Labels for reading the table. NOTE: this rule was written AFTER the counts were
    fetched, so it is a description, not a pre-registered test. 'forgotten': peak before 2015 and the
    2021-25 yearly mean is under 40% of the peak. 'niche': under 15 papers/year in
    2021-25. 'crowded': over 100/year. Otherwise 'active'."""
    mean = s["2021_2025"] / 5
    if peak_year and peak_year < 2015 and mean < 0.4 * s["peak"]:
        return "forgotten"
    if mean < 15:
        return "niche"
    if mean > 100:
        return "crowded"
    return "active"


def summarise(per_year):
    tot = sum(per_year.values())
    peak_year = max(per_year, key=per_year.get) if per_year else None
    last5 = sum(per_year.get(y, 0) for y in range(2021, 2026))
    prev5 = sum(per_year.get(y, 0) for y in range(2016, 2021))
    return {"total": tot, "peak_year": peak_year,
            "peak": per_year.get(peak_year, 0),
            "2016_2020": prev5, "2021_2025": last5,
            "growth": round(last5 / prev5, 2) if prev5 else None}


def main():
    if "--urls" in sys.argv:
        for tid, _, q in TOPICS:
            print(tid, url_for(q))
        return
    saved = None
    if "--from" in sys.argv:
        saved = json.load(open(sys.argv[sys.argv.index("--from") + 1]))
    out = {}
    for tid, grp, q in TOPICS:
        if saved is not None:
            py = {int(y): c for y, c in saved[tid].items()}
        else:
            py = fetch(q); time.sleep(1.0)
        s = summarise(py)
        out[tid] = {"group": grp, "query": q, "per_year": py, **s,
                    "status": status(s, s["peak_year"])}
    path = os.path.join(os.path.dirname(__file__), "crowding.json")
    json.dump(out, open(path, "w"), indent=1)
    for tid, s in out.items():
        print(f"{tid:12s} {s['group']:10s} total={s['total']:6d} peak={s['peak_year']} "
              f"16-20={s['2016_2020']:5d} 21-25={s['2021_2025']:5d} growth={s['growth']} "
              f"-> {s['status']}")


if __name__ == "__main__":
    main()
