"""
Two checks on the English name-drift numbers, using the continuations already saved by eval_quality.py.

    python drift_control.py runs_en/quality/completions.jsonl --names data/english/en_names.csv \
        --not-names End Baby Bear

1. The English name list is built automatically, so a few entries are not names ("End" from
   "The End"). --not-names removes them and drift is counted again.
2. A few English names are very common (Lily is in about 17% of stories), so a model that
   always writes "Lily" is often right by chance. The Amharic corpus uses its names evenly.
   For a fairer comparison, drift is also reported separately for openings that contain none
   of the --top most frequent names.

The names file must list the most frequent name first, as prepare_english.py writes it.

Columns printed for each model (share of continuations that bring in a new name):
    as reported              the new_names flag saved by eval_quality.py
    corrected                after removing the --not-names entries
    common-name openings     corrected, openings that contain one of the --top names
    uncommon-name openings   corrected, all other openings
"""
import argparse, csv, json, re
from collections import defaultdict

LATIN = re.compile(r"[A-Za-z]+")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("completions", help="completions.jsonl written by eval_quality.py")
    ap.add_argument("--names", required=True, help="CSV with a 'name' column, most frequent name first")
    ap.add_argument("--not-names", nargs="*", default=[], help="entries of the name list that are not names")
    ap.add_argument("--top", type=int, default=6, help="how many of the most frequent names count as common")
    a = ap.parse_args()

    names = [r["name"] for r in csv.DictReader(open(a.names, encoding="utf-8")) if r["name"] not in a.not_names]
    known, common = set(names), set(names[:a.top])
    print(f"names: {len(names)} (removed: {' '.join(a.not_names) or 'none'})   common names: {' '.join(names[:a.top])}")

    acc = defaultdict(lambda: defaultdict(list))        # model -> column -> one True/False per continuation
    all_openings, uncommon_openings = set(), set()
    for line in open(a.completions, encoding="utf-8"):
        c = json.loads(line)
        if c["model"] == "reference":
            continue
        drifted = any(n in known for n in c.get("new_names", []))
        uncommon = not (set(LATIN.findall(c["opening"])) & common)
        all_openings.add(c["prompt_id"])
        if uncommon:
            uncommon_openings.add(c["prompt_id"])
        acc[c["model"]]["reported"].append(bool(c.get("new_names")))
        acc[c["model"]]["corrected"].append(drifted)
        acc[c["model"]]["uncommon" if uncommon else "common"].append(drifted)

    pct = lambda v: f"{sum(v) / len(v):6.1%}" if v else "   n/a"
    print(f"openings: {len(all_openings)} in total, {len(uncommon_openings)} with only uncommon names\n")
    print(f"{'model':22s} {'as reported':>12s} {'corrected':>10s} {'common-name openings':>21s} {'uncommon-name openings':>23s}")
    for m in sorted(acc):
        v = acc[m]
        print(f"{m:22s} {pct(v['reported']):>12s} {pct(v['corrected']):>10s} {pct(v['common']):>21s} {pct(v['uncommon']):>23s}")


if __name__ == "__main__":
    main()
