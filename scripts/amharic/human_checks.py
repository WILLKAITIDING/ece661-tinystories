#!/usr/bin/env python3
"""
Checks on the human-rating table that analyze.py prints.

    python human_checks.py --runs runs                      # prints the checks
    python human_checks.py --runs runs --out human_checks.txt

Reads from <runs>/quality/:
    ratings/ratings_<code>.csv   one file per rater (item, grammar, consistency, naturalness, seconds, ...)
    rating_key.csv               item -> model, prompt_id
    rating_sheet_50.csv          the sheet that was rated, in the order the raters saw it
    judge.jsonl                  Gemini judge scores (optional; without it the judge section is left out)

analyze.py averages every rating an item has. When raters did not all rate the same items, that
mixes the difference between systems with the difference between raters. This script shows how
the ratings are spread over systems and raters and gives the table for subsets where that
mixing cannot happen.
"""
import argparse
import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HK = ("grammar", "consistency", "naturalness")


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r, i = [0.0] * len(v), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="runs folder (the one given to analyze.py)")
    ap.add_argument("--sheet", default="rating_sheet_50.csv", help="name of the rated sheet inside <runs>/quality/")
    ap.add_argument("--out", help="also write the text to this file")
    a = ap.parse_args()
    q = Path(a.runs) / "quality"

    key = {r["item"]: r for r in csv.DictReader(open(q / "rating_key.csv", encoding="utf-8"))}
    order = [r["item"] for r in csv.DictReader(open(q / a.sheet, encoding="utf-8-sig"))]
    raters, secs = {}, {}
    for f in sorted((q / "ratings").glob("ratings_*.csv")):
        code = f.stem[len("ratings_"):]
        rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        raters[code] = {r["item"].strip(): {h: float(r[h]) for h in HK} for r in rows}
        secs[code] = {r["item"].strip(): float(r["seconds"]) for r in rows if (r.get("seconds") or "").strip()}
    if not raters:
        sys.exit(f"no rating files in {q / 'ratings'}")
    codes = list(raters)
    systems = sorted({key[t]["model"] for t in order})
    openings = {key[t]["prompt_id"] for t in order}
    by_all = [t for t in order if all(t in raters[c] for c in codes)]            # items every rater scored
    full = [c for c in codes if all(t in raters[c] for t in order)]               # raters who scored the whole sheet
    fastest = min(codes, key=lambda c: st.median(secs[c][t] for t in by_all if t in secs[c]))

    L = []
    say = L.append

    def item_mean(t, who):
        got = [raters[c][t] for c in who if t in raters[c]]
        return {h: st.mean(g[h] for g in got) for h in HK} if got else None

    def table(title, items, who):
        by = defaultdict(lambda: defaultdict(list))
        for t in items:
            m = item_mean(t, who)
            if m:
                for h in HK:
                    by[key[t]["model"]][h].append(m[h])
        say(title)
        for s in systems:
            if s in by:
                say(f"  {s:16s} n={len(by[s][HK[0]]):2d}  " + "  ".join(f"{h} {st.mean(by[s][h]):.2f}" for h in HK))
        say("")

    say("HUMAN RATINGS: checks on the table in stats.txt   (written by human_checks.py)")
    say("")
    say(f"Rated sheet: {len(order)} items = {len(openings)} openings x {len(systems)} systems ({', '.join(systems)}). Scores are 1-5.")
    n_raters = Counter(sum(t in raters[c] for c in codes) for t in order)
    say("Items per rater: " + ", ".join(f"{c} {len(raters[c])}" for c in codes) + ".")
    say("Raters per item: " + ", ".join(f"{n} items with {k} rater{'s' if k != 1 else ''}" for k, n in sorted(n_raters.items(), reverse=True)) + ".")
    say("")
    say(f"WHO RATED WHAT. The {len(by_all)} items that every rater scored are spread over the systems like this:")
    spread = Counter(key[t]["model"] for t in by_all)
    say("  " + "   ".join(f"{s} {spread.get(s, 0)}" for s in systems))
    say("Mean scores of each rater on those items (grammar / consistency / naturalness) and median seconds per item:")
    for c in codes:
        say(f"  {c}: " + " / ".join(f"{st.mean(raters[c][t][h] for t in by_all):.2f}" for h in HK)
            + f"   {st.median(secs[c][t] for t in by_all if t in secs[c]):.0f} s")
    say("When raters use the scale differently and did not rate the same items, table A mixes the difference")
    say("between systems with the difference between raters.")
    say("")

    table("A. All items, every rating available (this is what stats.txt prints)", order, codes)
    table(f"B. Only the {len(by_all)} items that every rater scored", by_all, codes)
    for c in full:
        table(f"C. {c} alone, all {len(order)} items (one rater, every system on every opening)", order, [c])
    table(f"D. As B, without {fastest}, the rater with the shortest time per item", by_all, [c for c in codes if c != fastest])

    sizes = sorted({s.split("_")[1] for s in systems if s.endswith("_scratch") and s.replace("_scratch", "_transfer") in systems})
    if sizes:
        say("TRANSFER MINUS SCRATCH, paired by opening (counts: openings where transfer is higher / equal / lower)")
        versions = [("all ratings (A)", codes)] + [(f"{c} alone (C)", [c]) for c in full]
        say("  " + " " * 18 + "".join(f"{name:26s}" for name, _ in versions))
        for size in sizes:
            for h in HK:
                line = f"  {size} {h:14s} "
                for _, who in versions:
                    by = defaultdict(dict)
                    for t in order:
                        m = item_mean(t, who)
                        if m:
                            by[key[t]["prompt_id"]][key[t]["model"]] = m[h]
                    d = [v[f"am_{size}_transfer"] - v[f"am_{size}_scratch"] for v in by.values()
                         if f"am_{size}_transfer" in v and f"am_{size}_scratch" in v]
                    cell = f"{st.mean(d):+.2f}  {sum(x > 0 for x in d)}/{sum(x == 0 for x in d)}/{sum(x < 0 for x in d)} of {len(d)}" if d else "-"
                    line += f"{cell:26s}"
                say(line)
        say("")

    jpath = q / "judge.jsonl"
    if jpath.exists():
        judge = [json.loads(l) for l in open(jpath, encoding="utf-8")]
        jmap = {(r["model"], str(r["prompt_id"])): r for r in judge if r.get("k") == 0}

        def versus(items, drop_reference):
            xs, ys = defaultdict(list), defaultdict(list)
            for t in items:
                if drop_reference and key[t]["model"] == "reference":
                    continue
                m, j = item_mean(t, codes), jmap.get((key[t]["model"], str(key[t]["prompt_id"])))
                if m and j:
                    for h in HK:
                        xs[h].append(m[h]); ys[h].append(j[h])
            return len(xs[HK[0]]), "   ".join(f"{h} {spearman(xs[h], ys[h]):.2f}" for h in HK)

        say("HUMAN vs GEMINI JUDGE (Spearman, per item)")
        for label, items, drop in ((f"all {len(order)} items, reference included (stats.txt)", order, False),
                                   ("all items, reference left out", order, True),
                                   ("items every rater scored, reference included", by_all, False),
                                   ("items every rater scored, reference left out", by_all, True)):
            n, text = versus(items, drop)
            say(f"  {label:52s} n={n:2d}   {text}")
        say("The reference continuations get top marks from both the judge and the raters, which lifts the")
        say("correlation. The rows without the reference show the agreement among the models' own continuations.")

    text = "\n".join(L) + "\n"
    print(text, end="")
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
