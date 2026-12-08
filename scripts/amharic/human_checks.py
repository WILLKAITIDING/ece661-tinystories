#!/usr/bin/env python3
"""
Human evaluation: coverage, inter-rater agreement and per-system scores.

    python human_checks.py --runs runs                      # prints the checks
    python human_checks.py --runs runs --out human_checks.txt

Reads from <runs>/quality/:
    ratings/ratings_<code>.csv   one file per rater (item, grammar, consistency, naturalness, ...)
    rating_key.csv               item -> model, prompt_id
    rating_sheet_50.csv          the sheet that was rated, in the order the raters saw it
    judge.jsonl                  Gemini judge scores (optional; without it the judge section is left out)

analyze.py averages every rating an item has. When the items do not all have the same raters,
that average partly reflects which raters scored an item. This script reports the coverage, the
agreement between raters, and the per-system scores. When every rater scored the same items there
is one table; otherwise it also gives the tables for the subsets with equal coverage.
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
    raters = {}
    for f in sorted((q / "ratings").glob("ratings_*.csv")):
        code = f.stem[len("ratings_"):]
        rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        raters[code] = {r["item"].strip(): {h: float(r[h]) for h in HK} for r in rows}
    if not raters:
        sys.exit(f"no rating files in {q / 'ratings'}")
    codes = list(raters)
    systems = sorted({key[t]["model"] for t in order})
    openings = {key[t]["prompt_id"] for t in order}
    rated = [t for t in order if any(t in raters[c] for c in codes)]            # items with at least one rating
    by_all = [t for t in order if all(t in raters[c] for c in codes)]            # items every rater scored
    equal = len(by_all) == len(rated)                                             # every rater scored the same items
    full = [c for c in codes if all(t in raters[c] for t in order)]               # raters who scored the whole sheet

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
        models = [s for s in systems if s != "reference" and s in by]
        for name, group in (("all scratch", [s for s in models if s.endswith("_scratch")]),
                            ("all transfer", [s for s in models if s.endswith("_transfer")]), ("all models", models)):
            if len(group) > 1:
                say(f"  {name:16s} n={sum(len(by[s][HK[0]]) for s in group):2d}  "
                    + "  ".join(f"{h} {st.mean(v for s in group for v in by[s][h]):.2f}" for h in HK))
        say("")

    say("HUMAN EVALUATION: coverage, agreement and per-system scores   (written by human_checks.py)")
    say("")
    say(f"Rated sheet: {len(order)} items = {len(openings)} openings x {len(systems)} systems ({', '.join(systems)}). Scores are 1-5.")
    n_raters = Counter(sum(t in raters[c] for c in codes) for t in order)
    say("Items per rater: " + ", ".join(f"{c} {len(raters[c])}" for c in codes) + ".")
    if equal:
        say(f"Every rater scored the same {len(by_all)} items.")
    else:
        say("Raters per item: " + ", ".join(f"{n} items with {k} rater{'s' if k != 1 else ''}" for k, n in sorted(n_raters.items(), reverse=True)) + ".")
    say("")
    say(f"COVERAGE. The {len(by_all)} items scored by every rater, by system:")
    spread = Counter(key[t]["model"] for t in by_all)
    say("  " + "   ".join(f"{s} {spread.get(s, 0)}" for s in systems))
    say("Mean score of each rater on those items (grammar / consistency / naturalness):")
    for c in codes:
        say(f"  {c}: " + " / ".join(f"{st.mean(raters[c][t][h] for t in by_all):.2f}" for h in HK))
    if equal:
        say("Raters use the scale differently. Every item has the same raters, so the scores per system")
        say("below do not depend on which raters scored an item. The systems have unequal numbers of items.")
    else:
        say("Raters use the scale differently and the systems are not equally covered, so table A partly")
        say("reflects which raters scored an item. Tables B and C have equal coverage.")
    say("")

    if len(codes) > 2 and len(by_all) > 2:
        total = lambda c, t: sum(raters[c][t][h] for h in HK)
        say(f"INTER-RATER AGREEMENT on those {len(by_all)} items (Spearman between a rater's total score and the mean of the others):")
        agree = lambda items: "   ".join(
            f"{c} {spearman([total(c, t) for t in items], [st.mean(total(o, t) for o in codes if o != c) for t in items]):.2f}" for c in codes)
        say("  " + agree(by_all))
        own = [t for t in by_all if key[t]["model"] != "reference"]
        if 2 < len(own) < len(by_all):
            say(f"  on the {len(own)} model-written items only (reference left out):")
            say("  " + agree(own))
        say("")

    if equal:
        table(f"SCORES PER SYSTEM: the {len(by_all)} items, mean over the {len(codes)} raters (as in stats.txt)", by_all, codes)
        own = [t for t in by_all if key[t]["model"] != "reference"]
        ref = [t for t in by_all if key[t]["model"] == "reference"]
        if own and ref:
            say(f"EACH RATER: the {len(own)} model-written items against the {len(ref)} reference items (grammar / consistency / naturalness)")
            for c in codes:
                side = lambda items: " / ".join(f"{st.mean(raters[c][t][h] for t in items):.2f}" for h in HK)
                say(f"  {c}: models {side(own)}   reference {side(ref)}")
            say("")
    else:
        table("A. All items, all available ratings (as in stats.txt)", order, codes)
        table(f"B. The {len(by_all)} items scored by every rater", by_all, codes)
        for c in full:
            table(f"C. Rater with complete coverage ({c}): all {len(order)} items, every system on every opening", order, [c])

    sizes = sorted({s.split("_")[1] for s in systems if s.endswith("_scratch") and s.replace("_scratch", "_transfer") in systems})
    if sizes:
        say("TRANSFER MINUS SCRATCH, paired by opening (counts: openings where transfer is higher / equal / lower)")
        versions = [("all raters" if equal else "all ratings (A)", codes)] + [(f"complete coverage, {c} (C)", [c]) for c in full]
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
        if equal:
            say("  Only the openings that have both versions among the rated items are counted; with so few")
            say("  pairs the ratings do not compare scratch with transfer.")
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
        rows = [(f"all {len(rated)} rated items, reference included (stats.txt)", rated, False),
                ("all rated items, reference left out", rated, True)]
        if not equal:
            rows += [("items every rater scored, reference included", by_all, False),
                     ("items every rater scored, reference left out", by_all, True)]
        for label, items, drop in rows:
            n, text = versus(items, drop)
            say(f"  {label:52s} n={n:2d}   {text}")
        say("The reference continuations are rated highest by both the judge and the raters, which raises the")
        say("correlation. The rows without the reference give the agreement on the models' own continuations.")

    text = "\n".join(L) + "\n"
    print(text, end="")
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
