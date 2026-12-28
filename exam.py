"""Can you pass a test without reading the questions?

Trains a model on exam answers with the question cut off, tests it on questions it never saw,
and compares it with guessing and with three rules you can remember.

    python exam.py                                              # everything, about a minute
    python exam.py --ask "Paris" "Rome" "Oslo" "All of them"    # what the model thinks of your own four answers

Needs the data from download.py.
"""

import json
import os
import pathlib
import re
import sys
from collections import Counter

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

DATA = pathlib.Path(__file__).parent / "data"
SETS = ["school", "college", "spain", "medical"]
SKIP = {"moral_scenarios"}      # has the same four answers every time
TREES = 300
STAGES = [1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 150, 200, 250, 300]

# only answers that point at the other ones, so "All of the planets go around the Sun" doesn't count
OTHERS = r"(above|these|those|options|answers|choices|previous|them|statements)"


def points_at_others(word):
    return re.compile(rf"^\W*{word}( (are|is))?( (correct|true|right))?\W*$"
                      rf"|^\W*{word} (of )?(the )?{OTHERS}( \w+)?( (are|is) \w+)?\W*$"
                      rf"|\b{word} (of )?(the )?(above|these options|options|answers)\b", re.I)


ALL, NONE = points_at_others("all"), points_at_others("none")
SURE = re.compile(r"\b(always|never|only|must|all|every|none|completely|entirely|impossible|cannot)\b", re.I)
HEDGE = re.compile(r"\b(may|can|often|usually|sometimes|might|some|most|generally|could|tends?|likely)\b", re.I)
NOT = re.compile(r"\b(not|no|without|neither|nor)\b", re.I)
NUMBER = re.compile(r"^\W*?(-?\d[\d,]*\.?\d*)")
WORD = re.compile(r"[a-z0-9]+")


def questions():
    exam, answers, right, seen = [], [], [], set()
    for name in SETS:
        for line in open(DATA / f"{name}.jsonl", encoding="utf8"):
            q = json.loads(line)
            four = [a.strip() for a in q["options"] if name != "spain" or a not in ("", "None")]
            key = tuple(sorted(a.lower() for a in four))
            if len(four) != 4 or q["right"] > 3 or not all(four) or q["topic"] in SKIP or key in seen:
                continue
            seen.add(key)
            exam.append(name)
            answers.append(four)
            right.append(q["right"])
    return np.array(exam), answers, np.arange(4)[None] == np.array(right)[:, None]


def numbers(four):
    found = [NUMBER.search(a) for a in four]
    if not all(found):
        return None
    try:
        values = [float(m[1].replace(",", "")) for m in found]
    except ValueError:
        return None
    return values if len(set(values)) == 4 else None


def describe(four):
    """The clues for each of the four answers, by how it looks next to the other three."""
    size = [len(a) for a in four]
    words = [WORD.findall(a.lower()) for a in four]
    sets = [set(w) for w in words]
    shared = Counter(w for s in sets for w in s)
    value = numbers(four)
    has_all, has_none = any(map(ALL.search, four)), any(map(NONE.search, four))
    order, out = sorted(size), []
    for i, a in enumerate(four):
        others = [s for j, s in enumerate(size) if j != i]
        alike = [len(sets[i] & s) / max(1, len(sets[i] | s)) for j, s in enumerate(sets) if j != i]
        rank = sorted(value).index(value[i]) if value else -1
        out.append({
            "place A": i == 0, "place B": i == 1, "place C": i == 2, "place D": i == 3,
            "letters": size[i], "length vs others": np.log((size[i] + 1) / (np.mean(others) + 1)),
            "length vs longest other": np.log((size[i] + 1) / (max(others) + 1)),
            "length vs shortest other": np.log((size[i] + 1) / (min(others) + 1)),
            "length rank": np.mean([j for j, s in enumerate(order) if s == size[i]]), "average length": np.mean(size),
            "all of the above": bool(ALL.search(a)), "none of the above": bool(NONE.search(a)),
            "another is all of the above": has_all and not ALL.search(a),
            "another is none of the above": has_none and not NONE.search(a),
            "always or never": len(SURE.findall(a)), "may or often": len(HEDGE.findall(a)), "not": len(NOT.findall(a)),
            "all numbers": value is not None, "number rank": rank, "middle number": rank in (1, 2), "end number": rank in (0, 3),
            "looks like the others": np.mean(alike), "looks like one other": max(alike), "looks least alike": min(alike),
            "shared words": sum(shared[w] - 1 for w in sets[i]) / max(1, len(sets[i])),
            "first word shared": sum(w[:1] == words[i][:1] for w in words) - 1,
            "last word shared": sum(w[-1:] == words[i][-1:] for w in words) - 1,
            "commas": a.count(","), "brackets": "(" in a, "digits": sum(c.isdigit() for c in a), "full stop": a.endswith("."),
            "capital": a[0].isupper(), "word length": np.mean([len(w) for w in words[i]] or [0]), "words": len(words[i]),
        })
    return out


def clues(answers):
    rows = [describe(four) for four in answers]
    names = list(rows[0][0])
    return np.array([[[float(d[n]) for n in names] for d in four] for four in rows], dtype=np.float32), names


def families(answers):
    """The same number for questions that share two answers, so they can be kept on the same side of the test."""
    parent = list(range(len(answers)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, four in enumerate(answers):
        plain = sorted({re.sub(r"\W+", " ", a.lower()).strip() for a in four
                        if not ALL.search(a) and not NONE.search(a) and re.search("[a-z]{3}", a.lower())})
        for a in range(len(plain)):
            for b in range(a + 1, len(plain)):
                j = seen.setdefault((plain[a], plain[b]), i)
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(answers))])


def word_score(answers, right, train, ask):
    """A simpler model that only looks at which words are in an answer. Its score is one more clue."""
    def flat(rows):
        return [a for i in rows for a in answers[i]]
    see = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    model = LogisticRegression(C=0.5, max_iter=200).fit(see.fit_transform(flat(train)), right[train].ravel())
    return model.predict_proba(see.transform(flat(ask)))[:, 1].reshape(-1, 4)


def train_and_answer(X, answers, right, family, train, test):
    """Train on one part and score the answers of the other, after 1 tree, 2 trees and so on."""
    inner = np.zeros((len(train), 4))
    for a, b in GroupKFold(4).split(train, groups=family[train]):
        inner[b] = word_score(answers, right, train[a], train[b])
    outer = word_score(answers, right, train, test)
    a = np.concatenate([X[train], inner[:, :, None]], 2).reshape(-1, X.shape[2] + 1)
    b = np.concatenate([X[test], outer[:, :, None]], 2).reshape(-1, X.shape[2] + 1)
    model = xgb.XGBClassifier(n_estimators=TREES, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
                              min_child_weight=20, n_jobs=2, random_state=0).fit(a, right[train].ravel())
    return test, [model.predict_proba(b, iteration_range=(0, k))[:, 1].reshape(-1, 4) for k in STAGES]


def marks(scores, right, rng):
    """1 for every question where the highest score is on the right answer. Ties are drawn."""
    pick = (scores + rng.random(scores.shape) * 1e-9).argmax(1)
    return right[np.arange(len(pick)), pick].astype(float)


def share(left, right):
    """The mark you'd expect from picking at random among the answers a rule leaves, nan if it leaves none."""
    k = left.sum(1)
    return np.where(k > 0, (left & right).sum(1) / np.maximum(k, 1), np.nan)


def quiz(hit, rng, size=10, need=5, times=200_000):
    """How often you'd pass a quiz made of these questions."""
    return ((hit[rng.integers(0, len(hit), (times, size))] > rng.random((times, size))).sum(1) >= need).mean()


def ask(four):
    exam, answers, right = questions()
    answers.append(four)
    right = np.concatenate([right, np.zeros((1, 4), bool)])
    X, _ = clues(answers)
    n = len(answers) - 1
    _, stages = train_and_answer(X, answers, right, families(answers), np.arange(n), np.array([n]))
    chance = stages[-1][0] / stages[-1][0].sum()
    for answer, c in sorted(zip(four, chance), key=lambda x: -x[1]):
        print(f"{100 * c:4.0f} in 100  {answer}")


def main():
    rng = np.random.default_rng(2026)
    exam, answers, right = questions()
    X, names = clues(answers)
    family, n = families(answers), len(answers)
    print(f"{n:,} questions: " + ", ".join(f"{e} {(exam == e).sum():,}" for e in SETS))

    # five rounds, then one with the right answers shuffled, then one for each exam left out completely
    rounds = list(GroupKFold(5, shuffle=True, random_state=1).split(X, groups=family))
    shuffled = right[rng.permutation(n)]
    jobs = [(right, tr, te) for tr, te in rounds] + [(shuffled, *rounds[0])]
    jobs += [(right, np.where(exam != e)[0], np.where(exam == e)[0]) for e in SETS]
    done = Parallel(n_jobs=max(1, min(6, os.cpu_count() // 2)))(
        delayed(train_and_answer)(X, answers, r, family, tr, te) for r, tr, te in jobs)

    scores = np.zeros((len(STAGES), n, 4))
    for test, stages in done[:5]:
        scores[:, test] = stages
    hits = [marks(s, right, rng) for s in scores]
    fake = marks(done[5][1][-1], shuffled[done[5][0]], rng).mean()
    new = [(e, marks(stages[-1], right[test], rng).mean()) for e, (test, stages) in zip(SETS, done[6:])]

    clue = {k: X[:, :, i] for i, k in enumerate(names)}
    is_all, is_none, middle = clue["all of the above"] > 0, clue["none of the above"] > 0, clue["middle number"] > 0
    is_all = is_all & (is_all.sum(1) == 1)[:, None]
    letters = np.where(is_none, -1, clue["letters"])
    longest = letters == letters.max(1, keepdims=True)
    rules = np.where(is_all.any(1)[:, None], is_all, np.where(middle.any(1)[:, None], middle, longest))
    is_none = is_none & (is_none.sum(1) == 1)[:, None]

    print("\nRight answers out of 100                  questions")
    table = [("always C", share(np.arange(4)[None] == np.full((n, 1), 2), right)),
             ("the longest answer", share(clue["letters"] == clue["letters"].max(1, keepdims=True), right)),
             ("all of the above, when it's there", share(is_all, right)),
             ("none of the above, when it's there", share(is_none, right)),
             ("one of the two middle numbers", 2 * share(middle, right)),
             ("the three rules together", share(rules, right)),
             ("the model", hits[-1])]
    for name, s in table:
        print(f"  {name:35s} {100 * np.nanmean(s):5.1f} {(~np.isnan(s)).sum():9,}")

    print("\nThe model after so many trees\n  " + ", ".join(f"{k}: {100 * h.mean():.1f}" for k, h in zip(STAGES, hits)))
    print(f"\nThe model with the right answers shuffled: {100 * fake:.1f}")
    print("The model on an exam it never trained on: " + ", ".join(f"{e} {100 * v:.1f}" for e, v in new))
    print("\nPassing a quiz of 10 questions with 5 right, out of 100")
    for name, hit in (("guessing", np.full(n, 0.25)), ("the three rules", share(rules, right)), ("the model", hits[-1])):
        print(f"  {name:16s} {100 * quiz(hit, rng):5.1f}")


if __name__ == "__main__":
    if "--ask" in sys.argv:
        four = sys.argv[sys.argv.index("--ask") + 1:]
        if len(four) != 4:
            sys.exit('give it four answers, each one in quotes: python exam.py --ask "one" "two" "three" "four"')
        ask(four)
    else:
        main()
