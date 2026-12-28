"""Download the exam questions, about 10 MB, into the data folder.

Four public sets of multiple choice questions from Hugging Face. Only the answers, the number
of the right one and the subject are kept. The question itself is thrown away here, so nothing
after this can read it.

    python download.py
"""

import gzip
import json
import pathlib
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(__file__).parent / "data"
API = "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&length=100&offset={}"


def school(r):
    c = r["choices"]
    if r["answerKey"] in c["label"]:
        return c["text"], c["label"].index(r["answerKey"]), r["id"].rsplit("_", 1)[0]


def college(r):
    return r["choices"], r["answer"], r["subject"]


def medical(r):
    return [r["opa"], r["opb"], r["opc"], r["opd"]], r["cop"], r["subject_name"]


def spain(r):
    d = r["data"]
    keys = sorted(d["Options"])
    if d["Correct Option"] in keys:
        return [d["Options"][k] for k in keys], keys.index(d["Correct Option"]), r["topic_name"]


# name: (dataset, [(config, split, rows)], how many pages of 100 to take at random, reader)
SETS = {
    "school": ("allenai%2Fai2_arc", [
        ("ARC-Challenge", "train", 1119), ("ARC-Challenge", "test", 1172), ("ARC-Challenge", "validation", 299),
        ("ARC-Easy", "train", 2251), ("ARC-Easy", "test", 2376), ("ARC-Easy", "validation", 570)], None, school),
    "college": ("cais%2Fmmlu", [("all", "test", 14042)], None, college),
    "medical": ("openlifescienceai%2Fmedmcqa", [("default", "train", 182822)], 200, medical),
    "spain": ("openlifescienceai%2Fheadqa", [
        ("default", "train", 2657), ("default", "validation", 1366), ("default", "test", 2742)], None, spain),
}


def page(url):
    for wait in (1, 3, 8, 15, 25, 0):
        try:
            request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
            with urllib.request.urlopen(request, timeout=30) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
            return [x["row"] for x in json.loads(body)["rows"]]
        except OSError:
            time.sleep(wait)


def main():
    OUT.mkdir(exist_ok=True)
    for name, (dataset, splits, some, read) in SETS.items():
        urls = [API.format(dataset, c, s, o) for c, s, n in splits for o in range(0, n, 100)]
        if some:
            urls = random.Random(2026).sample(urls, some)
        with ThreadPoolExecutor(4) as pool:
            pages = list(pool.map(page, urls))
        rows = [q for p in pages if p for q in map(read, p) if q]
        with open(OUT / f"{name}.jsonl", "w", encoding="utf8") as f:
            for answers, right, topic in rows:
                f.write(json.dumps({"options": [str(a) for a in answers], "right": right, "topic": topic}, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows):,} questions, {pages.count(None)} of {len(urls)} pages missing")


if __name__ == "__main__":
    main()
