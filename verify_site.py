"""Check the site against scikit-learn on real test dates, then click through the whole flow.

Usage (from the repository root):  python3 verify_site.py "Speed Dating Data.csv" [chrome-path]
Needs: pandas, scikit-learn 1.5.x, playwright (pip install playwright; python -m playwright install chromium).
Writes screenshots of every screen to screenshots/.
"""
import functools
import http.server
import sys
import threading
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import export_model as em

ROOT = Path(__file__).parent
SITE = str(ROOT / "docs")
SHOTS = ROOT / "screenshots"
csv = sys.argv[1]
chrome = sys.argv[2] if len(sys.argv) > 2 else None

df = pd.read_csv(csv, encoding="ISO-8859-1")
comb, _ = em.clean(df)
race = df.groupby("iid")["race"].first()
career = df.groupby("iid")["career_c"].first()
waves = comb["wave"]
x = comb.drop(columns=["match", "iid", "pid", "wave"])
y = comb["match"]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7).split(x, y, groups=waves))
pipe = Pipeline([("scaler", StandardScaler()),
                 ("model", LogisticRegression(solver="liblinear", penalty="l2", C=em.C,
                                              class_weight="balanced", random_state=em.SEED))])
pipe.fit(x.iloc[tr][em.FEATURES], y.iloc[tr])
probs = pipe.predict_proba(x.iloc[te][em.FEATURES])[:, 1]
test = comb.iloc[te]

LOOK = ["attr1_1", "sinc1_1", "intel1_1", "fun1_1", "amb1_1", "shar1_1"]
SELF = ["attr3_1", "sinc3_1", "intel3_1", "fun3_1", "amb3_1"]
INT = ["sports", "tvsports", "exercise", "dining", "museums", "art", "hiking", "gaming", "clubbing",
       "reading", "tv", "theater", "movies", "concerts", "music", "shopping", "yoga"]


def person(row, p, iid):
    """One person's answers as the form would hold them, or None if the form couldn't represent them."""
    a = {k: row[f"{k}_{p}"] for k in LOOK + SELF + INT + ["date", "go_out", "imprelig"]}
    a["race"], a["career_c"] = race.get(iid), career.get(iid)
    if pd.isna(a["race"]) or pd.isna(a["career_c"]):
        return None
    ok = (sum(a[k] for k in LOOK) == 100
          and all(float(v).is_integer() for v in a.values())
          and all(1 <= a[k] <= 10 for k in SELF + INT + ["imprelig"]))
    return {k: int(v) for k, v in a.items()} if ok else None


def sk_prob(f, m):
    """Score one pair with scikit-learn, building the 38 columns the way the notebook did."""
    import json
    kept = json.load(open(Path(SITE) / "model.json"))["careers_kept"]
    people = {"f": f, "m": m}
    row = {}
    for name in em.FEATURES:
        if name == "samerace":
            row[name] = float(f["race"] == m["race"])
        elif name.startswith("career_c_"):
            p, code = name[9], int(float(name.split("_")[-1]))
            c = people[p]["career_c"]
            c = c if c in kept["woman" if p == "f" else "man"] else 15
            row[name] = float(c == code)
        else:
            base, p = name.rsplit("_", 1)
            row[name] = float(people[p][base])
    return pipe.predict_proba(pd.DataFrame([row])[em.FEATURES])[0, 1]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765),
                                      functools.partial(Quiet, directory=SITE))
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:8765/index.html"

with sync_playwright() as pw:
    launch = {"args": ["--no-proxy-server"]}
    if chrome:
        launch["executable_path"] = chrome
    b = pw.chromium.launch(**launch)
    errs = []
    page = b.new_page()
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.goto(URL)
    page.wait_for_function("MODEL !== null")
    diffs, skipped = [], 0
    for j, (_, row) in enumerate(test.iterrows()):
        f, m = person(row, "f", row["iid"]), person(row, "m", row["pid"])
        if not f or not m or (f["race"] == m["race"]) != bool(row["samerace"]):
            skipped += 1
            continue
        pjs = page.evaluate("([f, m]) => { state.answers = {f, m}; "
                            "return predict(buildFeatureVector(readPerson('f'), readPerson('m'))).p }", [f, m])
        diffs.append(abs(pjs - probs[j]))
    print(f"Math: checked {len(diffs)} real test dates (skipped {skipped} with answers outside the form's ranges); "
          f"max |browser - sklearn| = {max(diffs):.1e}")

    # Click through the whole pass-the-phone flow on a phone-sized and a desktop-sized screen.
    SHOTS.mkdir(exist_ok=True)
    for name, vp in [("phone", {"width": 390, "height": 844}), ("desktop", {"width": 1280, "height": 860})]:
        pg = b.new_page(viewport=vp)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(URL)
        pg.wait_for_function("MODEL !== null")
        pg.wait_for_timeout(500)
        pg.screenshot(path=SHOTS / f"{name}-1-welcome.png")
        pg.click("[data-start=m]")
        for who in ["m", "f"]:
            pg.wait_for_timeout(400)
            if who == "m":
                pg.screenshot(path=SHOTS / f"{name}-2-survey-step1.png")
            for step in range(4):
                if step == 0 and who == "f":   # uneven importance ratings -> check the 0-10 to 100-point conversion
                    for k, v in zip(LOOK, [8, 6, 6, 4, 2, 4]):
                        pg.fill(f"#q_imp_{k}", str(v))
                    pg.evaluate("window.scrollTo(0, 0)")
                    pg.wait_for_timeout(200)
                    pg.screenshot(path=SHOTS / f"{name}-2b-split.png")
                if step == 3:
                    pg.click("#nextBtn")  # blocked: questions still unanswered
                    pg.wait_for_timeout(300)
                    if who == "m":
                        pg.screenshot(path=SHOTS / f"{name}-3-missing.png")
                    pg.check("input[name=date][value='3']", force=True)
                    pg.check("input[name=go_out][value='2']", force=True)
                    pg.check("input[name=race][value='4']", force=True)
                    pg.select_option("#q_career", "5" if who == "m" else "7")
                    if who == "m":
                        pg.screenshot(path=SHOTS / f"{name}-4-about.png", full_page=True)
                pg.click("#nextBtn")
                pg.wait_for_timeout(150)
            if who == "m":
                pg.wait_for_selector("#screen-handoff.active")
                pg.wait_for_timeout(500)
                pg.screenshot(path=SHOTS / f"{name}-5-handoff.png")
                pg.click("#handoffBtn")
        pg.wait_for_selector("#screen-results.active")
        pg.wait_for_timeout(1600)
        pg.screenshot(path=SHOTS / f"{name}-6-results.png", full_page=True)
        p = pg.evaluate("predict(buildFeatureVector(readPerson('f'), readPerson('m'))).p")
        f_raw, m_raw = pg.evaluate("[readPerson('f'), readPerson('m')]")
        split = [round(f_raw[k], 2) for k in LOOK]
        print(f"{name}: flow completed, page shows {pg.inner_text('#bigNum').strip()} (page p = {p:.4f}, "
              f"scikit-learn on the same answers = {sk_prob(f_raw, m_raw):.4f}); woman's 100-point split {split}")
    print("JS errors:", errs or "none")
    b.close()
srv.shutdown()
