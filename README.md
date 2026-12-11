# "Are You Going to Find Love?" (E178 Team 9 compatibility site)

A static site styled after our "Are You Going to Find Love?" deck. Two people (a woman and a man, as in the original study)
take turns on the same phone:

1. **Pick who goes first** (woman or man).
2. **That person answers the Columbia sign-up survey** in four short steps: what they look for (100 points), how they rate themselves, their interests, and a bit about them.
3. **"Pass it to your partner"** screen. The first person's answers stay hidden, and Back never leads into them.
4. **The partner answers the same survey.**
5. **Results:** the model's match probability, a percentile against the 791 held-out test dates, the top 3 answers that pushed the score up and down (coefficient × standardized answer), and the disclaimer (F-beta 0.337 vs 0.310 baseline).

Nothing leaves the browser. Fonts (Bricolage Grotesque and Ballet, OFL) and icons (Lucide, ISC) are self-hosted or inlined, so the page makes no requests to other sites. Screenshots of every screen are in `screenshots/`.

## Files

| File | What it is |
|---|---|
| `export_model.py` | Re-runs the notebook's cleaning and split, refits the final LR, prints CV/test F-beta, writes `docs/model.json` |
| `docs/index.html` | The whole page (HTML + CSS + vanilla JS) |
| `docs/fonts/` | Self-hosted fonts and their license note |
| `docs/model.json` | Feature order, scaler `mean`/`scale`, `coef`, `intercept`, threshold, career grouping, sorted test-set probabilities |
| `verify_site.py` | Optional check: runs the page's own code on 686 real test dates and compares with scikit-learn (max difference 1.5e-8), then clicks through the whole flow on phone and desktop sizes and saves screenshots |
| `MISMATCHES.md` | Differences between the notebook and the report |

## The model (as fit in `code.ipynb`)

`StandardScaler` → `LogisticRegression(penalty="l2", C=0.01, solver="liblinear", class_weight="balanced", random_state=42)`
on the 38 forward-selected features (cell 21). Split: `GroupShuffleSplit(test_size=0.2, random_state=7)` by wave.
CV: 3-fold `GroupKFold` by wave. Decision threshold: 0.5 (the notebook calls `.predict()`).

Running `export_model.py` prints:

```
Baseline (predict all match): CV 0.3849  test 0.3099
Final LR: train 0.4146  CV 0.3957  test 0.3368
```

This matches the report (CV 0.396, test 0.337).

How the page turns answers into features, matching the notebook:
- **Career:** any career chosen in fewer than 50 cleaned dates was merged into 15 ("Other"). Women keep codes
  1–7, 9, 10, 11, 15 and men keep 1, 2, 4, 5, 6, 7, 9, 10, 15. Anything else becomes 15. Lawyer (1) is the dropped
  reference category. The kept lists are stored in `model.json`.
- **100-point questions** are used as-is (no rescaling). In the cleaned data they already sum to 100 in every wave.
  The page won't compute until both people's six answers add up to 100.
- **samerace** = 1 if both picked the same race. If either picks "Prefer not to say", the page uses the training mean,
  which adds nothing to the score. (The notebook had no missing values here. It dropped every date with any blank
  answer, so this fallback is the site's own choice.)
- **Every other question is required**, since the notebook never imputed missing answers.

## Run locally

The page loads `model.json` with `fetch`, so it has to be served over HTTP. Double-clicking `index.html` won't work.

```bash
cd docs
python3 -m http.server 8000
# open http://localhost:8000
```

To regenerate the model (needs pandas and scikit-learn 1.5.x):

```bash
pip install pandas scikit-learn==1.5.2
python3 export_model.py "Speed Dating Data.csv"      # writes docs/model.json
```

## Deploy to GitHub Pages

This repository is **private** and Pages is **not** turned on yet. On GitHub Free/Pro/Team, a Pages site is always
public on the internet, even when the repository is private. Only Enterprise Cloud can limit a Pages site to signed-in
members. So turning Pages on is the step that makes the site public.

When you're ready to go public:

1. On GitHub, go to **Settings → Pages**.
2. Under **Build and deployment**, choose **Deploy from a branch**, pick `main` and the `/docs` folder, and save.
   On GitHub Free, Pages needs the repository to be public first (**Settings → General → Danger Zone → Change visibility**).
   Pro/Team accounts can publish Pages from a private repository, but the site itself is still public.
3. After a minute the site is live at `https://<your-username>.github.io/e178-find-love/`.

To preview privately before then, clone the repository and run the local server above.

## Where Phase 2 (opt-in data donation) goes

**Don't turn this on until the instructor or GSI says yes.** Collecting public survey data for a report can count
as human-subjects research (Berkeley CPHS).

In `docs/index.html`, `showResults()` is the place to add it:

1. Add an **unticked** checkbox under the results card: "Donate my answers anonymously to help Team 9 improve the model."
2. Only if it is ticked, `POST` `state.answers.f`, `state.answers.m` and the predicted `p` to your
   endpoint (a Google Apps Script web app writing to a Sheet, or a Supabase/Firebase table). Send no names, emails or
   free text. Make race optional, and don't log IPs (Apps Script doesn't give them to you, while Supabase/Firebase
   logging must be checked).
3. To get a label, add an optional follow-up later: "Did you two go on a second date?" Without labels, the donated
   data can't be used to retrain the model, so say so on the page.
4. Update the note at the top of the page, which currently says answers never leave the browser.
