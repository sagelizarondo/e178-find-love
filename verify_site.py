import sys, json, threading, http.server, functools, numpy as np, pandas as pd
sys.path.insert(0, '.')
import export_model as em
from playwright.sync_api import sync_playwright
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

csv = sys.argv[1]
df = pd.read_csv(csv, encoding="ISO-8859-1")
comb, _ = em.clean(df)
race = df.groupby('iid')['race'].first()
waves = comb['wave']; x = comb.drop(columns=['match','iid','pid','wave']); y = comb['match']
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7).split(x, y, groups=waves))
pipe = Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression(solver='liblinear', penalty='l2', C=0.01, class_weight='balanced', random_state=42))])
pipe.fit(x.iloc[tr][em.FEATURES], y.iloc[tr])
# raw career codes per person (after grouping) from a dummy-free version
raw_c = df.groupby('iid')['career_c'].first()
test = comb.iloc[te]
probs = pipe.predict_proba(x.iloc[te][em.FEATURES])[:, 1]

server = http.server.ThreadingHTTPServer(('127.0.0.1', 8765), functools.partial(http.server.SimpleHTTPRequestHandler, directory='docs'))
threading.Thread(target=server.serve_forever, daemon=True).start()
LOOK = ['attr1_1','sinc1_1','intel1_1','fun1_1','amb1_1','shar1_1']; SELF=['attr3_1','sinc3_1','intel3_1','fun3_1','amb3_1']
INT = ['sports','tvsports','exercise','dining','museums','art','hiking','gaming','clubbing','reading','tv','theater','movies','concerts','music','shopping','yoga']
diffs, checked, skipped = [], 0, 0
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox','--no-proxy-server'])
    page = b.new_page(); errs = []
    page.on('pageerror', lambda e: errs.append(str(e))); page.on('console', lambda m: m.type == 'error' and errs.append(m.text))
    page.goto('http://127.0.0.1:8765/index.html'); page.wait_for_function('MODEL !== null')
    for j, (idx, row) in enumerate(test.iterrows()):
        ans = {}
        ok = True
        for p, iid in (('f', row['iid']), ('m', row['pid'])):
            for k in LOOK + SELF + INT + ['date','go_out','imprelig']:
                ans[f'{k}_{p}'] = float(row[f'{k}_{p}'])
            ans[f'race_{p}'] = race.get(iid); ans[f'career_c_{p}'] = raw_c.get(iid)
            if any(pd.isna(ans[f'{k}_{p}']) for k in ['race','career_c']): ok = False
            if sum(row[f'{k}_{p}'] for k in LOOK) != 100 or any(row[f'{k}_{p}'] != int(row[f'{k}_{p}']) for k in LOOK): ok = False
            if any(not (1 <= row[f'{k}_{p}'] <= 10) or row[f'{k}_{p}'] != int(row[f'{k}_{p}']) for k in SELF + INT + ['imprelig']): ok = False
        if ok and ((ans['race_f'] == ans['race_m']) != bool(row['samerace'])): ok = False
        if not ok: skipped += 1; continue
        # fill the real form controls, then run the page's own functions
        page.evaluate("""a => { for (const [k, v] of Object.entries(a)) { const e = document.getElementById(k); e.value = String(v); e.dispatchEvent(new Event('input')); e.dispatchEvent(new Event('change')); } }""",
                      {k: int(v) for k, v in ans.items()})
        pjs = page.evaluate("predict(buildFeatureVector(readPerson('f'), readPerson('m'))).p")
        diffs.append(abs(pjs - probs[j])); checked += 1
    # full UI click-through on the last filled pair
    page.click('button[type=submit]'); page.wait_for_selector('#results', state='visible')
    print('UI shows:', page.inner_text('#probText'), '|', page.inner_text('#percentile'))
    print('up:', page.inner_text('#upList').replace('\n', ' / ')); print('down:', page.inner_text('#downList').replace('\n', ' / '))
    page.set_viewport_size({'width': 1200, 'height': 900}); page.screenshot(path='shot_results.png', full_page=False)
    page.evaluate("window.scrollTo(0,0)"); page.screenshot(path='shot_top.png')
    m = b.new_page(viewport={'width': 390, 'height': 844}); m.goto('http://127.0.0.1:8765/index.html'); m.wait_for_function('MODEL !== null')
    m.screenshot(path='shot_phone.png'); m.click('button[type=submit]'); m.wait_for_timeout(600); m.screenshot(path='shot_phone_err.png')
    print('JS errors:', errs)
    b.close()
server.shutdown()
print(f'checked {checked} real test dates (skipped {skipped} with out-of-range or missing answers); max |p_js - p_sklearn| = {max(diffs):.2e}')
