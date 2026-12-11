# Notebook vs report: mismatches (E178 Team 9)

Checked against `code.ipynb` (uploaded Dec 11) and "E178 Final Project Report - Team 9" (PDF).
`export_model.py` refits the final model and reproduces the report's headline numbers exactly:
CV F-beta 0.3957 (report 0.396), test F-beta 0.3368 (report 0.3368 / 0.337), test baseline 0.310.

| # | Where | What it says | What the notebook actually does | Fix |
|---|---|---|---|---|
| 1 | Report comparison table, LR + forward selection row; notebook cell 71 | "C=1e-3" | `ffs_pipe` uses **C = 0.01** (cell 20). With C = 1e-3 the CV would be 0.386, not 0.396. | Change to C = 1e-2 |
| 2 | Notebook cell 71 | "39 features" | 38 features (cell 21). The report table already says 38. | Change to 38 |
| 3 | Report Fig 1.3 caption | "C=10^(-2) and L1 (Left), L2 (Right)" | C is right. The final model is **L2** only, so only the right panel is the final model. | Say which panel is the final model |
| 4 | Report, metric section | "beta = 2, which weights recall … twice" | `beta = np.sqrt(2)` (β² = 2). | Write "β = √2 (β² = 2), so recall counts twice as much as precision" |
| 5 | Notebook cell 20 | Forward selection search | It's commented out, and the 38 features are hard-coded from an earlier run. The hard-coded list gives exactly the reported scores. | Fine to leave as is. Maybe say in the report that the search was run once and its result saved |
| 6 | Final LR threshold | Not stated in the report | 0.5 (cell 74 uses `.predict()`). At 0.5 the model flags 46% of test dates as matches, while 13% really were. | Optional: mention the threshold in the LR section, since the NN, RF and VAE all use tuned thresholds |

Minor, no change needed:
- Rare careers (fewer than 50 dates) are grouped into "Other" using counts from the full cleaned data, before the
  train/test split. That's a tiny leak of test information into a preprocessing choice and doesn't change any result.
