# Google Sheet Registration — Team_FP_06

**Sheet URL:** https://docs.google.com/spreadsheets/d/1mRf7-ssnrHoTwgfPSPsTyn0cBXpqUvOQ8X_TWi0y_rg/edit?usp=sharing

**Team row:** `Team_FP_06` (Ronna Gordon & Sivan Klapholz)

> **Action required:** Open the sheet above, sign in with your course Google account, and fill row **Team_FP_06** with the values below. Leave the approval columns (C, D) blank — the instructor will update those.

---

## Values to enter

| Column | Field | Value |
|--------|-------|-------|
| A | Team | `Team_FP_06` |
| B | Team Members | `Ronna Gordon & Sivan Klapholz` |
| C | Article Approved? | *(leave blank)* |
| D | Series Approved? | *(leave blank)* |
| E | Article | `Why do some combinations perform better than others? — Lichtendahl & Winkler (2020), IJF Vol 36 Issue 1` |
| F | Series-01 | `Y18379` |
| G | Series-02 | `Y11425` |
| H | Series-03 | `Q2923` |
| I | Series-04 | `Q8028` |
| J | Series-05 | `M32645` |
| K | Series-06 | `M24719` |
| L | Series-07 | `W123` |
| M | Series-08 | `D86` |
| N | Series-09 | `H195` |
| O | Series-10 | `M47860` |
| P | Notes | `All 6 M4 frequencies; varied categories; replaced flat series Y20146/D73 with Y18379/D86 for better EDA.` |

---

## Selected time series (metadata)

| # | M4 ID | Category | Frequency | Forecast horizon |
|---|-------|----------|-----------|------------------|
| 1 | Y20146 | Finance | Yearly | 6 |
| 2 | Y11425 | Demographic | Yearly | 6 |
| 3 | Q2923 | Macro | Quarterly | 8 |
| 4 | Q8028 | Micro | Quarterly | 8 |
| 5 | M32645 | Industry | Monthly | 18 |
| 6 | M24719 | Demographic | Monthly | 18 |
| 7 | W123 | Finance | Weekly | 13 |
| 8 | D73 | Macro | Daily | 14 |
| 9 | H195 | Other | Hourly | 48 |
| 10 | M47860 | Other | Monthly | 18 |

---

## Selected article (Task 3)

**Title:** Why do some combinations perform better than others?  
**Authors:** Kenneth C. Lichtendahl Jr. & Robert L. Winkler (2020)  
**Journal:** International Journal of Forecasting, Vol 36, Issue 1, pp. 142–149  
**Local file:** `IJF_M4_Issue/Why-do-some-combinations-perform-better-th_2020_International-Journal-of-For.pdf`

**Why this article:** Simple but interesting — drop the worst and most redundant methods from the Task 2 benchmarks, then combine the rest with a **trimmed mean**. The paper explains *why* (accuracy vs. diversity vs. robustness) and is easy to implement in Python without ML or custom competition code.

---

## Collision check (as of 2026-07-05)

Verified against existing sheet entries — **no overlap** with other teams’ series or articles:

- FFORMA, ES-RNN, GROEC, Weighted Ensemble, Simple Combination, Card forecasts, etc. are already taken by other teams.
- None of our 10 series IDs appear in other teams’ rows.

---

## After submitting

1. Wait for instructor to set **Article Approved?** and **Series Approved?** to `Yes`.
2. If rejected, check email for feedback and pick alternatives from `registration/ALTERNATIVE_CHOICES.md`.
