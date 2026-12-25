# Controlled Experiment: `exp_domain_text_removed_v1`

> **Experiment Status:** Diagnostic candidate **only** — **NOT promoted, NOT deployed, no model saved to `models/general/`.**  
> **Original Model Integrity:** `models/general/desktop_general_v1/pipeline.joblib` SHA256 verified **unchanged** (`af3fe5864c2d9b24cce0b66dbfce658468c6ca55a793b63a6e9b7595bdad8c09`). `models/general/active.json` verified **unchanged**.  
> **Structured Output:** [`evaluation/exp_domain_text_removed_v1.json`](../evaluation/exp_domain_text_removed_v1.json)  
> **Runner Script:** [`scripts/run_exp_domain_text_removed_v1.py`](../scripts/run_exp_domain_text_removed_v1.py)

---

## 1. Objective & Strict Controlled Design

Test whether removing **only** raw `domain` text (`domain: <domain>`) from the TF-IDF document — while keeping `domain_category`, `url_path`, `window_title`, `page_title`, `app_category`, `prev_app_category`, `duration_log`, `hour_sin`, and `hour_cos` **100% unchanged** — improves unseen-app generalization and confidence calibration.

### Critical Methodological Fix vs Phase D Audit
In `scripts/run_generalization_audit.py` (Phase D), `ablate_remove_domain_text` toggled `use_domain=False`, which accidentally removed **both** `domain:` **and** `path:` (`url_path`) from the text string and changed segment order to `window, page, domain, path`.  
This experiment strictly mirrors `backend/ml/features.py` (`window, domain, page, path`) and omits **only** `f"domain: {row.get('domain') or ''}"`, keeping `url_path` (`path:`) intact.

### Fixed Configuration (Zero Other Changes)
- **Dataset:** `synthetic_bootstrap_v1` (`1,100` rows, `550` grouped sessions)
- **Splits:** exact same `bootstrap_train.parquet` (`768`), `bootstrap_val.parquet` (`166`), `bootstrap_test.parquet` (`166`), and unseen-app holdout `['Cursor.exe', 'Obsidian.exe', 'brave.exe']` (`789` train / `311` holdout)
- **Classifier:** `LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)`
- **TF-IDF:** `word(1,2) + char_wb(3,4)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `lowercase=True`
- **Structured Features:** `OneHotEncoder(handle_unknown="ignore")` on `[app_category, domain_category, prev_app_category]` + `StandardScaler(with_mean=False)` on `[duration_log, hour_sin, hour_cos]`
- **Confidence threshold:** `0.60`

---

## 2. Single-Feature Diff Verification (Programmatically Asserted)

| Split | Rows | Text Rows Changed | Non-empty `domain` | Non-empty `url_path` Retained | `domain_category` Present & Unique |
|---|---:|---:|---:|---:|---|
| `train` | `768` | `768` | `407` | `407` (100%) | Yes (`16` categories) |
| `val` | `166` | `166` | `89` | `89` (100%) | Yes (`16` categories) |
| `session_grouped_test` | `166` | `166` | `85` | `85` (100%) | Yes (`15` categories) |
| `unseen_app_train` | `789` | `789` | `306` | `306` (100%) | Yes (`15` categories) |
| `unseen_app_holdout` | `311` | `311` | `275` | `275` (100%) | Yes (`12` categories) |

- **Structured columns:** bit-for-bit identical across all 5 splits (`pd.testing.assert_series_equal(..., check_exact=True)`).
- **Fitted `OneHotEncoder` (unseen-app model):** `['app_category', 'domain_category', 'prev_app_category']` (`domain_category` has `15` fitted categories in both baseline and experiment).
- **TF-IDF matrix size change (unseen-app fit):** `3,089 → 2,928` features (`word`: `724 → 673`, `char_wb`: `2,325 → 2,215`) — purely raw domain tokens removed.

---

## 3. Head-to-Head Metrics vs `exp3` Baseline

### A. Validation Split (`n = 166`)
| Metric | `exp3` Baseline | `exp_domain_text_removed_v1` | Delta |
|---|---:|---:|---:|
| Accuracy | `1.0000` | `1.0000` | `0.0000` |
| Macro F1 | `1.0000` | `1.0000` | `0.0000` |
| Weighted F1 | `1.0000` | `1.0000` | `0.0000` |
| Log Loss | `0.0569` | **`0.0567`** | `-0.0002` |
| Brier Score | `0.0065` | **`0.0064`** | `-0.0001` |
| ECE | `0.0538` | **`0.0536`** | `-0.0002` |
| Review Rate (`<0.60`) | `0.0000` | `0.0000` | `0.0000` |
| High-Conf Accuracy | `1.0000` | `1.0000` | `0.0000` |
| High-Conf Incorrect | `0 / 0` | `0 / 0` | `0` |

### B. Session-Grouped Test Split (`n = 166`)
| Metric | `exp3` Baseline | `exp_domain_text_removed_v1` | Delta |
|---|---:|---:|---:|
| Accuracy | `1.0000` | `1.0000` | `0.0000` |
| Macro F1 | `1.0000` | `1.0000` | `0.0000` |
| Weighted F1 | `1.0000` | `1.0000` | `0.0000` |
| Log Loss | `0.0645` | **`0.0642`** | `-0.0003` |
| Brier Score | `0.0080` | **`0.0079`** | `-0.0001` |
| ECE | `0.0607` | **`0.0605`** | `-0.0002` |
| Review Rate (`<0.60`) | `0.0000` | `0.0000` | `0.0000` |
| High-Conf Accuracy | `1.0000` | `1.0000` | `0.0000` |
| High-Conf Incorrect | `0 / 0` | `0 / 0` | `0` |

### C. Unseen-App Holdout (`Cursor.exe`, `Obsidian.exe`, `brave.exe`, `n = 311`)
| Metric | `exp3` Baseline | `exp_domain_text_removed_v1` | Delta |
|---|---:|---:|---:|
| Accuracy | `0.7138` | `0.7042` | `-0.0096` (`-3` rows) |
| Macro F1 | `0.5990` | `0.5959` | `-0.0031` |
| Weighted F1 | `0.6666` | `0.6591` | `-0.0075` |
| **Log Loss** | `1.2945` | **`1.2123`** | **`-0.0822`** ✅ |
| **Brier Score** | `0.5090` | **`0.4731`** | **`-0.0359`** ✅ |
| **ECE** | `0.2324` | **`0.1482`** | **`-0.0842` (`-36.2%`)** ✅ |
| Review Rate (`<0.60`) | `0.3666` | `0.4277` | `+0.0611` (`+19` rows) |
| **High-Conf Accuracy (`>=0.60`)** | `0.7259` | **`0.8258`** | **`+0.0999` (`+10.0 pts`)** ✅ |
| **High-Conf Correct (`>=0.60`)** | `143` | **`147`** | **`+4` rows** ✅ |
| **High-Conf Incorrect (`>=0.60`)** | **`54 / 89`** | **`31 / 92`** | **`-23` (`-42.6%`)** ✅ |
| Low-Conf Incorrect Caught (`<0.60`) | `35` | **`61`** | **`+26` caught** ✅ |
| Mean Conf (Correct / Errors) | `0.6696` / `0.5765` | **`0.6790` / `0.4872`** | Separation **`0.0931 → 0.1918` (`2.1×`)** |

*(Reference note vs Phase D `feature_ablation.json`: Phase D removed both `domain:` and `url_path` and got unseen-app Acc `0.7074`, LL `1.2349`, Brier `0.4824`, ECE `0.1306`. Keeping `url_path` while removing only `domain:` achieved **better Log Loss (`1.2123` vs `1.2349`) and Brier (`0.4731` vs `0.4824`)**.)*

---

## 4. Per-Class Precision, Recall & F1 (Unseen-App Holdout)

| Class | Support | Base P / R / F1 | Exp P / R / F1 | Δ F1 |
|---|---:|---:|---:|---:|
| `software_development` | `23` | `0.7419 / 1.0000 / 0.8519` | `0.7931 / 1.0000 / 0.8846` | **`+0.0327`** |
| `technical_learning` | `55` | `0.6250 / 1.0000 / 0.7692` | `0.5500 / 1.0000 / 0.7097` | **`-0.0595`** |
| `academic_study` | `13` | `0.5652 / 1.0000 / 0.7222` | `0.5652 / 1.0000 / 0.7222` | `0.0000` |
| `research_and_reading` | `31` | `1.0000 / 0.3871 / 0.5581` | `1.0000 / 0.3871 / 0.5581` | `0.0000` |
| `writing_and_planning` | `10` | `0.0000 / 0.0000 / 0.0000` | `0.0000 / 0.0000 / 0.0000` | `0.0000` |
| `communication` | `19` | `0.0000 / 0.0000 / 0.0000` | `0.0000 / 0.0000 / 0.0000` | `0.0000` |
| `entertainment` | `26` | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` | `0.0000` |
| `social_media` | `51` | `0.5730 / 1.0000 / 0.7286` | `0.6125 / 0.9608 / 0.7481` | **`+0.0195`** |
| `shopping_and_browsing` | `49` | `1.0000 / 0.4490 / 0.6197` | `1.0000 / 0.4490 / 0.6197` | `0.0000` |
| `system_and_idle` | `0` | `0.0000 / 0.0000 / 0.0000` | `0.0000 / 0.0000 / 0.0000` | `0.0000` |
| `uncertain_or_mixed` | `34` | `1.0000 / 0.5882 / 0.7407` | `1.0000 / 0.5588 / 0.7170` | **`-0.0237`** |

### By Application (Unseen-App Holdout)
| App | Total | Base Acc (HC Wrong) | Exp Acc (HC Wrong) |
|---|---:|---:|---:|
| `Cursor.exe` | `13` | `1.0000` (`0`) | `1.0000` (`0`) |
| `Obsidian.exe` | `23` | `0.5652` (`0`) | `0.5652` (`0`) |
| `brave.exe` | `275` | `0.7127` (`54`) | `0.7018` (**`31`**) |

### All 3 Regressed Samples (0 Fixed, 3 Regressed)
All 3 regressed samples were **already ultra-low-confidence (~0.20)** in the baseline and remain routed to `needs_review` (`< 0.60`):
- `boot_00528` (`brave.exe`, `linkedin.com`): `social_media → technical_learning` (`base_conf=0.2069`, `exp_conf=0.2142`)
- `boot_00389` (`brave.exe`, `medium.com`): `uncertain_or_mixed → technical_learning` (`base_conf=0.1989`, `exp_conf=0.2055`)
- `boot_00662` (`brave.exe`, `linkedin.com`): `social_media → technical_learning` (`base_conf=0.2040`, `exp_conf=0.2125`)

---

## 5. High-Confidence Error Pairs & Calibration Bins (Unseen-App Holdout)

### High-Confidence Incorrect Pairs (`>= 0.60`)
| Error Pair | `exp3` Baseline | `exp_domain_text_removed_v1` | Change |
|---|---:|---:|---:|
| `shopping_and_browsing → social_media` | **`27`** | **`1`** | **`-26`** ✅ |
| `research_and_reading → technical_learning` | `19` | `17` | `-2` |
| `uncertain_or_mixed → technical_learning` | `8` | `13` | `+5` ⚠️ |
| **Total** | **`54`** | **`31`** | **`-23` (`-42.6%`)** |

### Reliability Bin Comparison (`n_bins = 10`)
| Bin | Base Count / Conf / Acc / Gap | Exp Count / Conf / Acc / Gap |
|---|---|---|
| `0.1-0.2` | `2` / `0.1965` / `0.5000` / `0.3035` | `9` / `0.1840` / `0.0000` / `0.1840` |
| `0.2-0.3` | `50` / `0.2476` / `0.6400` / `0.3924` | `46` / `0.2407` / `0.7174` / `0.4767` |
| `0.3-0.4` | `13` / `0.3448` / `0.6154` / `0.2706` | `10` / `0.3497` / `0.5000` / `0.1503` |
| `0.4-0.5` | `14` / `0.4566` / `0.7857` / `0.3291` | `23` / `0.4659` / `0.3478` / `0.1181` |
| **`0.5-0.6`** | `35` / `0.5504` / `0.7714` / `0.2210` | `45` / `0.5517` / `0.5778` / **`0.0261`** |
| **`0.6-0.7`** | `26` / `0.6526` / `0.4231` / `0.2296` | `37` / `0.6560` / `0.5135` / **`0.1425`** |
| **`0.7-0.8`** | `78` / `0.7582` / `0.5128` / `0.2454` | `49` / `0.7483` / `0.7347` / **`0.0136`** |
| **`0.8-0.9`** | `71` / `0.8485` / `0.9859` / `0.1374` | `67` / `0.8561` / `1.0000` / `0.1439` |
| `0.9-1.0` | `22` / `0.9403` / `1.0000` / `0.0597` | `25` / `0.9383` / `1.0000` / `0.0617` |

---

## 6. Full 11×11 Confusion Matrices (Unseen-App Holdout)

Class key: `sw_dev=software_development`, `tech_lrn=technical_learning`, `acad=academic_study`, `research=research_and_reading`, `writing=writing_and_planning`, `comm=communication`, `entert=entertainment`, `social=social_media`, `shop=shopping_and_browsing`, `admin=system_and_idle`, `uncert=uncertain_or_mixed`.

### `exp3` Baseline
```text
         sw_dev tech_lrn   acad research writing   comm entert social   shop  admin uncert
sw_dev       23        0      0        0       0      0      0      0      0      0      0
tech_lrn      0       55      0        0       0      0      0      0      0      0      0
acad          0        0     13        0       0      0      0      0      0      0      0
research      0       19      0       12       0      0      0      0      0      0      0
writing       0        0     10        0       0      0      0      0      0      0      0
comm          8        0      0        0       0      0      0     11      0      0      0
entert        0        0      0        0       0      0     26      0      0      0      0
social        0        0      0        0       0      0      0     51      0      0      0
shop          0        0      0        0       0      0      0     27     22      0      0
admin         0        0      0        0       0      0      0      0      0      0      0
uncert        0       14      0        0       0      0      0      0      0      0     20
```

### `exp_domain_text_removed_v1`
```text
         sw_dev tech_lrn   acad research writing   comm entert social   shop  admin uncert
sw_dev       23        0      0        0       0      0      0      0      0      0      0
tech_lrn      0       55      0        0       0      0      0      0      0      0      0
acad          0        0     13        0       0      0      0      0      0      0      0
research      0       19      0       12       0      0      0      0      0      0      0
writing       0        0     10        0       0      0      0      0      0      0      0
comm          6        9      0        0       0      0      0      4      0      0      0
entert        0        0      0        0       0      0     26      0      0      0      0
social        0        2      0        0       0      0      0     49      0      0      0
shop          0        0      0        0       0      0      0     27     22      0      0
admin         0        0      0        0       0      0      0      0      0      0      0
uncert        0       15      0        0       0      0      0      0      0      0     19
```

*(Note why `technical_learning` precision fell `0.6250 → 0.5500`: `9` already-wrong `communication` rows shifted from `sw_dev`/`social` into `tech_lrn`, plus `2` low-conf `social_media` and `1` low-conf `uncertain_or_mixed` row.)*

---

## 7. Verdict (Candidate Decision)

**Yes — strong candidate to retain for the future `v2` feature spec (do NOT deploy alone on bootstrap data).**  
Removing raw `domain:` text while keeping `domain_category` and `url_path` produced a **genuine, across-the-board calibration improvement** (`LL -0.0822`, `Brier -0.0359`, `ECE -36.2%`, `high_conf_accuracy +10.0 pts`, silent errors `54 → 31`), while the `-0.96%` accuracy dip came strictly from `3` ultra-low-confidence (`~0.20`) samples that are already sent to `needs_review`.
