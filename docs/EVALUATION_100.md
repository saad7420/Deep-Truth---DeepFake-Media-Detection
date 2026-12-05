# Deep Truth: code evaluation for the 100% submission

## Remediation status (2026-12-04)

Every confirmed bug below has been fixed and has a regression test in `tests/`. On the original code the suite gives **28 failed / 24 passed**; after the fixes, **52 / 52 passed**, plus the 10 original tests, which are now bridged into the same run. A further 32 tests (`tests/test_report_tables.py`) automate the test tables of report Chapter 5, so the full suite is **94 tests, all passing**. Reproduce with `powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1`; add `-EndToEnd` to also run the models, and `-Known "type:path",...` to run media of known origin (report Functional Testing 4). The report chapters are in `docs/report_chapters_4-7_100.html`.

| # | Issue | Fix | Regression test |
|---|---|---|---|
| 1 | Delete left result rows | `PRAGMA foreign_keys=ON` in `get_db()`; orphans purged at start-up | `test_bug1_*` |
| 2 | Upload stored and served as HTML | extension taken from the signature (`safe_extension`); `nosniff` + sandbox CSP on `/uploads` and `/artifacts` | `test_bug2_*`, `test_nosniff_on_api_responses` |
| 3 | Short soundtrack truncated the video | video and audio windows sampled on their own durations; shared only when within 0.5 s | `test_bug3_*`, `test_matching_durations_share_one_timeline` |
| 4 | Audio failure discarded the video verdict | audio errors are recorded, not fatal; the pipeline skips AV instead of raising; the engine falls back to video-only and says so | `test_bug4_*`, `test_pipeline_skips_av_*`, `test_window_engine_falls_back_*` |
| 5 | Console bands 65/35 vs server 60/50 | console (`analysis.ts`, `schema.ts`, dashboard, analytics) and `analyser._status` all use 60/50 | `test_bug5_*`, `test_server_fallback_bands_*` |
| 6 | Cache poisoning via `source_url` | only URLs the server fetched itself are indexed | `test_bug6_*` |
| 7 | Average risk counted processing/failed cases | `AVG` over verdict statuses only | `test_bug7_*` |
| 8 | No title length limit | 1–200 characters (notes ≤ 5,000) on the form endpoint | `test_title_longer_than_200_is_refused` |
| – | 500 MB upload read whole into RAM | chunked read, 413 as soon as the limit is passed | `test_oversized_upload_is_refused_with_413` |
| – | Missing checkpoint → `KeyError` | preflight checks the full required set per modality and names what is missing | `test_missing_checkpoint_*`, `test_required_checkpoint_lists_*` |
| – | URL retry downloaded the file again | a retry reuses the file the case already holds | `test_url_retry_reuses_*` |
| – | Deleted case mid-analysis | checked before inference; `_store_success` returns False instead of raising | `test_job_for_deleted_case_*`, `test_store_success_on_deleted_case_*` |
| – | "Engine confidence 100%" | the UI and PDF show "checkpoint agreement k/n" (computed); `confidence_calibrated: false` is stored | `test_agreement_*`, `test_pdf_shows_agreement_*` |
| – | ESLint 7 errors, 3 warnings | state logic restructured (`useSyncExternalStore`, adjust-during-render); now 0/0 | `run_tests.ps1` step 3 |
| – | Extension never type-checked | dependencies installed; `tsc` passes; bundles rebuilt | `run_tests.ps1` steps 4–5 |

**Still open, by design or out of scope:**
- no authentication;
- `PATCH` can change a verdict (a test documents this);
- uploads stay on disk (SEC-1);
- 4 WavLM-Large + 6 ViViT models are reloaded per job (correctness was kept ahead of speed);
- each clip is sampled as at most 4 windows of 4 s.


Date: 2026-12-04. Reviewed against `Final Report 60%.pdf` and the code at commit `dad646f` (plus uncommitted changes).

## What was run

| Check | Result |
|---|---|
| `pytest preprocessors/test_srm_filters.py TEST/test_fitted_heads.py` | 10 passed (plus 6 subtests) |
| Client `tsc --noEmit` | passes, 0 type errors |
| Client `eslint app` | 7 errors and 3 warnings (mostly `react-hooks/set-state-in-effect` in `use-auth.ts` and `settings/page.tsx`) |
| API smoke test (temp DB, temp uploads folder, in-memory Redis) | ran; the bugs it found are below |
| Window sampler on synthetic clips | ran; found bug 3 |
| Read-only check of `server/forensics.db` | 16 orphaned `analysis_results` rows |
| Extension type-check | not run (`extension/source/node_modules` is not installed) |

## End-to-end model run (CPU, `Pipeline.analyze`, fresh cache)

| File | Time | Fused result | Per-checkpoint scores |
|---|---|---|---|
| `TEST/image.jpeg` | 45 s | 0.28, Likely authentic | 7 of 8 under 0.5; ffpp 0.72 |
| `TEST/audio.wav` | 105 s | **0.84, Highly likely manipulated** | **all 4 under 0.5** (max 0.23) |
| `TEST/video.mp4` (with audio) | 465 s | AV 0.47, Likely authentic (video 0.27, audio 0.22) | 4 face models 0.57–0.67, genvideo 0.05 |

All three ran without errors. The audio row is a problem for the report screen. Every checkpoint shown reads "authentic" (under 50%), yet the headline says "Highly likely manipulated". The head works on mean and peak *margins*, not on the probabilities displayed, so an examiner will see a verdict that contradicts every bar on the chart. Explain this on the page, or show the margin features instead. (The ground truth of these TEST files was not checked.)

## Bugs (confirmed by running code)

1. **Deleting a case leaves its analysis rows behind.** `get_db()` in `server/app/database.py` never turns on `PRAGMA foreign_keys`, so `ON DELETE CASCADE` does nothing in `delete_case` (`server/app/routers/cases.py:537`). In the test, 1 row was left after the delete. The real database already has 16 orphaned rows.
   *Fix:* run `PRAGMA foreign_keys=ON` inside `get_db()`, or delete from `analysis_results` explicitly before deleting the case.

2. **Uploaded files keep the extension the client sends, and are served from the API's origin.** `cases.py:317` takes the suffix from `file.filename`. An image uploaded as `x.html` was saved as `.html` and served back as `text/html` from `/uploads/`. A JPEG/HTML polyglot then becomes stored XSS on `localhost:8000`.
   *Fix:* choose the extension from the detected signature (as the worker already does with `_EXT_FOR_FORMAT`), and serve `/uploads` with `Content-Disposition: attachment` or `X-Content-Type-Options: nosniff`.

3. **A video with a short audio track is analysed only for the length of the audio.** `preprocessors/windows.py:99` uses `duration = min(audio, video)`. A 12 s video with 1 s of audio produced one window `[0.0]` instead of four, so the video models saw only the first 4 s. The audio window was 3 s of zero padding.
   *Fix:* compute video windows from the video duration and audio windows from the audio duration, or fall back to video-only fusion when the two differ a lot.

4. **When the audio branch fails, a video case is discarded instead of falling back to video-only.** `server/app/engines/windows.py:17` expects the `av` result whenever `has_audio` is true. If audio decoding or audio inference fails (empty track, missing WavLM checkpoint), there is no `av` result, so the engine returns a neutral result. The case then shows as **inconclusive** even though the video score was computed. It is not retried and not marked failed.
   *Fix:* use `run.inferences["video"]` when `"av"` is missing.

5. **The console colours and the server verdict use different bands.** The server (`fitted_heads.score_verdict`) uses: 60 or more = manipulated, 50–60 = weak evidence, under 50 = authentic. The console still uses 65/35 (`client/app/lib/analysis.ts:416`, `dashboard/page.tsx:376`, `analytics/page.tsx:121,191`). A 62% case is labelled "manipulated" but drawn in amber, and a 40% case is "authentic" but drawn amber. `analyser._status()` (65/35) is now used only as a fallback.

6. **Anyone can attach any verdict to any URL (cache poisoning).** `POST /cases` with `source_url=<any URL>` calls `cache.remember_url`. In the test, a "manipulated" verdict was attached to an unrelated news-photo URL, and `/api/cache/lookup` then returned it for that URL. The report already lists this as future work, but it is still open.

7. **Dashboard average risk includes processing and failed cases** (their risk is 0). `/api/stats` returned `avgRiskScore: 0.5` for one 1% case plus one processing case.

8. **No length limit on titles in the form.** A 5,000-character title was accepted. `Field(max_length=200)` sits on `CaseCreate`, which the form endpoint never uses.

## Weaknesses found by reading the code (not run)

- **A missing video checkpoint crashes the whole ensemble.** `inferencers/video.py:158` uses `checks[name]` for all six names. The preflight check only requires one adapter to exist, so one missing adapter raises `KeyError`, which is retried 3 times and then fails.
- **URL jobs download the file again on every retry.** `_ingest_url` runs on each attempt, and each run writes a new file to `uploads/` without deleting the old one.
- **A case deleted mid-analysis wastes all its retries.** `_store_success` inserts rows for a missing case, the foreign-key error is treated as transient, and full inference runs 3 times.
- **The upload is read fully into memory before the size check** (`await file.read()`), so the 500 MB limit does not protect RAM.
- **Confidence is always 1.0 for video, audio, audio-visual and image** (`video.py:181`, `wavlm_bank.py:204`, `pipeline.py:112`, `image.py:498`). Any "confidence" shown in the UI or PDF is meaningless now. The 1 − 2σ formula described in the report is no longer used.
- **Dead or stale code:** `ensemble.py` (`image_ensemble_decide` and `ensemble_decide`) is no longer used in production, but `diagnose_image.py` and `diagnose_video.py` still use it, so they print verdicts that differ from the server's. Also: `VideoInferencer._predict_one`, `inferencers/audio.py`, `table.py`, a stale docstring in `pipeline._default_modalities`, and hard-coded Desktop paths in `env.txt`.
- **Repository hygiene:** `server/forensics.db` is tracked in git despite `*.db` in `.gitignore` (it holds local test cases). `checkpoints/srm_checkpoints/metadata.json` has uncommitted changes, with val EER moving from 34.2% to 35.6%.
- **Performance and coverage:** every request reloads 4 × WavLM-Large and 6 × ViViT from disk (`keep_models_loaded=False`). Each clip is sampled as at most 4 windows of 4 s, so a 10-minute video is judged on about 16 s, not the "1–2 fps" in PER-3.

## Report vs code (update the report before the 100% submission)

- **The image algorithm changed.** Table 4.3 describes an AUC-weighted mean with max_alarm/blend rules. The code now uses an XGBoost head (`fitted_heads.image_score`).
- **Audio-visual fusion now exists** (Gaussian `av` head), so the "audio and video are not combined" limitation in Chapter 5 and 6.1 is out of date. The fusion pseudocode in Table 4.3 also no longer matches.
- **Audio is now 4 WavLM checkpoints plus a logistic head,** not the single ASVspoof model with threshold 0.00028.
- **The verdict bands changed** from 35/65 to 50/60/75.
- **Chapter 5 claims 53 automated checks** (33 unit, 16 functional, 4 integration), but only `test_srm_filters.py` and `TEST/test_fitted_heads.py` are in the repository. Add the test files, or examiners cannot reproduce the numbers.
- **Still open from the 60% report:** no authentication, the verdict can be edited through `PATCH`, uploads are stored on disk (SEC-1), the 5–15 s target is not met on CPU, and the system has not been load-tested.
