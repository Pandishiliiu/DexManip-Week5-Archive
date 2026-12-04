## Problem and change
Week 4 exposes five finger/peg magnitudes, but contact-object identity and explicit freshness were missing from R2 load eligibility. This change reuses its cache for right-hand/peg, left-hand/socket and peg/socket pairs, and feeds validity-aware, stage-gated normal-force overload into the existing support residual consumer. Missing metadata fails closed; a real fresh zero remains valid.

## Scope and dependencies
Base: latest main a8f84f1. Necessary R2 functions/options are selectively reused from play2perfect 255b36f, with attribution in DEPENDENCY_MAP.md; no replacement PPO. Both R1/R2 retain the same 18-feature residual Actor and frozen 140-feature base policy plus its existing SAPG columns. Base weights and normalization are hash-checked unchanged.

FR3 desktop is optional and remains an external dependency at ad6e09e (PR #5, itself based on chen/fr3-duo-wave-assets). Only a checked thin adapter/launcher is included, not the teammate's entire branch/assets. It reuses existing task phases and real USD/URDF bodies. No team PR is modified or merged.

## Physical evidence and consumption
- KUKA: registered frozen start, final-code replay completes insertion and withdrawal in 234 steps; 69 natural-source steps produce nonzero formal R2 overload cost. Actual ReferenceController consumes previous-step pair validity.
- FR3: all three filtered pairs establish real contact, including left distal-group/socket. Right/left finger pairs remain diagnostics, with no invented positive reward. Existing R2 function invocation is diagnostic only on FR3; a formal FR3 PPO Actor is unavailable.
- Force matrix semantics were checked in installed Isaac Lab: world-frame normal force resultants, not friction-inclusive wrench. Raw upstream FR3 friction/contact-point/COM-torque logs remain separate.
- T01–T16: 16/16 physical-chain evidence checks pass, including real two-environment asynchronous Env0 reset, missing/stale/NaN/recovery and late episodes. Injected 20N produces -1/-3 costs; invalid direction leaves -1/0. Injected and raw physical values are separately logged.

## Success, failure, encoding and overhead
[FR3 timeline](https://github.com/Hengos11/DexManip/blob/tu/week5-contact-pair-reward/reports/week5_contact/07_FIGURES/fr3_contact_timeline.png), [final KUKA success](https://github.com/Hengos11/DexManip/blob/tu/week5-contact-pair-reward/reports/week5_contact/07_FIGURES/kuka_success_verified_final_env0_episode1.png), [natural drop](https://github.com/Hengos11/DexManip/blob/tu/week5-contact-pair-reward/reports/week5_contact/07_FIGURES/kuka_frozen_final_env0_episode2.png). Full local MP4s are not committed. The recorded FR3 run stops at its existing controller envelope at 15.05s; the team's final success criterion is still undefined.

Three repeated rollouts use identical frozen-state hashes for paired mask vs normalized-continuous diagnostics, not closed-loop or equal-budget PPO ablations. Continuous force distinguishes load variation under the same binary mask; normalization saturation and noise/scale sensitivity are documented.

Same sensors, 1 environment, 120/60Hz, rendering/logging off, 20 warmup + 80 timed steps, three interleaved repeats: 13.41±1.23 → 9.38±1.31 env-steps/s (30.1% lower). This is substantial overhead and a follow-up optimization target; shared-host limits and raw values are retained.

## Validation and limitations
46 CPU/GPU/Mock/release regressions pass; `git diff --check` is run before submission. [Commands and provenance](https://github.com/Hengos11/DexManip/blob/tu/week5-contact-pair-reward/reports/week5_contact/09_SUBMISSION/RUN_COMMANDS.md), [one-page results](https://github.com/Hengos11/DexManip/blob/tu/week5-contact-pair-reward/reports/week5_contact/09_SUBMISSION/RESULTS_ONE_PAGE.md), [test matrix](https://github.com/Hengos11/DexManip/blob/tu/week5-contact-pair-reward/reports/week5_contact/04_TESTS/TEST_MATRIX.csv).

No FR3 PPO training, full 20-start residual checkpoint comparison, validated physical safety thresholds or hardware claim. Origin activation failed; Matplotlib PNG/SVG/PDF and CSV are supplied. Some early successful/failed trajectory evidence uses an earlier harness; core source SHA identity and final-code success rerun are recorded. Windows byte-hashed frozen metadata/URDFs are protected against CRLF conversion without changing their checksums or acceptance thresholds.
