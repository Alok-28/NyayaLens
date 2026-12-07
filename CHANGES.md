# Changes from AndhaKaanun

NyayaLens is a fork of [AndhaKaanun](https://github.com/ayushcody/andhakaanun) (MIT). This file lists what changed.

## New features

- **BNS-first law dataset.** `laws.json` was rebuilt around the Bharatiya Nyaya Sanhita, 2023 and grew from 15 to 43 sections. Each entry records the IPC section it replaced, what changed and whether it is in force. New coverage includes snatching, extortion, stalking, cheating by personation, IT Act 66C, 66D, 66E and 67, MV Act 134 and 161, and DV Act 12 and 31.
- **IPC ↔ BNS table and converter.** About 100 sections are in `ipc_bns_map.json`, served by `GET /convert`, `GET /law-map` and `GET /laws`, with a searchable `/convert` page in the web app.
- **Incident date and the applicable code.** The new `incident_date` field means incidents before 1 July 2024 are analysed under the IPC (BNS s.358). This is shown as a banner and as "applies as IPC …" on each section.
- **Old IPC references translated.** "IPC 420" in a narrative is detected, shown as "IPC 420 → BNS 318(4)", and that section is always retrieved.
- **Citation correction.** The hallucination guard now normalises citations ("Section 125(b) BNS", "IPC 338") and corrects them to the retrieved BNS section instead of discarding them. Duplicate citations are merged.
- **Verified section facts.** Every cited section carries its punishment, bailability and cognizability from the dataset, shown as facts on each card.
- **Rate limiting.** `RATE_LIMIT_PER_HOUR` is now enforced: Redis-backed with an in-memory fallback, returning 429 with `Retry-After`.
- **Redesign and rebrand.** New name, a teal palette, shared navigation and a third example ("Old IPC case").

## Fixes

- IT Act 66A, struck down in *Shreya Singhal v. Union of India* (2015), was removed from the citable set.
- A fallback entry keyed `"_337"` and IPC 338's empty `act` field are gone, because the fallback now reads `laws.json` and no longer keeps its own copy.
- Motor Vehicles Act 184 and 185 penalties are updated to the 2019 amendment.
- Keyword matching uses whole words ("rape" no longer matches "grape"; "attack" no longer matches unrelated words).
- Death-only sections (BNS 103, 105, 106, 80) are no longer suggested unless the narrative mentions a death.
- Keyword-fallback scores now reflect match strength instead of a flat 0.50.
- The cache key includes the incident date, which can change the applicable code.
- BNS 106(2) (hit and run) is marked as not in force.

## Tests

30 new tests (54 in total) cover the dataset, citation parsing, conversion, detection, validation, the incident-date switch, the lookup endpoints and rate limiting.
