# Integration design: spec sheets, derived quantities, checks, the psgw translation, simmgr's job graph, pathMgr

Status: design of 2026-11-30, amended on 2026-12-01 after the vertical slice (sections 3 to 5)
and with the user's rulings D-0032 to D-0038 (section 11). Written for the coordinator and the
workers who implement it. Sections marked **[contract]** are interfaces that parallel tasks are
built against; change them only through the coordinator. Section 11 lists the decisions that
are the user's: those ruled, and those still open with the default in use and what changes
under each answer.

Inputs: `docs/integration/psgw_v2_inventory.md` (this repository; cited as "the psgw inventory",
with its IDs `S<n>`, `A<n>`, `I<n>`, `R<n>`, `G<n>`, `V<n>`, `Q<n>`, `C<n>`), simmgr branch `v2`
`docs/inventory_2026-11.md`, pathMgr branch `integration` `docs/inventory_2026-11.md`,
`docs/architecture/beta_design.md`, `validation/`, the psgw document
`relative_covariance.tex` (branch `restructure`), and the thesisMgr decision ledger (cited as
`D-00nn`).

Short names: **psgw** = popstatgenwriteups (theory), **psgs** = popstatgensim (simulation),
**simmgr** (running many simulations), **pathMgr** (path analysis).

## Parts

This document is split into one file per part (content unchanged; section numbers, cited as "section 4.3" and so on, are the same). Each file is in `docs/architecture/integration_design/`.

| Part | File | Lines |
|---|---|---|
| 0. The design in one page | [`00_design_in_one_page.md`](integration_design/00_design_in_one_page.md) | 41 |
| 1. Where shared infrastructure lives **[contract]** | [`01_shared_infrastructure.md`](integration_design/01_shared_infrastructure.md) | 117 |
| 2. The spec sheet **[contract]** | [`02_spec_sheet.md`](integration_design/02_spec_sheet.md) | 201 |
| 3. The derived-quantity API **[contract]** | [`03_derived_quantity_api.md`](integration_design/03_derived_quantity_api.md) | 241 |
| 4. The assumption- and approximation-checking API **[contract]** | [`04_checks_api.md`](integration_design/04_checks_api.md) | 544 |
| 5. The psgw translation format **[contract]** | [`05_psgw_translation.md`](integration_design/05_psgw_translation.md) | 668 |
| 6. simmgr's job graph **[contract]** | [`06_simmgr_job_graph.md`](integration_design/06_simmgr_job_graph.md) | 194 |
| 7. The pathMgr adapter and its limits | [`07_pathmgr_adapter.md`](integration_design/07_pathmgr_adapter.md) | 118 |
| 8. The verification report | [`08_verification_report.md`](integration_design/08_verification_report.md) | 35 |
| 9. From the psgw inventory to a plan | [`09_inventory_to_plan.md`](integration_design/09_inventory_to_plan.md) | 48 |
| 10. Task breakdown | [`10_task_breakdown.md`](integration_design/10_task_breakdown.md) | 76 |
| 11. Decisions that are the user's | [`11_user_decisions.md`](integration_design/11_user_decisions.md) | 41 |
| 12. What this document does not settle | [`12_not_settled.md`](integration_design/12_not_settled.md) | 10 |
