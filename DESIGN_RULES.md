# Design rules for this revision-cleanup branch

This documents the standard applied when preparing `foraging-neural-dynamics`
for Nature's code/software submission checklist, and the reasoning behind
specific fixes made along the way. Written up front and followed commit by
commit so the history is easy to review.

## 1. Every derived path has exactly one place it's built

Previously, `scripts/02_merge_lfads_output.py` (which writes the merged
analysis dataset) and `scripts/utils/analysis_utils.py::load_dataset()`
(which reads it back for scripts 03/04/05) each independently reconstructed
the merged-dataset filename from `experiment_name`/`run_date`/`run_idx`, and
had drifted apart: the writer produced `{experiment_name}_full_merged_output.pkl`,
which the reader's primary lookup never actually matched, and which no file
on disk — internal lab data or the public Dropbox demo artifact — has ever
used. On a genuinely fresh run (exactly what a reviewer attempts), the writer
would produce a file the reader could never find.

Fix: `configs/paths.py` is now the single place every derived path (NWB file,
intermediate datasets, LFADS run directory, merged output) gets built, as a
function of an explicit `config` dict. Every script that writes or reads one
of these paths calls the same function. This class of bug is now structurally
harder to reintroduce — if the convention needs to change, it changes once.

`configs/paths.py::resolve_merged_dataset_path()` also tolerates a
`run_date`/`run_idx` typo or omission: if the exact expected file isn't
found, it globs for files matching the derived rat name, and if there's
exactly one candidate, uses it with a logged warning rather than failing.
This matters concretely for the README's own Quick Start instructions, which
tell a reviewer to set `experiment_name` but not `run_date`/`run_idx` — this
fallback is what makes those instructions actually work as written.

Verified end-to-end against the real public Dropbox demo artifact (not just
against files already on the internal lab share): `configs/config.py`'s
shipped placeholder values, with only `BASE_DIR` edited, successfully load
the demo dataset via `load_dataset()`. Along the way, we discovered the
internal lab share's own copy of `wilbur_210408_0_full_merged_output.pkl`
(`/snel/share/share/data/xulu_mpfc/merged_datasets/`) is truncated (4.28 GB
vs. the correct 9.1 GB in the Dropbox zip) — that's a pre-existing storage
issue unrelated to this refactor, flagged separately since it would break a
local demo run against that specific file.

## 2. Reproducibility of figures

No `PCA(...)` call in scripts 03/04/05 previously set `random_state`, so
sklearn could silently fall back to randomized SVD and produce run-to-run
sign/ordering differences in PCs. All PCA calls now pin `random_state=0`.

`environment.yml` pins exact dependency versions (validated against the
`foraging` conda env on the lab's own machines) alongside the existing
`requirements.txt`, which only specifies loose lower bounds.

## 3. Functions live in `scripts/utils/`, calling code lives in `scripts/`

This repo already had the right pattern for scripts 00-02 (pure calling code)
and `scripts/utils/analysis_utils.py` / `data_proc_utils.py` (pure function
libraries) — scripts 03/04/05 hadn't been brought into that pattern yet, and
mixed function definitions with the code that calls them. This pass extends
the existing convention rather than introducing a new one:

- `scripts/utils/state_space_utils.py` — functions extracted from script 03.
- `scripts/utils/validation_utils.py` — functions extracted from script 04.
- `scripts/utils/nomad_utils.py` — functions extracted from script 05.

Each numbered script keeps its `# %%` cell-marker structure (this is the
lab's actual interactive workflow, documented in the README) but its body
becomes: import from the relevant utils module, set parameters, call
functions, make figures. No function/class definitions remain at module
level in 03/04/05 after this pass.

Script 03's `grab_data_for_PC_space` closed over ten module-level names
(`dataset`, `BIN_SIZE`, and six condition-tuple registries used for dispatch)
across roughly a dozen call sites. Rather than touch every call site to pass
those ten things explicitly each time, the extracted, fully-parameterized
function is bound once via `functools.partial(state_space_utils.grab_data_for_PC_space,
dataset=dataset, bin_size=BIN_SIZE, ...)` right where the old `def` used to
be, rebinding the name `grab_data_for_PC_space` in the calling script to that
partial. Every call site below is byte-for-byte unchanged from the original
script. The same "rebind the old name" approach is used for the pure
functions with no per-call-site variation (`get_cartesian_product`,
`cosine_angle`, `polar_angle_histogram_two_groups` are just assigned from
`state_space_utils.<name>`). `make_3d_plot`'s `color_map` parameter is the
one place call sites needed real edits: it was previously an implicit
default bound to a module-level global at def-time, which doesn't survive a
move to another module -- it's now a required keyword, and the 3 call sites
that relied on the implicit default now pass `color_map=color_map`
explicitly (confirmed, by reading the surrounding code, that this is exactly
the value they'd have received before, since `PLOT_ALL_TRIALS` is
unconditionally overridden to `False` earlier in the script's execution
path, making `cm` and `color_map` the same object at those call sites either
way).

**Important deviation from a naive "diff and dedupe" pass**: `CustomScaler`
and `grab_data_for_pc_space` (spelling/casing varies) appear independently in
03, 04, and 05. Only `CustomScaler`'s core standardization math is actually
identical across all three, so it's hoisted to one shared home
(`scripts/utils/analysis_utils.py`). `grab_data_for_pc_space` is genuinely
different in each file — different arity, different parameter order,
different closure surface (03 supports single-trial extraction and
condition-override; 04 doesn't; 05 takes `trial_info` as an explicit
parameter and closes over nothing). These were kept as three distinct,
explicitly parameterized functions rather than forced into one signature —
unifying them now, this late in the manuscript's life, would risk silently
changing which trials/windows feed into already-reported figures.

## 4. Verification, not "run it and eyeball the plot"

Two layers, for every extracted function:

1. **Synthetic-data equivalence tests.** For each function, the original
   inline implementation was reconstructed verbatim (same body, closures
   turned into local variables holding the same test fixtures) and run
   side-by-side against the extracted, parameterized version on the same
   synthetic inputs, comparing outputs via `np.allclose` (NaN-aware where
   relevant) or exact equality for non-numeric fields (condition labels,
   trial indices). `grab_data_for_PC_space` -- the highest-risk function,
   per both critic passes below -- was tested across all four dispatch
   branches (plain trial_id_before_switch, patch ID, action, reward),
   both single-trial and condition-averaged modes, `trial_info_override`,
   `trial_info_full`, and `reward_condition` filtering. `make_3d_plot`
   was tested across both plot styles and both color styles plus
   `skip_nan`/`skip_conditions`/`non_reward_begin_offset`.
2. **Real end-to-end runs.** After each script's extraction, the full script
   was run against real data in the `foraging` conda env. For 04 and 05,
   the regenerated figure PDFs were diffed against the previously committed
   ones -- identical or within 0-2 bytes (embedded generation timestamp) in
   every case. Script 03 has no committed figures to diff against (it's
   interactive-only, `save_fig` is never `True` in its own cells), so this
   step instead confirmed the full script runs top-to-bottom against real
   data without error or behavior change -- including reproducing the exact
   same pre-existing `FutureWarning`/`RuntimeWarning` noise the original
   code already produced (tuple-membership comparison, division by a
   zero-trial-count condition), confirming those lines moved verbatim
   rather than being quietly "improved" along the way.

A mismatch at either layer blocks the change -- this is a structural
refactor, not a re-analysis, so outputs must match, not just "look right."
(One real bug was actually caught this way: an early pass at script 03 left
`get_cartesian_product`'s call sites unprefixed after removing its inline
def, which the end-to-end run caught immediately as a `NameError` on the
very first cell that runs post-load.)

## 5. What's explicitly out of scope

- No LFADS model retraining — verification reuses existing lfads-torch
  outputs already on disk.
- No changes to `lfads_torch_configs/` beyond a docstring pass on
  `run_pbt_wilbur.py`.
- No changes to scientific/statistical logic. Anywhere consolidating
  duplicated code would require picking between two implementations that
  actually disagree, that's called out explicitly rather than silently
  resolved one way.
- `scripts/04_preprocessing_validation_xulu_changes.py` is technically
  superseded (predates the `configs/vis_config.py` registry the "real"
  04 script uses, and nothing imports it), but it was introduced in the
  appeal-round commit `ad836fe` under Xulu's name — moved to
  `scripts/archive/` with a note rather than deleted, for Xulu to confirm.
