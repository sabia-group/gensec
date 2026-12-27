# GenSec: notes for coding agents

GenSec generates random structures of molecules near fixed frames (mostly surfaces) and relaxes them with an ASE calculator. See `README.md` for installation and use, and `docs/source/*.rst` for each feature.

## Rules
- Do not push, create branches or open pull requests without the maintainer's explicit permission for that action.
- New features must be optional and off by default. With the feature off, a run must behave as before.
- Keep changes small. Do not reformat or rename things in passing.
- Do not commit run output (`db_*.db`, `good_luck.xyz`, `bad_luck.xyz`, `checked_parameters.json`). The databases already tracked in `tutorial/` and `tests/` are reference data: do not overwrite them.

## Tests
From the repository root:

```bash
python -m pytest -q tests                                          # main suite, about 15 seconds
python -m unittest discover -s ./tests -p single_molecule.py       # older tests, not collected by pytest
```

- Run both. The GitHub workflow runs only the second, so a green check there does not cover the `test_*.py` files.
- Needs `numpy ase scipy networkx timeout-decorator pytest`. Two tests are skipped without `mace-torch`, one without `featomic`.
- Tests marked `xfail` with "known bug" describe the correct behaviour of code that is still wrong; `python -m pytest -q tests -rx` lists them. When you fix one, remove its mark: the marks are strict, so the suite fails if you forget.
- `tests/conftest.py` has the shared input (`make_parameters`) and an empty run folder with a molecule, slab and calculator (`workdir`). Run every test that starts a run in it.
- `tests/clash.py` and `tests/single_molecule_run.py` are not tests.
- Quick real run: copy `examples/supercell_finder/` to a temporary folder, lower `success`, and run `python <repo>/gensec.py parameters_generate_supercell.json` there, with the repository on `PYTHONPATH`. Output is written to the current folder.

## How a run works
`gensec.py` reads the JSON file and calls `Protocol.run` in `gensec/protocols.py`:
1. `check_input.py` fills in defaults, validates, and writes `checked_parameters.json`.
2. **Generate:** sample a configuration, check clashes (`all_right`), find a unit cell and supercell if requested, filter duplicates, check forces if requested, store.
3. **Optional:** FPS selection, then the training pipeline.
4. **Search:** relax the rows of `db_generated_visual.db` into `db_relaxed.db`.

| File in `gensec/` | Content |
|---|---|
| `structure.py` | `Structure` (molecules, sampling, applying configurations), `Fixed_frame` |
| `modules.py` | geometry helpers and all clash checks |
| `unit_cell_finder.py`, `plane_groups.py`, `wall_relaxation.py`, `contact_sampling.py`, `supercell_finder.py` | layer cell, symmetry, layer height, matching to the substrate |
| `duplicates.py` | duplicate removal with MACE descriptors (needs `mace-torch`) |
| `relaxation.py`, `optimize.py`, `precon.py` | calculator loading, optimizers, preconditioners |
| `training.py`, `training_tools.py`, `fps_selection.py` | training of MACE models, FPS (needs `featomic`, `metatensor`, `skmatter`) |
| `coefficients.py` | data tables only (11,000 lines), do not read it whole |

The calculator is a user Python file that defines `calculator`, given by `supporting_files_folder` and `ase_parameters_file`.

## Adding an input option
1. Add the default and the validation to `check_input.py`. Newer blocks reject unknown keys; do the same.
2. Read on/off switches with `_is_active`: both `{"activate": true}` and plain `true` are accepted.
3. Add tests in `tests/test_<feature>.py`, including one for bad input, and a page or section in `docs/source/`.

## Traps
- `intramolecular_clashes` checks distances **between** molecules, and between a molecule and its periodic images. Clashes inside a molecule are found by `internal_clashes`, which compares bonds with the template.
- The clash checks use the cell of the entries in `structure.molecules`, not of `structure.atoms`. Set cell and `pbc` on both.
- `all_right` calls `intramolecular_clashes` only when there is more than one molecule.
- Some input keys are misspelled and must stay so: `list_of_tosrions`, `seperation_factor`.
- Runs restart from the databases in the current folder: `success` counts rows that are already there. Use an empty folder for a fresh run.
- `trials` counts failed attempts in a row, not in total.
- `plane_groups` needs `number_of_replicas: 1` and cannot be combined with `random_lattice`. Mirror and glide groups turn a chiral molecule into its enantiomer, so they are excluded for chiral molecules by default.
- Search changes the working directory to the `search` folder; paths to the calculator are taken from the starting folder.
