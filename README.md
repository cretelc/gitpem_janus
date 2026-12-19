# GIT PEM

GIT PEM is a reduced-order, analytical ion optics model for gridded ion thrusters. It predicts accelerator and screen grid erosion and the electron backstreaming limit (Vebs) over a mission profile, and it propagates input uncertainty through the model with Monte Carlo or Sobol analysis. It works with a single-species propellant or a binary mixture (for example Xe/Kr or N2/O2), as long as the species properties are in the library.

## Quick start

You need Python 3.10 or newer.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python examples\run_example.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/run_example.py
```

The example takes a few seconds. It runs the bundled study `configs/studies/nstar_elt.json` (the NSTAR Extended Life Test throttle sequence in VF1) twice, once nominally and once as a 100-sample Monte Carlo. It prints the final values and the 5/50/95% spread, and writes CSV files and figures to `examples/results/`:

| Folder | Contents |
|---|---|
| `examples/results/nominal/` | `results.csv` (one row per time step) and `nominal_history.png` |
| `examples/results/monte_carlo/` | `samples.csv` (the drawn inputs), `outputs.csv` (final values per sample), `MC_output_*.csv` (every sample's time history), `mc_outputs.png` (histograms) and `mc_histories.png` (median and 5-95% band over time, with the nominal run) |

Options: `--samples 500` for more samples, `--workers 4` to run samples in parallel, `--show` to open the figures, and `--study path/to/your_study.json` to run the same two steps on your own study (its results go to `results/<study name>/`).

## Run modes

Every study can run in three modes. The study file's `run.mode` sets the default, and you can switch modes on the command line without editing the file:

```bash
python run_gitpem.py configs/studies/nstar_elt.json                                   # mode from the file (nominal here)
python run_gitpem.py configs/studies/nstar_elt.json --mode nominal
python run_gitpem.py configs/studies/nstar_elt.json --mode monte_carlo --samples 500
python run_gitpem.py configs/studies/nstar_elt.json --mode sobol --samples 256        # samples = Sobol base samples
```

| Mode | What it does | Needs |
|---|---|---|
| `nominal` (or `single`) | One run with every input at its nominal value | thruster, facility, calibration |
| `monte_carlo` (or `mc`) | A nominal run plus `samples` runs with inputs drawn from the uncertainty file | also an uncertainty file, `samples`, `seed`, `outputs` |
| `sobol` | Saltelli sampling and first, second and total-order Sobol indices | also an uncertainty file, `base_samples`, `seed`, `outputs` |

Other options: `--output DIR` (output folder), `--seed N`, `--workers N` (parallel processes; results do not depend on it), `--save-histories` (save every Monte Carlo sample's time history). These change the run only, never the study file. Each output folder gets `inputs/` (copies of every input file) and `run_settings.json` (the run settings actually used, overrides included).

From Python:

```python
from gitpem import run_study

run_study("configs/studies/nstar_elt.json", mode="nominal", output_dir="results/my_nominal")
run_study("configs/studies/nstar_elt.json", mode="monte_carlo", samples=200, output_dir="results/my_mc")
```

`run_study` returns the output folder. Run it from the repository root, or add the root to `sys.path` as `examples/run_example.py` does.

## Build your own configuration

A run is defined by up to five JSON files. The **study file** is the one you run; it names the other four:

```
study.json ──> thruster file      (grid geometry, materials, throttle table)
           ──> facility file      (vacuum facility, or space)
           ──> calibration file   (model closures and calibration factors)
           ──> uncertainty file   (only for monte_carlo and sobol)
```

Paths in the study file are relative to the study file itself. The easiest way to start is to copy a file that already exists and change it. The steps below build a new study from the outside in.

**Every value is set in exactly one place, and the code has no hidden defaults.** A missing value stops the run with a message that names it, and so does a misspelled key or a value set in two files. So if your file is wrong, the error tells you what to fix.

### Step 1. Thruster file (`configs/thrusters/MyThruster.json`)

The grid geometry and the operating points. Start from `configs/thrusters/NSTAR.json`. Lengths are in mm except `thruster_major_radius` (m). The `units` block is only a note for readers.

```json
{
  "name": "MyThruster",
  "description": "What this thruster is and where the numbers come from.",

  "thruster_major_radius": 0.15,
  "num_apertures": 13000,
  "aperture_spacing": 2.24,
  "grid_separation": 0.34,
  "screen_material": "Molybdenum",
  "screen_radius": 0.955,
  "screen_thickness": 0.38,
  "screen_ion_transparency": 0.85,
  "accel_material": "Molybdenum",
  "upstream_accel_radius": 0.57,
  "downstream_accel_radius": 0.57,
  "accel_thickness": 0.51,

  "plume_potential": 15,
  "plume_Te": 1.8,
  "divergence": 20,
  "discharge_Ti": 0.025,

  "throttles": {
    "TH15": {"beam_current": 1.76, "beamlet_current": 0.00027, "beam_voltage": 1100, "accel_voltage": -180,
             "cex_collision_energy": 960, "discharge_potential": 25, "near_plume_electron_density": 5e17,
             "discharge_ion_density": 4.5e17, "discharge_neutral_density": 2.05e18, "discharge_Te": 5.0,
             "double_single": 0.131}
  }
}
```

* The first block (grid keys) is required and is the same at every throttle. Materials are `Molybdenum`, `Graphite`, `Titanium`, `Copper` or `Alumina`.
* `throttles` holds one entry per operating point. The name (`TH15`) is what the study's `mission` refers to. You can use any name.
* Plasma values that are the same at every throttle (here `plume_potential`, `plume_Te`, `divergence`, `discharge_Ti`) can sit at the top level. A value inside a throttle entry overrides the top-level one for that throttle.
* Every throttle needs all of the throttle-level plasma and electrical keys in the [key reference](#key-reference), from this file or the calibration file. `beamlet_current: null` uses the Bohm current, and `cex_collision_energy: null` uses 0.75 (Vb - Va).

### Step 2. Facility file (`configs/facilities/MyFacility.json`)

```json
{
  "name": "MyFacility",
  "facility_density": 3e16,
  "wall_distance": 8,
  "target_material": "Graphite",
  "deposit_material_yield": 0.99
}
```

`facility_density` is the background neutral density (m-3), and `wall_distance` is the distance from the thruster to the beam target (m). For flight, use `configs/facilities/Space.json`, which sets `wall_distance` to `null` (no walls, no backsputtered material).

### Step 3. Calibration file (`configs/calibrations/MyThruster_mycal.json`)

The model closures and calibration factors. Copy an existing set for the same thruster (for example `NSTAR_default.json`) and change the values you have calibrated.

```json
{
  "name": "mycal",
  "thruster": "MyThruster",
  "status": "provisional",
  "description": "What this calibration was fitted to.",
  "all": {
    "eta_b1": 0.5, "theta_compound": 0.0,
    "w": 0.5, "Rebs": 0.001, "chem_Ec": 500,
    "neutral_gas_temperature": 573.0, "neutral_clausing_factor": 0.5,
    "near_plume_length": 100.0, "sputter_yield_multiplier": 1.0,
    "alpha_cex_ig": 0.886, "alpha_cex_np": 0.0468,
    "kappa_cex_ig": null, "kappa_cex_np": 1.0,
    "alpha_ebs_sp": 0.5, "alpha_ebs_dv": 0.73, "alpha_chem_th": 1.0,
    "alpha_sym_single": 1.0, "alpha_asym_single": 1.0,
    "alpha_sym_double": 1.0, "alpha_asym_double": 1.0
  },
  "TH15": {"alpha_I_beam": 0.606}
}
```

* `all` applies to every throttle. A block named after a throttle (`TH15`) applies to that throttle only and overrides `all`.
* `eta_b1` and `theta_compound` are grid properties and must be in `all`.
* `name`, `thruster`, `status`, `description`, `source` and `revision_history` are records only.
* A throttle-level value can live in the thruster file or the calibration file, never both. If you move one, delete it from the other.

### Step 4. Uncertainty file (`configs/uncertainty/mystudy.json`), Monte Carlo and Sobol only

List the inputs to vary. Each distribution is centered on the nominal value from the other files, so you give only a width.

```json
{
  "parameters": {
    "eta_b1": {"distribution": "uniform", "width_percent": 23.3},
    "cex_collision_energy": {"distribution": "uniform", "width_percent": 25},
    "TH15:alpha_cex_ig": {"distribution": "normal", "width_percent": 12.3},
    "grid_separation": {"distribution": "normal", "width": 0.073}
  }
}
```

* `width_percent` is a percent of the nominal value; `width` is in the parameter's own units. For `uniform` the width is the half-width; for `normal` and `lognormal` it is the standard deviation. Sobol supports `uniform` and `normal`.
* A name is any key from the thruster, facility or calibration file, plus `accel_radius` (both accelerator radii together). Prefix a throttle-level key with a throttle name (`TH15:`) to vary it at that throttle only.
* `<output>/uncertainty_resolved.json` shows the exact distributions that were sampled. Check it after your first run.

### Step 5. Study file (`configs/studies/my_study.json`)

The file you run. Save it in `configs/studies/` next to the other studies (copy `configs/studies/nstar_elt.json`) and edit it. Paths are relative to the study file, so from `configs/studies/` the thruster file is `../thrusters/...`:

```json
{
  "description": "MyThruster, 10 khr at TH15 in MyFacility.",
  "thruster": "../thrusters/MyThruster.json",
  "facility": "../facilities/MyFacility.json",
  "calibration": "../calibrations/MyThruster_mycal.json",
  "uncertainty": "../uncertainty/mystudy.json",
  "run": {
    "mode": "nominal",
    "dt_khr": 0.1,
    "samples": 200,
    "seed": 42,
    "workers": 1,
    "outputs": ["Vebs", "accel_mass_loss", "accel_thickness"],
    "save_histories": true,
    "output_dir": "results/my_study"
  },
  "propellant": {"composition": {"Xe": 1.0}, "ionization_fractions": {"Xe": 0.1}},
  "mission": [{"throttle": "TH15", "duration_khr": 10.0}]
}
```

| Key | Meaning |
|---|---|
| `thruster`, `facility`, `calibration`, `uncertainty` | Paths to the files above, relative to this study file. `uncertainty` can be left out for nominal-only studies |
| `run.mode` | `nominal`, `monte_carlo` or `sobol` (can be overridden with `--mode`) |
| `run.dt_khr` | Time step in khr. Every segment duration should be a whole multiple of it |
| `run.samples` | Monte Carlo sample count (`base_samples` and `second_order` for Sobol) |
| `run.seed` | Random seed; the same seed gives the same samples |
| `run.workers` | Parallel processes |
| `run.outputs` | Final-value outputs to summarize and analyze. Any column of `results.csv` works, for example `Vebs`, `accel_mass_loss` (mg), `screen_mass_loss` (mg), `accel_thickness` (mm), `screen_thickness` (mm), `downstream_accel_radius` (mm) |
| `run.save_histories` | Monte Carlo only: also save every sample's full time history |
| `run.output_dir` | Output folder, relative to the folder you run from |
| `propellant.composition` | One or two species with fractions summing to 1: Xe, Kr, Ar, I, N, O, H, N2, O2, H2 |
| `propellant.ionization_fractions` | One value per species |
| `mission` | The throttle sequence in order; each segment gives a throttle name from the thruster file and a duration in khr |

A multi-throttle mission just lists more segments, each naming a throttle defined in the thruster file, for example `[{"throttle": "TH15", "duration_khr": 2.0}, {"throttle": "TH8", "duration_khr": 4.5}]`.

### Step 6. Run and check

```bash
python run_gitpem.py configs/studies/my_study.json --mode nominal                     # check the nominal result first
python analysis/plot_results.py results/my_study                      # plot it
python run_gitpem.py configs/studies/my_study.json --mode monte_carlo --samples 200   # then add uncertainty
python analysis/plot_monte_carlo.py results/my_study
```

Or run both steps, with plots, through the example script: `python examples/run_example.py --study configs/studies/my_study.json`.

Common errors:

| Message | Fix |
|---|---|
| `Throttle TH15 is missing [...]` | Add the listed keys to the throttle entry, the thruster top level, or the calibration file |
| `'x' for TH15 is set in both the thruster file and the calibration file` | Delete it from one of the two |
| `Unknown key 'x' in ...` or `Unknown keys in thruster file` | A misspelled key; compare with the key reference |
| `Calibration blocks [...] are not throttles in the thruster file` | A calibration throttle block name doesn't match a throttle name |
| `run.mode 'monte_carlo' needs an "uncertainty" file in the study` | Add an `uncertainty` path to the study |

## Configuration reference

A run is defined by five kinds of JSON files:

| File | Holds |
|---|---|
| `configs/thrusters/*.json` | Grid geometry, grid materials, and the throttle table (plasma conditions at each throttle level) |
| `configs/facilities/*.json` | The vacuum facility. `Space.json` sets `wall_distance` to `null` (no walls) |
| `configs/calibrations/*.json` | One calibration set: model closures (`all`) and per-throttle calibration factors |
| `configs/uncertainty/*.json` | The uncertainty profile: a distribution and width for each uncertain input |
| `configs/failure/*.json` | Failure criteria and mission profiles for lifetime Sobol studies (optional) |
| `configs/studies/*.json` | The run settings, propellant and mission profile. It names the thruster, facility, calibration and uncertainty files to use |

**Every value is set in exactly one place.** The code has no hidden defaults: a missing value stops the run with a message naming it. A throttle-level value (for example `plume_potential`, `cex_collision_energy` or `alpha_I_beam`) lives in either the thruster file or the calibration file, never both. Within a file it can be set once for every throttle and overridden for one throttle:

- in the thruster file, a value in the `throttles` table overrides the same value at the top level of the file
- in the calibration file, a throttle block (for example `TL37`) overrides the `all` block

If the same value appears in both the thruster file and the calibration file, the run stops and names both files.

### Study file

```json
{
  "thruster": "../thrusters/NSTAR.json",
  "facility": "../facilities/VF1.json",
  "calibration": "../calibrations/NSTAR_default.json",
  "uncertainty": "../uncertainty/nstar_elt.json",
  "run": {
    "mode": "monte_carlo",
    "dt_khr": 0.1,
    "samples": 1000,
    "seed": 42,
    "workers": 1,
    "outputs": ["Vebs", "accel_mass_loss", "screen_thickness"],
    "save_histories": false,
    "output_dir": "results/nstar_elt"
  },
  "propellant": {"composition": {"Xe": 1.0}, "ionization_fractions": {"Xe": 0.1}},
  "mission": [{"throttle": "TH15", "duration_khr": 8.2}]
}
```

* `run.mode` is `nominal` (one run at nominal values; `single` means the same), `monte_carlo`, or `sobol`. The `--mode` option or `run_study(mode=...)` overrides it. Sobol uses `base_samples` and `second_order` in place of `samples`.
* `workers` greater than 1 runs samples in parallel processes. Results do not depend on the number of workers.
* `mission` is the throttle sequence in order, with each segment's duration in khr.
* `propellant.composition` takes one or two species from the library: Xe, Kr, Ar, I, N, O, H, N2, O2, H2. Fractions must sum to 1. `compound_options` (for example `{"molybdenum": "MoO3"}`) and `volatile_options` (for example `{"O-C": "CO2"}`) switch on the compound-surface and volatile sputtering models.

### Calibration file

```json
{
  "name": "nstar_default",
  "status": "calibrated",
  "description": "...",
  "all": {"eta_b1": 0.65, "w": 0.5, "Rebs": 0.001, "alpha_chem_th": 1.0},
  "TH15": {"alpha_I_beam": 0.6057, "alpha_cex_ig": 0.5125, "kappa_cex_ig": 0.9561,
           "alpha_cex_np": 0.0540, "kappa_cex_np": 0.9567, "alpha_ebs_sp": 0.5, "alpha_ebs_dv": 0.712}
}
```

`name`, `thruster`, `status`, `description`, `source` and `revision_history` are records only. `all` applies to every throttle, and a block named after a throttle applies to that throttle only. `configs/calibrations` contains the active NSTAR default calibration in `NSTAR_default.json`.

### Failure criteria

Failure criteria can be configured per thruster in configs/failure/. Monte Carlo histories can be checked with analysis/failure_probability.py. The bundled NSTAR ELT example does not enable failure criteria.

### Uncertainty file

```json
{
  "parameters": {
    "eta_b1": {"distribution": "uniform", "width_percent": 23.3},
    "TH15:alpha_cex_ig": {"distribution": "normal", "width_percent": 12.3},
    "grid_separation": {"distribution": "normal", "width": 0.073}
  }
}
```

Each distribution is centered on the nominal value from the configuration, so a nominal value is never written twice. `width_percent` is a percent of the nominal value, and `width` is in the parameter's own units. For a uniform distribution the width is the half-width, and for a normal or lognormal distribution it is the standard deviation. Sobol analysis supports uniform and normal distributions.

The name is any key from the thruster, facility or calibration, plus `accel_radius` (both accelerator radii together). Grid and facility values are drawn once per run. A throttle-level value gets one independent draw per throttle level, centered on that throttle's nominal value. Every mission segment at that throttle uses the same draw, so a throttle that returns later in the mission (a throttle level that returns later in the NSTAR ELT) is not drawn again. For example, `cex_collision_energy` with `width_percent: 25` gives TH0 600 ± 150 eV and TH15 960 ± 240 eV. Prefix the key with a throttle name, such as `TH15:`, to vary it only at that throttle. In `samples.csv` and the Sobol results, these draws are named `key[throttle]`, for example `cex_collision_energy[TH15]`.

### Key reference

| Key | Where | Units | Meaning |
|---|---|---|---|
| `thruster_major_radius` | thruster | m | thruster major radius |
| `num_apertures` | thruster | | number of aperture pairs |
| `aperture_spacing` | thruster | mm | aperture center-to-center spacing |
| `grid_separation` | thruster | mm | cold grid gap |
| `screen_material`, `accel_material` | thruster | | Molybdenum, Graphite, Titanium, Copper, Alumina |
| `screen_radius`, `screen_thickness` | thruster | mm | screen aperture radius and grid thickness |
| `screen_ion_transparency` | thruster | | fraction of presheath ions passing the screen |
| `upstream_accel_radius`, `downstream_accel_radius`, `accel_thickness` | thruster | mm | accelerator aperture and grid thickness |
| `beam_current`, `beamlet_current` | throttle | A | total beam and nominal beamlet current. A `null` beamlet current uses the Bohm current |
| `beam_voltage`, `accel_voltage` | throttle | V | total and accelerator grid voltage |
| `double_single` | throttle | | doubles-to-singles current ratio |
| `cex_collision_energy` | throttle | eV | CEX collision energy. `null` uses 0.75 (Vb - Va) |
| `discharge_potential`, `discharge_Te`, `discharge_Ti` | throttle | V, eV, eV | discharge plasma |
| `discharge_ion_density`, `discharge_neutral_density` | throttle | m-3 | discharge plasma |
| `plume_potential`, `plume_Te`, `near_plume_electron_density` | throttle | V, eV, m-3 | near-plume plasma |
| `divergence` | throttle | deg | plume divergence half-angle |
| `near_plume_length` | throttle | mm | near-plume CEX generation length |
| `facility_density` | facility | m-3 | background neutral density |
| `wall_distance` | facility | m | thruster to beam target. `null` means space |
| `target_material`, `deposit_material_yield` | facility | | beam target material and removal yield of deposited target atoms |
| `eta_b1`, `theta_compound` | calibration `all` | | barrel recession split and compound surface fraction (grid properties, not per throttle) |
| `w` | throttle | | upstream radius weight in the average accelerator radius |
| `Rebs` | throttle | | electron backstreaming ratio limit |
| `chem_Ec`, `alpha_chem_th` | throttle | eV, | volatile sputtering closure |
| `neutral_gas_temperature`, `neutral_clausing_factor` | throttle | K, | discharge neutral leakage through the accelerator aperture |
| `sputter_yield_multiplier` | throttle | | model-discrepancy factor on all yields |
| `alpha_cex_ig`, `alpha_cex_np` | throttle | | inter-grid and near-plume CEX collection factors |
| `kappa_cex_ig`, `kappa_cex_np` | throttle | | CEX routing between barrel and face. `kappa_cex_ig: null` routes near-plume ions by projected area |
| `alpha_ebs_sp`, `alpha_ebs_dv` | throttle | | saddle-point and space-charge corrections to Vebs |
| `alpha_I_beam` | throttle | | beam-target backflux correction |
| `alpha_sym_single`, `alpha_asym_single`, `alpha_sym_double`, `alpha_asym_double` | throttle | | CEX cross-section multipliers |

## Outputs

* `nominal` (`single`): `results.csv`, one row per time step.
* `monte_carlo`: `nominal_results.csv`, `samples.csv`, `outputs.csv` (final values of `run.outputs` with run status), `uncertainty_resolved.json` (the distributions actually sampled), `failures.csv` with failed-sample histories if any, and `MC_output_<quantity>.csv` time histories when `save_histories` is true.
* `sobol`: `samples.csv`, `outputs.csv`, `sobol_problem.json`, and first, second and total-order indices for each output. With checkpoints, `checkpoints\` holds `checkpoint_times_khr.csv`, and for each checkpoint output `<output>_values.csv` (samples by times) and `<output>_sobol_indices.csv` (first-order and total indices for every parameter at every time).

A run that reaches a physical limit (grid thickness depleted, or the accelerator aperture reaching the cell boundary) stops, records the reason and time, and pads the remaining time steps so every sample shares one time grid.

## Analysis and plotting

Scripts in `analysis/` read the run outputs and save figures next to them:

```powershell
python analysis\plot_results.py examples\results\nominal
python analysis\plot_monte_carlo.py examples\results\monte_carlo
python analysis\plot_sputter_yields.py --species Xe Kr --targets Molybdenum Graphite
```

`plot_style.py` holds the shared figure style.

## Code layout

| Module | Contents |
|---|---|
| `gitpem/thruster.py` | Classes for grids, optics, plume, discharge, throttle, thruster and facility, plus the material library |
| `gitpem/propellant.py` | Species library and propellant mixtures |
| `gitpem/presheath.py` | Two-species presheath velocities [Baalrud 2015] |
| `gitpem/charge_exchange.py` | Resonant and non-resonant CEX cross sections |
| `gitpem/sputtering.py` | Eckstein yields, fit registry, compound and volatile yields |
| `gitpem/erosion.py` | Beamlet current, CEX generation, grid sputtering and recession, beam-target backflux |
| `gitpem/backstreaming.py` | Beamlet radius and electron backstreaming limit [Williams 2003] |
| `gitpem/simulation.py` | Time loop over the mission |
| `gitpem/runner.py` | `run_study()`: runs a study in nominal, Monte Carlo or Sobol mode and writes the outputs |
| `gitpem/config.py` | Builds a simulation from the configuration files |
| `gitpem/failure.py` | Failure criteria, the first-failure monitor and first-passage failure times |
| `gitpem/uncertainty.py` | Monte Carlo and Sobol analyses |

Molecular projectiles use the independent-atom approximation Y_molecule(E) = n Y_atom(E/n). This keeps the atom count and energy split, but it does not model correlated impacts or molecular bonding effects.
