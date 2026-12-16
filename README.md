# Event Memory and Narrative Dynamics

Public computational release for *Event Memory and Narrative Dynamics: A Large Language Model Framework for Multidimensional State Spaces* by Joshua Sariñana. Version 1.1.0 accompanies manuscript version 2.

[GitHub source](https://github.com/joshua-sarinana/narrative-state-spaces/tree/v1.1.0) · [Zenodo version history](https://doi.org/10.5281/zenodo.23050871) · [Release notes](documentation/RELEASE_NOTES.md) · [Figure panels](documentation/FIGURE_PANELS.md)

Version 1.1.0 updates the figure renderers and fixes the data dictionary checksum for Git source archives. The frozen data, analysis methods, seeds, run settings, reference tables and numerical tolerances are unchanged from version 1.0.0. Start in a clean directory. Outputs created with earlier code have different run signatures.

## Start here

`data/event_level_analysis_input.csv` is the source table for the numerical workflow. It contains 256 event-states, 19 fields, five participants, 21 processing segments and 251 directed narrative adjacencies. Excerpt counts sum to 442. The scripts construct the representational spaces and memberships, then calculate transitions, successor profiles, statistical comparisons and figure panels.

The de-identified master table in `reference_outputs/master_regime_table_eventlevel_REFIT.csv` integrates the 19 input fields with Dim0–Dim12 coordinates, macro-cluster membership, narrative-order descriptors and all five retained basin assignments. It is a derived inspection and verification table. The pipeline rebuilds it from the source input and computed outputs.

## Run

Use Python 3.12 and the pinned dependencies in a dedicated environment. Run these commands from the extracted package directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/run_pipeline.py --list
python code/run_pipeline.py --workers 4 --group analysis
python code/verify_reproduction.py --group analysis
```

To run the complete workflow including the figures, use the following commands in the same environment.

```bash
python code/run_pipeline.py --workers 4
python code/verify_reproduction.py
```

The pipeline reuses completed stages only when their recorded output hashes and source configuration match.

For a short input and boundary check, run `python code/run_pipeline.py --through 01_boundaries --group analysis`, followed by `python code/verify_reproduction.py --completed-only --group analysis`. This is a partial check. The full workflow includes the basin screen, omission fits, 10,000-draw downstream analyses and 1,000,000-draw sequence analyses. Full execution can be lengthy.

## Files

| Location | Purpose |
| --- | --- |
| `data/` | Event-level source input and data dictionary |
| `code/` | Numerical methods, orchestration, master-table builder, verification and figure code |
| `provenance/` | Execution order, specified omission samples, MCA sign convention, master-table provenance and file integrity records |
| `reference_outputs/` | Two verification files: the integrated master table and expected numerical checks |
| `documentation/` | Annotation codebook, aggregation and field definitions, result-to-code map, verification guidance and consolidated extended results |
| `prompts/` | Model-independent constraints for prospective annotation |
| `licenses/` | Software and data/documentation license texts |

`outputs/` is created during execution. All intermediate analysis tables, perturbation diagnostics and figure products are written there. No saved output table is used to fill a computed result. The runner validates the code, input and configuration independently of the reference files; the verifier checks reference-file integrity when comparing results.

## Representation and sequence

The primary geometry is four-dimensional. Ten- and thirteen-dimensional geometries provide reference comparisons. The retained solutions are 4-D 10-Basin, 4-D 9-Basin, 4-D 6-Basin, 2-D 9-Basin and 2-D 8-Basin. The 2-D solutions are fitted in Dim0 × Dim3. The fitting space, distance geometry and displayed dimensions have separate roles.

Use `hippo_prev_global` and `hippo_next_global` to reconstruct narrative order. Sorting event identifiers is not an ordering rule. Links include 16 between-segment joins. Repeated feature profiles remain separate event-states and are kept indivisible during basin fitting.

## Scope and documentation

Original participant and event identifiers, narrative text, excerpts, specific-anchor text and private mappings are excluded. Neutral identifiers preserve joins across the released files. Numerical reproduction starts from frozen annotations. The codebook and prospective prompt constraints document the annotation system; they do not reproduce historical model conversations.

`documentation/RESULT_TO_CODE.md` maps manuscript results to their producers. `documentation/MASTER_TABLE.md` explains the integrated table. `documentation/EXTENDED_RESULTS.md` retains the 13 extended publication tables cited by the supplementary methods. `documentation/VERIFICATION.md` defines comparison coverage and distinguishes partial checks from full reproduction.

## Figure output

The final stage writes `outputs/figures/PANEL_MANIFEST.json` with the relative path, pixel dimensions and SHA-256 digest of each exported image. The 18 main images include separate upper and lower plots for Figure 5D. The 26 supplementary images include all six Figure S5 panels. The density key for Figure S2 is separate. Individual images have a 2,400-pixel long axis and 300 ppi metadata. Panel letters belong to the final page layout.

The plotting stage reads computed numerical outputs. It exports the B2-to-B1 calculation and full-precision and publication-rounded Table S4B data under `outputs/figures/plot_data/`. [The panel map](documentation/FIGURE_PANELS.md) distinguishes the complete-profile comparisons in Figure 5 from the two-dimensional displays in Figure S5.

## Citation and reuse

Choose the version-specific DOI for 1.1.0 from the Zenodo version history when citing this release. The [availability statement](AVAILABILITY_STATEMENTS.md) describes the scope of the public materials. The software uses the MIT License. Data and documentation use CC BY 4.0. See [LICENSE.md](LICENSE.md).
