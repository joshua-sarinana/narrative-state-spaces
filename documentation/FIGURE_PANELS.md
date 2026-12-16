# Figure panels for manuscript version 2

The last pipeline stage runs `code/figures/run_figures.py` and writes `outputs/figures/`. Its inputs are computed tables and permutation banks. The [main](Main_Figure_Legends.md) and [supplementary](Supplementary_Figure_Legends.md) legends follow the manuscript figure pages. Figure 1, the final arrangement of panels and the page lettering are manual.

| Panels | Content | Computational source |
| --- | --- | --- |
| 2A | Four macro-clusters projected onto Dim0 × Dim3 | `macro_transition/` |
| 2B | Endpoint-fixed expected and observed consecutive-event distances | `event_distance/participant_and_pooled_effects.csv` |
| 2C–D | Observed and exact expected displacement fields | Macro-transition links and `field_tests/flow_grid_Dim0_Dim3.csv` |
| 3A | 2,030 eligible configurations, 31 pilot candidates, eight assessments, five retained solutions and their occupancies | `assignments/results/`, selected summary and state diagnostics |
| 3B | Selected 4-D ten-basin solution | Event memberships, Dim0 × Dim3 and state diagnostics |
| 3C–D | Two similarity matrices and the 45-pair comparison | `feature_primary3/pairwise_basin_similarity.csv` and associated statistics |
| 4A–B | All 80 observed directed pairs, including self-transitions, in Dim0 × Dim3 and Dim0 × Dim1 × Dim3 | Event links, transition counts and centroids |
| 4C–E | Context-conditioned matrix similarities, social and physical routing | `conditioned_context/` and event links |
| 5A–B | Complete successor matrix at γ = 0.90 and the B2 row | `geometry_090/successor_matrix.csv` and empirical transition probabilities |
| 5C | Five basin solutions by three centroid geometries | Successor comparisons and `cross_solution/partial_conjunction/` |
| 5D | Separate upper ten-basin and lower six-basin plots with 45 and 15 pairs | `geometry_090/pairs_D4_full_profile.csv` |
| S1A–D | Parallel analysis, fidelity, inertia and participant omissions | MCA tables |
| S2A–H | Four source contexts and four source anchors | 251 observed source transitions, including 14 virtual/digital and 15 dynamic-landmark transitions |
| S3A–B | Geometric tradeoffs and basin-mean silhouette | Assignment screen and state diagnostics |
| S4A–B | All 11 active MCA variables, first 4-D ten-basin, then 2-D nine-basin | `feature_all11/` |
| S5A–C | Centroids, successor PCA and 2-D alignment for 4-D ten-basin | `D4_K10_L9_U47/geometry_090/` |
| S5D–F | Corresponding views for 4-D six-basin | `D4_K6_L8_U50/geometry_090/` |
| S6A–D | Visit collapse, profile definitions and narrative-order controls | Controls and robustness tables |

Locations are relative to `outputs/` or to the corresponding solution in `outputs/downstream/local/`. The first 18 PNGs are in `figures/main/`, the other 26 are in `figures/supplementary/panels/`. Figure S2 has a separate density key in `figures/supplementary/keys/`.

## Successor comparisons

The five solutions use complete successor-profile distances in Figure 5C. Black, gray and white circles identify 4-D, 10-D and 13-D centroid geometries. Asterisks identify the solutions meeting the precision-checked all-geometry criterion after Holm adjustment across solutions. The nominal p-values in Figure 5D use two-sided common-label permutations. The lower-tail tests in Figure S5 compare two-dimensional alignment. These tests evaluate different quantities.

The plotting stage writes `Figure5C_15_correlations.csv`, `Figure5B_B2_profile.csv`, `B2_to_B1.csv`, `Table_S4B.csv` and `Table_S4B_display.csv` under `figures/plot_data/`. The cumulative variance fraction uses the unrounded components. Figure S5 coordinate and residual files are in `figures/supplementary/plot_data/`. Read `S5_checks.json` in the parent directory for rendering checks.
