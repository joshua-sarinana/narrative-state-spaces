"""Deterministic analysis of the frozen 256-event dataset."""
IDS = ['D4_K10_L9_U47', 'D4_K9_L8_U49', 'D4_K6_L8_U50', 'D2_K9_L8_U50', 'D2_K8_L8_U39']
LABELS = ['4-D 10-Basin (main)', '4-D 9-Basin', '4-D 6-Basin', '2-D 9-Basin', '2-D 8-Basin']
BASIN_COUNTS = [10, 9, 6, 9, 8]
GEOMETRIES = [4, 10, 13]
GAMMA = 0.9
ALPHA = 0.05
def require(condition, message):
    if not condition:
        raise ValueError(message)

def require_columns(frame, columns, name):
    missing = sorted(set(columns) - set(frame.columns))
    require(not missing, f'{name}: missing columns {missing}')

def prepare_data(paths, np, pd):
    source = pd.read_csv(paths['successor_correlations'])
    overview = pd.read_csv(paths['assignment_overview'])
    components = pd.read_csv(paths['cross_solution_components'])
    holm = pd.read_csv(paths['across_geometry_holm'])
    require_columns(source, ['assignment_id', 'gamma', 'geometry_D', 'representation', 'pearson_r', 'n_pairs', 'n_permutations', 'seed'], 'correlations')
    require_columns(overview, ['assignment_id', 'events', 'edges', 'mode', 'K', 'primary_D4_gamma090_pearson_r'], 'overview')
    require_columns(components, ['assignment_id', 'geometry_D', 'pearson_r', 'gamma', 'profile', 'transition_unit', 'precision_checked_p'], 'components')
    require_columns(holm, ['assignment_id', 'basis', 'family', 'input_p', 'holm_p', 'reject_holm_at_0_05'], 'Holm results')
    selected = source[np.isclose(source.gamma, GAMMA, rtol=0, atol=1e-12) & source.representation.eq('full_profile') & source.assignment_id.isin(IDS) & source.geometry_D.isin(GEOMETRIES)].copy()
    require(len(selected) == 15, 'Expected exactly 15 complete-profile estimates at gamma 0.90.')
    require(not selected.duplicated(['assignment_id', 'geometry_D']).any(), 'Duplicate correlation rows.')
    require(np.isfinite(selected.pearson_r).all() and selected.pearson_r.between(-1, 1).all(), 'Nonfinite or invalid Pearson correlations.')
    require(selected.n_permutations.eq(10000).all() and selected.seed.eq(42).all(), 'Expected full downstream results: 10,000 permutations, seed 42.')
    overview = overview[overview.assignment_id.isin(IDS)].copy()
    require(len(overview) == 5 and (not overview.assignment_id.duplicated().any()), 'Expected five unique overview rows.')
    require(overview.events.eq(256).all() and overview.edges.eq(251).all() and overview['mode'].eq('full').all(), 'Overview must identify a full 256-event / 251-adjacency run.')
    selected_components = components[components.assignment_id.isin(IDS) & components.geometry_D.isin(GEOMETRIES)].copy()
    require(len(selected_components) == 15 and (not selected_components.duplicated(['assignment_id', 'geometry_D']).any()), 'Expected 15 unique cross-solution component rows.')
    require(np.isclose(selected_components.gamma, GAMMA, rtol=0, atol=1e-12).all() and selected_components.profile.eq('complete_M').all() and selected_components.transition_unit.eq('event_adjacency').all(), 'Cross-solution components must use complete M, gamma 0.90, event adjacency.')
    joined = selected.merge(selected_components[['assignment_id', 'geometry_D', 'pearson_r']], on=['assignment_id', 'geometry_D'], suffixes=('', '_cross'), validate='one_to_one')
    require(np.allclose(joined.pearson_r, joined.pearson_r_cross, rtol=0, atol=1e-12), 'Downstream and cross-solution correlation exports disagree; regenerate the inconsistent upstream stage.')
    selected_holm = holm[holm.basis.eq('precision_checked') & holm.family.eq('all_three_spaces') & holm.assignment_id.isin(IDS)].copy()
    require(len(selected_holm) == 5 and (not selected_holm.assignment_id.duplicated().any()), 'Expected five precision-checked, all-three-spaces Holm results.')
    require(selected_holm.holm_p.between(0, 1).all(), 'Invalid adjusted p values.')
    h = selected_holm.set_index('assignment_id')
    overview = overview.set_index('assignment_id')
    for aid, count in zip(IDS, BASIN_COUNTS):
        rows = selected[selected.assignment_id.eq(aid)]
        require(set(rows.geometry_D) == set(GEOMETRIES), f'{aid}: missing geometry.')
        require(rows.n_pairs.eq(count * (count - 1) // 2).all() and overview.loc[aid, 'K'] == count, f'{aid}: inconsistent basin or pair count.')
        r4 = rows.loc[rows.geometry_D.eq(4), 'pearson_r'].iloc[0]
        require(abs(r4 - overview.loc[aid, 'primary_D4_gamma090_pearson_r']) < 1e-12, f'{aid}: overview disagrees with the 4-D correlation.')
        maximum = selected_components.loc[selected_components.assignment_id.eq(aid), 'precision_checked_p'].max()
        require(abs(maximum - float(h.loc[aid, 'input_p'])) < 1e-12, f'{aid}: all-space input p is inconsistent with precision-checked component tests.')
        flag = str(h.loc[aid, 'reject_holm_at_0_05']).lower()
        require(flag in {'true', 'false'} and (flag == 'true') == (float(h.loc[aid, 'holm_p']) < ALPHA), f'{aid}: Holm decision is inconsistent with adjusted p.')
    selected['basin_solution'] = selected.assignment_id.map(dict(zip(IDS, LABELS)))
    selected['across_geometry_holm_p'] = selected.assignment_id.map(h.holm_p)
    selected['supported_across_geometries'] = selected.across_geometry_holm_p.lt(ALPHA)
    selected['assignment_sort'] = selected.assignment_id.map(dict(zip(IDS, range(5))))
    return selected.sort_values(['assignment_sort', 'geometry_D']).drop(columns='assignment_sort')
