_DATA.clear()
path = find_data_file()
print('Reading:', path, '-', round(path.stat().st_size / 1e6, 1), 'MB')
if path.suffix.lower() in ('.xlsx', '.xls'):
    raw = pd.read_excel(path)
else:
    raw = pd.read_csv(path)

print('Columns found in the file:', list(raw.columns))
missing_cols = [v for v in COLS.values() if v not in raw.columns]
assert not missing_cols, ('Expected columns ' + str(missing_cols) + ' not found. '
                          'Edit the COLS dictionary in Cell 0 to match your file.')

inv = {v: k for k, v in COLS.items()}
raw = raw[list(COLS.values())].rename(columns=inv)
raw['smiles'] = raw['smiles'].astype(str).str.strip()
raw['sequence'] = raw['sequence'].astype(str).str.strip().str.upper()
raw['affinity'] = pd.to_numeric(raw['affinity'], errors='coerce')
print('Raw table:', raw.shape)
print(raw.dtypes)
display(raw.assign(smiles=raw['smiles'].str[:40] + '...', sequence=raw['sequence'].str[:25] + '...').head())


print('\nMissing values per column:'); print(raw.isna().sum())
print('Empty SMILES / sequences:', int((raw['smiles'].str.len() == 0).sum()),
      int((raw['sequence'].str.len() == 0).sum()))
print('Non-numeric or non-finite affinities:', int((~np.isfinite(raw['affinity'])).sum()))
raw = raw[np.isfinite(raw['affinity'])].reset_index(drop=True)


a_min, a_max = float(raw['affinity'].min()), float(raw['affinity'].max())
print('\nAffinity range: min %.3f, max %.3f' % (a_min, a_max))
if DATASET == 'davis':
    if a_max > 15:
        print('Values look like Kd in nM: converting with pKd = 9 - log10(Kd[nM]).')
        assert a_min > 0, 'Non-positive Kd values: cannot take log10.'
        raw['affinity'] = 9.0 - np.log10(raw['affinity'])
    else:
        print('Values are already on the pKd scale (no transformation applied).')
    print('Share of rows at the censored floor (pKd = 5.0):',
          round(float((raw['affinity'] <= 5.0 + 1e-6).mean()), 4))
else:
    print('KIBA scores are used as they are (no transformation applied).')


d_codes, d_uni = pd.factorize(raw['smiles'])
p_codes, p_uni = pd.factorize(raw['sequence'])
drugs_raw = pd.DataFrame({'drug_id': ['DRG%04d' % i for i in range(len(d_uni))], 'smiles': d_uni})
prots_raw = pd.DataFrame({'target_id': ['TGT%04d' % i for i in range(len(p_uni))], 'sequence': p_uni})
pairs_raw = pd.DataFrame({'drug_id': drugs_raw['drug_id'].values[d_codes],
                          'target_id': prots_raw['target_id'].values[p_codes],
                          'affinity': raw['affinity'].values})

n_d, n_p = len(drugs_raw), len(prots_raw)
n_unique_pairs = len(pairs_raw.drop_duplicates(['drug_id', 'target_id']))
grp = pairs_raw.groupby(['drug_id', 'target_id'])['affinity'].agg(['size', 'min', 'max'])
print('\nUnique drugs (SMILES strings):', n_d, '| unique proteins (sequences):', n_p)
print('Rows:', len(pairs_raw), '| unique (drug, protein) pairs:', n_unique_pairs,
      '| possible pairs:', n_d * n_p, '| density:', round(n_unique_pairs / (n_d * n_p), 4))
print('Pairs measured more than once:', int((grp['size'] > 1).sum()),
      '| of which with conflicting values:', int(((grp['max'] - grp['min']) > 1e-6).sum()))
print('Exact duplicate rows:', int(raw.duplicated().sum()))
print('(Repeated pairs arise when several protein entries, e.g. mutants or phosphorylation states, share one '
      'sequence. Stage 2 aggregates them by the median.)')
print('Sequences with non-standard residues:',
      int(sum(1 for s in prots_raw['sequence'] if set(s) - set(STD_AA))))


print('\n', raw['affinity'].describe())
inf_share = float((pairs_raw['affinity'] >= DS['informative_min']).mean())
print('Share of rows in the informative subset (' + DS['informative_text'] + '):', round(inf_share, 4))
print('Distinct affinity values:', pairs_raw['affinity'].nunique())

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
sns.histplot(pairs_raw['affinity'], bins=60, ax=ax[0, 0], color='#4c72b0')
ax[0, 0].axvline(DS['informative_min'], color='red', ls='--', lw=1)
ax[0, 0].set_title('(a) %s distribution (dashed = informative threshold)' % LABEL)
ax[0, 0].set_xlabel(LABEL)
sns.histplot(drugs_raw['smiles'].str.len(), bins=40, ax=ax[0, 1], color='#55a868')
ax[0, 1].set_title('(b) SMILES length per drug'); ax[0, 1].set_xlabel('characters')
per_drug = pairs_raw.groupby('drug_id')['affinity'].apply(lambda s: float((s >= DS['informative_min']).mean())).sort_values()
ax[1, 0].bar(range(len(per_drug)), per_drug.values, color='#c44e52', width=1.0)
ax[1, 0].set_title('(c) Share of each drug\'s pairs above the threshold')
ax[1, 0].set_xlabel('Drugs (sorted)'); ax[1, 0].set_ylabel('Fraction')
sns.histplot(prots_raw['sequence'].str.len(), bins=40, ax=ax[1, 1], color='#8172b2')
ax[1, 1].set_title('(d) Protein sequence length'); ax[1, 1].set_xlabel('Amino acids')
plt.tight_layout()
save_fig(fig, 'fig02_dataset_distribution')

drugs_raw.to_csv(DIRS['data'] / 'drugs_raw.csv', index=False)
prots_raw.to_csv(DIRS['data'] / 'prots_raw.csv', index=False)
pairs_raw.to_csv(DIRS['data'] / 'pairs_raw.csv', index=False)
print('Saved stage-1 tables to', DIRS['data'])
