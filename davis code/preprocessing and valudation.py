
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
RDLogger.DisableLog('rdApp.*')
_DATA.clear()

drugs_raw = pd.read_csv(DIRS['data'] / 'drugs_raw.csv', dtype={'drug_id': str})
prots_raw = pd.read_csv(DIRS['data'] / 'prots_raw.csv', dtype={'target_id': str})
pairs_raw = pd.read_csv(DIRS['data'] / 'pairs_raw.csv', dtype={'drug_id': str, 'target_id': str})
LOG = {'dataset': DATASET, 'n_pairs_raw': int(len(pairs_raw))}

def smiles_info(smi):
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
    if mol is None:
        return None, None
    canon = Chem.MolToSmiles(mol, isomericSmiles=True)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ''
    return canon, (scaf if scaf else 'NO_SCAFFOLD')

drug_tbl = drugs_raw.copy()
info = [smiles_info(s) for s in drug_tbl['smiles']]
drug_tbl['canon_smiles'] = [i[0] for i in info]
drug_tbl['scaffold'] = [i[1] for i in info]
bad_drugs = drug_tbl.loc[drug_tbl['canon_smiles'].isna(), 'drug_id'].tolist()
print('Invalid SMILES:', len(bad_drugs), bad_drugs[:10])
drug_tbl = drug_tbl[drug_tbl['canon_smiles'].notna()].reset_index(drop=True)
drug_tbl['drug_group'] = ['D%d' % c for c in pd.factorize(drug_tbl['canon_smiles'])[0]]
n_dup_drug_groups = int((drug_tbl.groupby('drug_group').size() > 1).sum())
print('Drug groups with more than one SMILES string:', n_dup_drug_groups)
print('Distinct Murcko scaffolds:', drug_tbl['scaffold'].nunique(), 'of', len(drug_tbl), 'drugs')
LOG.update({'invalid_smiles_dropped': bad_drugs, 'duplicate_drug_groups': n_dup_drug_groups,
            'n_scaffolds_before_subsample': int(drug_tbl['scaffold'].nunique())})

prot_tbl = prots_raw.copy()
prot_tbl['length'] = prot_tbl['sequence'].str.len()
prot_tbl['n_nonstd'] = prot_tbl['sequence'].apply(lambda s: sum(1 for a in s if a not in STD_AA))
prot_tbl['frac_nonstd'] = prot_tbl['n_nonstd'] / prot_tbl['length'].clip(lower=1)
print(prot_tbl[['length', 'n_nonstd']].describe())
bad_prot_mask = (prot_tbl['length'] == 0) | (prot_tbl['sequence'] == 'NAN') | (prot_tbl['frac_nonstd'] > 0.05)
bad_prots = prot_tbl.loc[bad_prot_mask, 'target_id'].tolist()
print('Proteins dropped (empty or more than 5% non-standard residues):', len(bad_prots), bad_prots[:10])
print('Proteins with at least one non-standard residue (kept):',
      int(((prot_tbl['n_nonstd'] > 0) & ~bad_prot_mask).sum()))
prot_tbl = prot_tbl[~bad_prot_mask].reset_index(drop=True)
LOG.update({'proteins_dropped': bad_prots})

# proteins whose 3-mer cosine similarity is >= prot_group_sim (default 0.80) are linked, and linked
# proteins form one group (connected components). Identical sequences have similarity 1.0.
clean_seqs = [''.join(a for a in s if a in STD_AA) for s in prot_tbl['sequence']]
cv = CountVectorizer(analyzer='char', ngram_range=(3, 3), lowercase=False)
S = cosine_similarity(cv.fit_transform(clean_seqs))
adj = csr_matrix(S >= CFG['prot_group_sim'])
n_groups, labels = connected_components(adj, directed=False)
prot_tbl['prot_group'] = ['P%d' % c for c in labels]
sizes = prot_tbl.groupby('prot_group').size()
off = S - np.eye(len(S))
print('Proteins:', len(prot_tbl), '| leakage-safe protein groups:', n_groups,
      '| groups with more than one protein:', int((sizes > 1).sum()),
      '| largest group:', int(sizes.max()))
print('Highest 3-mer similarity between two different proteins: %.3f' % off.max())
for g in sizes[sizes > 1].index[:5]:
    print('  ', g, prot_tbl.loc[prot_tbl['prot_group'] == g, 'target_id'].tolist()[:6])
LOG.update({'prot_group_sim_threshold': CFG['prot_group_sim']})


df = pairs_raw[pairs_raw['drug_id'].isin(drug_tbl['drug_id']) & pairs_raw['target_id'].isin(prot_tbl['target_id'])].copy()
n_before = len(df)
df = df[np.isfinite(df['affinity'])]
print('Pairs dropped for missing/non-finite affinity:', n_before - len(df))
n_rep = int(df.duplicated(['drug_id', 'target_id'], keep=False).sum())
if n_rep > 0:
    print('Repeated measurements found in', n_rep, 'rows: aggregating by the median affinity.')
    df = df.groupby(['drug_id', 'target_id'], as_index=False).agg(affinity=('affinity', 'median'))
else:
    print('No repeated (drug, protein) measurements: nothing to aggregate.')
LOG.update({'repeated_measurement_rows': n_rep, 'n_pairs_after_aggregation': int(len(df))})


if CFG['max_pairs'] is not None and len(df) > CFG['max_pairs']:
    df = df.sample(n=CFG['max_pairs'], random_state=SEED).reset_index(drop=True)
    print('Subsampled to', len(df), 'pairs (CFG max_pairs). Set max_pairs to None in DATASETS to use all pairs.')
LOG.update({'max_pairs': CFG['max_pairs']})


drug_tbl = drug_tbl[drug_tbl['drug_id'].isin(df['drug_id'])].reset_index(drop=True)
prot_tbl = prot_tbl[prot_tbl['target_id'].isin(df['target_id'])].reset_index(drop=True)
drug_tbl['drug_idx'] = np.arange(len(drug_tbl))
prot_tbl['prot_idx'] = np.arange(len(prot_tbl))
df = df.merge(drug_tbl[['drug_id', 'drug_idx', 'drug_group', 'scaffold']], on='drug_id')
df = df.merge(prot_tbl[['target_id', 'prot_idx', 'prot_group']], on='target_id')
df['informative'] = df['affinity'] >= DS['informative_min']
df = df.sort_values(['drug_idx', 'prot_idx']).reset_index(drop=True)   # row order matters for splits
assert not df.duplicated(['drug_idx', 'prot_idx']).any()
assert df['affinity'].notna().all()
print('Final clean table:', df.shape, '| drugs:', df['drug_idx'].nunique(), '| proteins:', df['prot_idx'].nunique(),
      '| scaffolds:', df['scaffold'].nunique(), '| drug groups:', df['drug_group'].nunique(),
      '| protein groups:', df['prot_group'].nunique())
print('Informative share:', round(float(df['informative'].mean()), 4))
LOG.update({'n_pairs_clean': int(len(df)), 'n_drugs': int(df['drug_idx'].nunique()),
            'n_proteins': int(df['prot_idx'].nunique()), 'n_protein_groups': int(df['prot_group'].nunique()),
            'n_scaffolds': int(df['scaffold'].nunique())})


df.to_csv(DIRS['data'] / 'pairs_clean.csv', index=False)
drug_tbl.to_csv(DIRS['data'] / 'drugs.csv', index=False)
prot_tbl.to_csv(DIRS['data'] / 'proteins.csv', index=False)
with open(DIRS['data'] / 'preprocessing_log.json', 'w') as f:
    json.dump(LOG, f, indent=2)
display(df.head())
print(json.dumps(LOG, indent=2))
