
_DATA.clear()
df = get_data()['df']

splits, reports = {}, []
for protocol in CFG['protocols']:
    for seed in SEEDS:
        tr, te = make_split(df, protocol, seed, CFG['test_frac'])
        rep = check_split(df, tr, te, protocol)          # raises if anything leaks
        rep['seed'] = seed
        # inner validation split (used for tuning in Stage 5): check it too
        sub = df.iloc[tr].reset_index(drop=True)
        itr, iva = make_split(sub, protocol, seed + 1000, CFG['val_frac'])
        inner = check_split(sub, itr, iva, protocol)
        rep['inner_n_train'], rep['inner_n_val'] = inner['n_train'], inner['n_test']
        splits[protocol + '|' + str(seed)] = {'train': tr, 'test': te}
        reports.append(rep)

h = hashlib.md5()
for k in sorted(splits):
    h.update(k.encode()); h.update(splits[k]['train'].tobytes()); h.update(splits[k]['test'].tobytes())
split_hash = h.hexdigest()
hash_path = DIRS['splits'] / 'splits_hash.txt'
if hash_path.exists() and hash_path.read_text() != split_hash:
    print('Splits changed since the last run: deleting stale predictions, models and results.')
    for sub_dir in ('predictions', 'models', 'results'):
        for fpath in DIRS[sub_dir].glob('*'):
            fpath.unlink()
hash_path.write_text(split_hash)

with open(DIRS['splits'] / 'splits.pkl', 'wb') as f:
    pickle.dump(splits, f)

rep_df = pd.DataFrame(reports)
cols = ['protocol', 'seed', 'n_train', 'n_test', 'train_drugs', 'test_drugs', 'train_prots', 'test_prots',
        'shared_drug_groups', 'shared_prot_groups', 'shared_scaffolds', 'shared_sequences',
        'test_rows_with_seen_drug', 'test_rows_with_seen_protein', 'inner_n_train', 'inner_n_val']
display(rep_df[cols])
save_table(rep_df[cols], 'table_leakage_report')
print('All leakage assertions passed for', len(reports), 'outer splits and their inner validation splits.')
print('Reminder: the random split intentionally shares drugs and proteins between train and test.')
