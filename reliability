
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Bio.Align import PairwiseAligner, substitution_matrices
from tqdm.auto import tqdm
_DATA.clear()

D = get_data()
df, drug_fp = D['df'], D['drug_fp']
prots_tbl = pd.read_csv(DIRS['data'] / 'proteins.csv')
with open(DIRS['splits'] / 'splits.pkl', 'rb') as f:
    splits = pickle.load(f)
PRIMARY = json.load(open(DIRS['results'] / 'primary_model.json'))['primary']
MODELS_ALL = ['Baseline_mean'] + CFG['models']

F = drug_fp.astype(np.float32)
inter = F @ F.T
cnt = F.sum(1)
union = cnt[:, None] + cnt[None, :] - inter
D_SIM = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

seqs = [''.join(a for a in s if a in STD_AA) for s in prots_tbl['sequence']]
seq_hash = hashlib.md5('|'.join(seqs).encode()).hexdigest()[:10]
ps_path = CACHE / ('prot_sim_' + CFG['prot_sim_mode'] + '_' + seq_hash + '.npy')
if ps_path.exists():
    P_SIM = np.load(ps_path)
    print('Loaded cached protein similarity:', ps_path.name)
elif CFG['prot_sim_mode'] == 'kmer':
    cv = CountVectorizer(analyzer='char', ngram_range=(3, 3), lowercase=False)
    P_SIM = cosine_similarity(cv.fit_transform(seqs))
    np.save(ps_path, P_SIM)
else:
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.mode = 'local'
    n = len(seqs)
    self_score = np.array([aligner.score(s, s) for s in seqs])
    P_SIM = np.eye(n)
    for i in tqdm(range(n), desc='protein alignment'):
        for j in range(i + 1, n):
            if seqs[i] == seqs[j]:
                v = 1.0
            else:
                v = aligner.score(seqs[i], seqs[j]) / np.sqrt(self_score[i] * self_score[j])
            P_SIM[i, j] = P_SIM[j, i] = min(1.0, v)
    np.save(ps_path, P_SIM)
P_SIM = np.clip(P_SIM, 0, 1)
np.fill_diagonal(P_SIM, 1.0)
assert P_SIM.shape == (len(prots_tbl), len(prots_tbl))
print('Protein similarity matrix:', P_SIM.shape, '| mode:', CFG['prot_sim_mode'], '| mean off-diagonal:',
      round(float((P_SIM.sum() - len(P_SIM)) / (len(P_SIM) ** 2 - len(P_SIM))), 3))

frames = []
for key, sp in splits.items():
    protocol, seed = key.split('|')
    seed = int(seed)
    tr = df.iloc[sp['train']]
    train_d = np.unique(tr['drug_idx'].values)
    train_p = np.unique(tr['prot_idx'].values)
    dmax = D_SIM[:, train_d].max(axis=1)        
    pmax = P_SIM[:, train_p].max(axis=1)        
    for name in MODELS_ALL:
        p = pd.read_csv(DIRS['predictions'] / (protocol + '__seed' + str(seed) + '__' + name + '.csv'))
        rows_ = df.iloc[p['row_pos'].values]
        out = pd.DataFrame({
            'protocol': protocol, 'seed': seed, 'model': name, 'row_pos': p['row_pos'].values,
            'drug_idx': rows_['drug_idx'].values, 'prot_idx': rows_['prot_idx'].values,
            'drug_id': rows_['drug_id'].values, 'target_id': rows_['target_id'].values,
            'y_true': p['y_true'].values, 'y_pred': p['y_pred'].values})
        out['abs_err'] = (out['y_true'] - out['y_pred']).abs()
        out['max_drug_sim'] = dmax[out['drug_idx'].values]
        out['max_prot_sim'] = pmax[out['prot_idx'].values]
        frames.append(out)
master = pd.concat(frames, ignore_index=True)
master.to_csv(DIRS['results'] / 'similarity_master.csv', index=False)
print('Saved similarity_master.csv:', master.shape)
display(master[master['model'] == PRIMARY].groupby('protocol')[['max_drug_sim', 'max_prot_sim']]
        .describe().round(2).T)

def sim_edges(values, n_q=5):
    v = np.asarray(values)
    unseen = v[v < 0.9999]
    if len(unseen) < 2:
        return np.array([0.0, 0.9999, 1.0001])
    q = np.unique(np.round(np.quantile(unseen, np.linspace(0, 1, n_q + 1)), 3))
    q[0] = 0.0
    q[-1] = 0.9999
    return np.unique(np.concatenate([q, [1.0001]]))

def sim_labels(edges):
    labs = ['%.2f-%.2f' % (edges[i], edges[i + 1]) for i in range(len(edges) - 2)]
    return labs + ['seen (1.0)']

base_pairs = master[master['model'] == 'RF'] if 'RF' in CFG['models'] else master[master['model'] == PRIMARY]
ED = sim_edges(base_pairs['max_drug_sim'])
EP = sim_edges(base_pairs['max_prot_sim'])
LD, LP = sim_labels(ED), sim_labels(EP)
master['drug_bin'] = pd.cut(master['max_drug_sim'], ED, labels=LD, right=False)
master['prot_bin'] = pd.cut(master['max_prot_sim'], EP, labels=LP, right=False)
M = master[master['model'] == PRIMARY].copy()
print('Drug bin edges:', np.round(ED, 3))
print('Protein bin edges:', np.round(EP, 3))

corr_rows = []
for protocol in CFG['protocols']:
    for name in MODELS_ALL:
        s = master[(master['protocol'] == protocol) & (master['model'] == name)]
        row = {'protocol': protocol, 'model': name, 'n': len(s)}
        for sim, ent in [('max_drug_sim', 'drug_idx'), ('max_prot_sim', 'prot_idx')]:
            if s[sim].nunique() > 1:
                row['spearman_' + sim] = spearmanr(s[sim], s['abs_err'])[0]
                ent_df = s.groupby(['seed', ent]).agg(sim=(sim, 'first'), err=('abs_err', 'mean'))
                row['entity_level_' + sim] = spearmanr(ent_df['sim'], ent_df['err'])[0] if len(ent_df) > 3 else np.nan
                row['n_entities_' + sim] = len(ent_df)
            else:
                row['spearman_' + sim] = np.nan        
        corr_rows.append(row)
corr = pd.DataFrame(corr_rows)
display(corr.round(3))
save_table(corr, 'table_similarity_error_correlation')

def sim_vs_error(protocols, sim_col, ent_col, xlabel, fname, title):
    fig, axes = plt.subplots(1, len(protocols), figsize=(5.2 * len(protocols), 4.4), squeeze=False)
    for ax, protocol in zip(axes[0], protocols):
        s = M[M['protocol'] == protocol]
        ax.scatter(s[sim_col], s['abs_err'], s=6, alpha=0.12, color='#4c72b0', rasterized=True)
        ent = s.groupby(['seed', ent_col]).agg(sim=(sim_col, 'first'), err=('abs_err', 'mean')).reset_index()
        ax.scatter(ent['sim'], ent['err'], s=38, color='#c44e52', edgecolor='white', zorder=3,
                   label='mean error per held-out entity')
        if s[sim_col].nunique() > 1:
            edges = np.linspace(s[sim_col].min(), s[sim_col].max() + 1e-9, 9)
            b = pd.cut(s[sim_col], edges, include_lowest=True)
            g = s.groupby(b, observed=False)['abs_err'].agg(['mean', 'count'])
            mid = [(iv.left + iv.right) / 2 for iv in g.index]
            ok = (g['count'] >= CFG['min_bin_n']).values
            ax.plot(np.array(mid)[ok], g['mean'].values[ok], color='black', lw=2, label='binned mean')
        rho = spearmanr(s[sim_col], s['abs_err'])[0] if s[sim_col].nunique() > 1 else np.nan
        rho_e = spearmanr(ent['sim'], ent['err'])[0] if len(ent) > 3 and ent['sim'].nunique() > 1 else np.nan
        ax.set_title('%s\nSpearman: pairs %.2f, entities %.2f (n=%d)' % (PROTO_LABEL[protocol], rho, rho_e, len(ent)))
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Absolute error (%s units)' % LABEL)
    axes[0, 0].legend(fontsize=8, loc='upper left')
    fig.suptitle(title + ' (model: ' + PRIMARY + ')', y=1.03)
    plt.tight_layout()
    save_fig(fig, fname)

sim_vs_error(['cold_drug', 'scaffold', 'double_cold'], 'max_drug_sim', 'drug_idx',
             'Max Tanimoto similarity to training drugs', 'fig05_drug_similarity_vs_error',
             'Drug similarity versus prediction error')
sim_vs_error(['cold_target', 'double_cold'], 'max_prot_sim', 'prot_idx',
             'Max sequence similarity to training proteins', 'fig06_protein_similarity_vs_error',
             'Protein similarity versus prediction error')

def cell_rmse(x):
    return np.sqrt(np.mean(x ** 2))

M['sq'] = M['abs_err']
grid = M.groupby(['drug_bin', 'prot_bin'], observed=False)['sq'].agg(['count', cell_rmse]).reset_index()
count_tab = grid.pivot(index='drug_bin', columns='prot_bin', values='count').reindex(index=LD, columns=LP)
rmse_tab = grid.pivot(index='drug_bin', columns='prot_bin', values='cell_rmse').reindex(index=LD, columns=LP)
rmse_tab = rmse_tab.where(count_tab >= CFG['min_bin_n'])
save_table(rmse_tab, 'table_similarity_heatmap_rmse', index=True)
save_table(count_tab, 'table_similarity_heatmap_counts', index=True)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
sns.heatmap(rmse_tab.astype(float), annot=True, fmt='.2f', cmap='viridis_r', ax=ax[0],
            cbar_kws={'label': 'RMSE (%s)' % LABEL}, linewidths=0.5, linecolor='white')
ax[0].set_title('RMSE per similarity cell (cells under %d pairs masked)' % CFG['min_bin_n'])
sns.heatmap(count_tab.astype(float), annot=True, fmt='.0f', cmap='Greys', ax=ax[1],
            cbar_kws={'label': 'test pairs'}, linewidths=0.5, linecolor='white')
ax[1].set_title('Number of test pairs per cell')
for a in ax:
    a.set_xlabel('Max protein similarity to training')
    a.set_ylabel('Max drug similarity to training')
plt.tight_layout()
save_fig(fig, 'fig07_similarity_heatmap')

group_rows = []
for sim_type, bin_col, labels in [('drug', 'drug_bin', LD), ('protein', 'prot_bin', LP)]:
    for name in MODELS_ALL:
        for lab in labels:
            s = master[(master['model'] == name) & (master[bin_col] == lab)]
            if len(s) >= CFG['min_bin_n']:
                rho = spearmanr(s['y_true'], s['y_pred'])[0] if s['y_pred'].nunique() > 1 else np.nan
                group_rows.append({'similarity': sim_type, 'bin': lab, 'model': name, 'n': len(s),
                                   'rmse': rmse(s['y_true'], s['y_pred']), 'mae': mae(s['y_true'], s['y_pred']),
                                   'spearman': rho})
group_df = pd.DataFrame(group_rows, columns=['similarity', 'bin', 'model', 'n', 'rmse', 'mae', 'spearman'])
save_table(group_df, 'table_similarity_group_performance')

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a, (sim_type, labels, title) in zip(ax, [('drug', LD, 'Drug similarity group'),
                                             ('protein', LP, 'Protein similarity group')]):
    for name in MODELS_ALL:
        s = group_df[(group_df['similarity'] == sim_type) & (group_df['model'] == name)]
        s = s.set_index('bin').reindex(labels)
        a.plot(range(len(labels)), s['rmse'].values.astype(float), marker='o', color=PALETTE[name], label=name)
    a.set_xticks(range(len(labels)))
    a.set_xticklabels(labels, rotation=30, ha='right')
    a.set_xlabel(title + ' (low to high similarity to training)')
    a.set_ylabel('RMSE (%s)' % LABEL)
ax[0].legend()
fig.suptitle('Performance across similarity groups (all protocols pooled; bins under %d pairs omitted)' % CFG['min_bin_n'])
plt.tight_layout()
save_fig(fig, 'fig08_performance_by_similarity_group')
