_DATA.clear()
D = get_data()
df = D['df']
Y_ALL = y_all()
with open(DIRS['splits'] / 'splits.pkl', 'rb') as f:
    splits = pickle.load(f)
BEST = json.load(open(DIRS['results'] / 'best_params.json'))
ALPHA = CFG['conformal_alpha']
EPS = 1e-3

def forest_mean_std(rf, X):
    per_tree = np.stack([t.predict(X) for t in rf.estimators_])
    return per_tree.mean(0), per_tree.std(0)

def conformal_q(scores, alpha):
    n = len(scores)
    k = int(math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])

if 'RF' not in CFG['models']:
    print("Stage 8 needs 'RF' in CFG['models'] (tree spread). Skipping.")
else:
    cov_rows, test_frames = [], []
    for protocol in CFG['protocols']:
        for seed in SEEDS:
            sp = splits[protocol + '|' + str(seed)]
            train_pos, test_pos = sp['train'], sp['test']
            sub = df.iloc[train_pos].reset_index(drop=True)
            itr, iva = make_split(sub, protocol, seed + 1000, CFG['val_frac'])
            tr_pos, va_pos = train_pos[itr], train_pos[iva]
            params = BEST[protocol + '|' + str(seed) + '|RF']['params']
            rf = make_model('RF', params, seed)
            rf.fit(build_X(tr_pos), Y_ALL[tr_pos])
            p_va, s_va = forest_mean_std(rf, build_X(va_pos))
            p_te, s_te = forest_mean_std(rf, build_X(test_pos))
            y_va, y_te = Y_ALL[va_pos], Y_ALL[test_pos]
            r_va, r_te = np.abs(y_va - p_va), np.abs(y_te - p_te)

            q_plain = conformal_q(r_va, ALPHA)
            q_norm = conformal_q(r_va / (s_va + EPS), ALPHA)
            half_norm = q_norm * (s_te + EPS)
            cov_rows.append({
                'protocol': protocol, 'seed': seed, 'n_calibration': len(va_pos), 'n_test': len(test_pos),
                'nominal': 1 - ALPHA,
                'coverage_plain': float(np.mean(r_te <= q_plain)), 'width_plain': 2 * q_plain,
                'coverage_normalised': float(np.mean(r_te <= half_norm)), 'width_normalised': float(np.mean(2 * half_norm)),
                'rmse_rf_inner': rmse(y_te, p_te),
                'spearman_spread_vs_error': float(spearmanr(s_te, r_te)[0]) if np.std(s_te) > 0 else np.nan})
            test_frames.append(pd.DataFrame({'protocol': protocol, 'seed': seed, 'row_pos': test_pos,
                                             'y_true': y_te, 'y_pred': p_te, 'rf_std': s_te, 'abs_err': r_te,
                                             'half_plain': q_plain, 'half_norm': half_norm}))
            print(protocol, 'seed', seed, '| coverage plain %.3f, normalised %.3f (nominal %.2f)' %
                  (cov_rows[-1]['coverage_plain'], cov_rows[-1]['coverage_normalised'], 1 - ALPHA))

    cov = pd.DataFrame(cov_rows)
    unc = pd.concat(test_frames, ignore_index=True)
    unc.to_csv(DIRS['results'] / 'uncertainty_predictions.csv', index=False)
    save_table(cov, 'table_uncertainty_per_run')
    cov_sum = cov.groupby('protocol')[['coverage_plain', 'width_plain', 'coverage_normalised', 'width_normalised',
                                       'spearman_spread_vs_error']].agg(['mean', 'std'])
    cov_sum.columns = ['_'.join(c) for c in cov_sum.columns]
    cov_sum = cov_sum.reindex(CFG['protocols']).reset_index()
    display(cov_sum.round(3))
    save_table(cov_sum, 'table_uncertainty_summary')

  
    fracs = np.linspace(0.1, 1.0, 10)
    rc_rows = []
    for protocol in CFG['protocols']:
        s = unc[unc['protocol'] == protocol]
        order_conf = np.argsort(s['rf_std'].values)
        order_oracle = np.argsort(s['abs_err'].values)
        e = s['abs_err'].values
        for f_ in fracs:
            k = max(2, int(round(f_ * len(s))))
            rc_rows.append({'protocol': protocol, 'fraction_kept': float(f_),
                            'rmse_by_confidence': float(np.sqrt(np.mean(e[order_conf[:k]] ** 2))),
                            'rmse_oracle': float(np.sqrt(np.mean(e[order_oracle[:k]] ** 2))),
                            'rmse_all': float(np.sqrt(np.mean(e ** 2)))})
    rc = pd.DataFrame(rc_rows)
    save_table(rc, 'table_risk_coverage')

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(CFG['protocols']))
    w = 0.38
    m_p = cov_sum['coverage_plain_mean'].values; s_p = np.nan_to_num(cov_sum['coverage_plain_std'].values)
    m_n = cov_sum['coverage_normalised_mean'].values; s_n = np.nan_to_num(cov_sum['coverage_normalised_std'].values)
    ax[0].bar(x - w / 2, m_p, w, yerr=s_p, color='#4c72b0', label='conformal (constant width)', capsize=3)
    ax[0].bar(x + w / 2, m_n, w, yerr=s_n, color='#dd8452', label='conformal (scaled by forest spread)', capsize=3)
    ax[0].axhline(1 - ALPHA, color='red', ls='--', lw=1, label='nominal %.0f%%' % (100 * (1 - ALPHA)))
    ax[0].set_xticks(x); ax[0].set_xticklabels([PROTO_LABEL[p] for p in CFG['protocols']], rotation=25, ha='right')
    ax[0].set_ylim(0, 1.3); ax[0].set_ylabel('Empirical test coverage'); ax[0].set_title('(a) Interval coverage')
    ax[0].legend(fontsize=8, loc='upper center', ncol=1, frameon=False)
    for protocol in CFG['protocols']:
        s = rc[rc['protocol'] == protocol]
        ax[1].plot(s['fraction_kept'], s['rmse_by_confidence'], marker='o', ms=3, label=PROTO_LABEL[protocol])
    ax[1].set_xlabel('Fraction of test pairs kept (most confident first)')
    ax[1].set_ylabel('RMSE (%s)' % LABEL); ax[1].set_title('(b) Risk-coverage (RF spread)')
    ax[1].legend(fontsize=8)
    ax[2].bar(x - w / 2, cov_sum['width_plain_mean'].values, w, color='#4c72b0', label='constant width')
    ax[2].bar(x + w / 2, cov_sum['width_normalised_mean'].values, w, color='#dd8452', label='scaled by spread')
    ax[2].set_xticks(x); ax[2].set_xticklabels([PROTO_LABEL[p] for p in CFG['protocols']], rotation=25, ha='right')
    ax[2].set_ylabel('Mean interval width (%s)' % LABEL); ax[2].set_title('(c) Interval width'); ax[2].legend(fontsize=8)
    plt.tight_layout()
    save_fig(fig, 'fig09_uncertainty')


import xgboost as xgb
import shap
_DATA.clear()
D = get_data()
df = D['df']
with open(DIRS['splits'] / 'splits.pkl', 'rb') as f:
    splits = pickle.load(f)
names = json.load(open(DIRS['features'] / 'feature_names.json'))
FEAT = names['drug'] + names['protein']
n_drug = len(names['drug'])
BLOCKS = {'Drug fingerprint': (0, n_drug)}
for b, (lo, hi) in names['protein_blocks'].items():
    BLOCKS['Protein ' + b] = (n_drug + lo, n_drug + hi)

def explain(model, X):
    try:
        sv = np.asarray(shap.TreeExplainer(model).shap_values(X))
        return sv, 'shap.TreeExplainer'
    except Exception as e:
        print('  shap.TreeExplainer failed (%s); using XGBoost pred_contribs instead.' % type(e).__name__)
        contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        assert np.abs(contrib.sum(1) - model.predict(X)).max() < 1e-2, 'SHAP additivity check failed'
        return contrib[:, :-1], 'xgboost pred_contribs'

seed = SEEDS[0]
block_rows, top_rows, importance = [], [], {}
for protocol in CFG['protocols']:
    mp = DIRS['models'] / (protocol + '__seed' + str(seed) + '__XGB.json')
    if not mp.exists():
        print('Missing', mp.name, '- skipping', protocol); continue
    model = XGBRegressor(); model.load_model(str(mp))
    test_pos = splits[protocol + '|' + str(seed)]['test']
    rng = np.random.RandomState(SEED)
    pick = np.sort(rng.choice(test_pos, size=min(CFG['shap_n'], len(test_pos)), replace=False))
    X = build_X(pick)
    sv, how = explain(model, X)
    mean_abs = np.abs(sv).mean(0)
    importance[protocol] = mean_abs
    total = mean_abs.sum()
    for b, (lo, hi) in BLOCKS.items():
        block_rows.append({'protocol': protocol, 'block': b, 'mean_abs_shap_sum': float(mean_abs[lo:hi].sum()),
                           'share': float(mean_abs[lo:hi].sum() / total)})
    for r, j in enumerate(np.argsort(-mean_abs)[:15]):
        top_rows.append({'protocol': protocol, 'rank': r + 1, 'feature': FEAT[j], 'mean_abs_shap': float(mean_abs[j])})
    print(protocol, '| rows explained:', len(pick), '| method:', how)

block_df = pd.DataFrame(block_rows); top_df = pd.DataFrame(top_rows)
save_table(block_df, 'table_shap_block_importance')
save_table(top_df, 'table_shap_top_features')
display(block_df.pivot(index='protocol', columns='block', values='share').reindex(list(importance)).round(3))

protos = [p for p in CFG['protocols'] if p in importance]
n_panels = len(protos) + 1
ncols = 3; nrows = int(math.ceil(n_panels / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.4 * nrows), squeeze=False)
axf = axes.ravel()
piv = block_df.pivot(index='protocol', columns='block', values='share').reindex(protos)
piv.rename(index=PROTO_LABEL).plot(kind='barh', stacked=True, ax=axf[0], colormap='Set2', width=0.7)
axf[0].set_title('(a) Share of total mean |SHAP| by feature block'); axf[0].set_xlabel('Share'); axf[0].set_ylabel('')
axf[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
for a, protocol in zip(axf[1:], protos):
    t = top_df[top_df['protocol'] == protocol].head(10).iloc[::-1]
    a.barh(t['feature'], t['mean_abs_shap'], color='#4c72b0')
    a.set_title('(%s) %s: top 10 features' % (chr(98 + protos.index(protocol)), PROTO_LABEL[protocol]))
    a.set_xlabel('Mean |SHAP| (%s units)' % LABEL)
for a in axf[n_panels:]:
    a.axis('off')
plt.tight_layout()
save_fig(fig, 'fig10_shap')
print('Note: SHAP explains the model, not biology. Fingerprint bits are hashed, so one bit can stand for several '
      'substructures; mapping bits to substructures is future work.')
