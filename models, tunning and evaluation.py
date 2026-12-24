
import joblib
_DATA.clear()
df = get_data()['df']
Y_ALL = y_all()
with open(DIRS['splits'] / 'splits.pkl', 'rb') as f:
    splits = pickle.load(f)

def fit_model(model, name, X, y, seed):
    if name == 'SVR' and len(y) > CFG['svr_max_train']:
        idx = np.random.RandomState(seed).choice(len(y), CFG['svr_max_train'], replace=False)
        X, y = X[idx], y[idx]
    model.fit(X, y)
    return model

def tune_and_fit(name, train_pos, protocol, seed):
    # inner validation split uses the SAME protocol, inside the training rows only
    sub = df.iloc[train_pos].reset_index(drop=True)
    itr, iva = make_split(sub, protocol, seed + 1000, CFG['val_frac'])
    check_split(sub, itr, iva, protocol)                          # leakage assertion
    tr_pos, va_pos = train_pos[itr], train_pos[iva]
    Xtr, ytr, Xva, yva = build_X(tr_pos), Y_ALL[tr_pos], build_X(va_pos), Y_ALL[va_pos]
    trials = []
    for params in GRIDS[name]:
        m = fit_model(make_model(name, params, seed), name, Xtr, ytr, seed)
        trials.append(rmse(yva, m.predict(Xva)))
    best = int(np.argmin(trials))
    best_params = GRIDS[name][best]
    final = fit_model(make_model(name, best_params, seed), name,
                      build_X(train_pos), Y_ALL[train_pos], seed)   # refit on all training rows
    return final, best_params, float(trials[best]), [float(t) for t in trials]

best_path = DIRS['results'] / 'best_params.json'
BEST = json.load(open(best_path)) if best_path.exists() else {}
model_list = ['Baseline_mean'] + CFG['models']

for protocol in CFG['protocols']:
    for seed in SEEDS:
        sp = splits[protocol + '|' + str(seed)]
        train_pos, test_pos = sp['train'], sp['test']
        Xte, yte = None, Y_ALL[test_pos]
        for name in model_list:
            pred_path = DIRS['predictions'] / (protocol + '__seed' + str(seed) + '__' + name + '.csv')
            if pred_path.exists():
                continue                                          # resume after a disconnect
            if Xte is None:
                Xte = build_X(test_pos)
            t0 = time.time()
            if name == 'Baseline_mean':
                model = fit_model(make_model(name, {}, seed), name, build_X(train_pos), Y_ALL[train_pos], seed)
                params, val_rmse, trials = {}, float('nan'), []
            else:
                model, params, val_rmse, trials = tune_and_fit(name, train_pos, protocol, seed)
            pred = model.predict(Xte)
            pd.DataFrame({'row_pos': test_pos, 'y_true': yte, 'y_pred': pred}).to_csv(pred_path, index=False)
            BEST[protocol + '|' + str(seed) + '|' + name] = {
                'params': params, 'val_rmse': val_rmse, 'val_trials': trials, 'seconds': round(time.time() - t0, 1)}
            json.dump(BEST, open(best_path, 'w'), indent=1)
            if name == 'XGB':
                model.save_model(str(DIRS['models'] / (protocol + '__seed' + str(seed) + '__XGB.json')))
            elif name in ('RF', 'SVR') and CFG['save_heavy_models']:
                joblib.dump(model, DIRS['models'] / (protocol + '__seed' + str(seed) + '__' + name + '.joblib'),
                            compress=3)
            print(protocol, 'seed', seed, name, '| test RMSE =', round(rmse(yte, pred), 3),
                  '| inner-val RMSE =', round(val_rmse, 3), '|', round(time.time() - t0), 's')

records = []
for protocol in CFG['protocols']:
    for seed in SEEDS:
        for name in model_list:
            p = pd.read_csv(DIRS['predictions'] / (protocol + '__seed' + str(seed) + '__' + name + '.csv'))
            m = all_metrics(p['y_true'], p['y_pred'])
            m.update({'protocol': protocol, 'seed': seed, 'model': name})
            records.append(m)
runs = pd.DataFrame(records)
save_table(runs, 'table_performance_per_run')

metric_cols = ['rmse', 'mae', 'pearson', 'spearman', 'ci', 'rmse_informative']
summary = runs.groupby(['protocol', 'model'])[metric_cols + ['n']].agg(['mean', 'std'])
summary.columns = ['_'.join(c) for c in summary.columns]
summary = summary.reset_index()
summary['protocol'] = pd.Categorical(summary['protocol'], CFG['protocols'], ordered=True)
summary = summary.sort_values(['protocol', 'model']).reset_index(drop=True)
save_table(summary, 'table_performance_summary')

show = summary[['protocol', 'model']].copy()
for c in metric_cols:
    show[c] = [('%.3f' % m) + (' +- %.3f' % s if not np.isnan(s) else '')
               for m, s in zip(summary[c + '_mean'], summary[c + '_std'])]
show['n_test_pairs'] = summary['n_mean'].round(0).astype(int)
display(show)
save_table(show, 'table_performance_readable')


rand = summary[summary['protocol'] == 'random'].set_index('model')['rmse_mean']
gap = summary.copy()
gap['rmse_increase_vs_random'] = gap['rmse_mean'] - gap['model'].map(rand)
save_table(gap[['protocol', 'model', 'rmse_mean', 'rmse_increase_vs_random']], 'table_generalisation_gap')

val = pd.DataFrame([{'model': k.split('|')[2], 'val_rmse': v['val_rmse']} for k, v in BEST.items()
                    if k.split('|')[2] != 'Baseline_mean'])
val_mean = val.groupby('model')['val_rmse'].mean().sort_values()
print('Mean inner-validation RMSE per model:')
print(val_mean)
PRIMARY = val_mean.index[0]
json.dump({'primary': PRIMARY, 'mean_val_rmse': val_mean.to_dict()},
          open(DIRS['results'] / 'primary_model.json', 'w'), indent=1)
print('Primary model for Stages 7-9 (chosen on validation data):', PRIMARY)
