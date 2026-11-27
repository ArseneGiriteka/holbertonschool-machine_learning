#!/usr/bin/env python3
"""Can a model guess an FC player's overall rating from 6 main stats?

Usage: python3 rating_demo.py players.csv

The CSV needs an overall column and the six face stats (pace, shooting,
passing, dribbling, defending, physical). Column names from the common
Kaggle FIFA / FC player datasets are recognised automatically.
Goalkeepers (no face stats) are skipped. Only numpy is needed.
"""
import csv
import sys

import numpy as np

ALIASES = {
    'overall': ['overall', 'ovr', 'overall rating'],
    'pace': ['pace', 'pac', 'pace total'],
    'shooting': ['shooting', 'sho', 'shooting total'],
    'passing': ['passing', 'pas', 'passing total'],
    'dribbling': ['dribbling', 'dri', 'dribbling total'],
    'defending': ['defending', 'def', 'defending total'],
    'physical': ['physic', 'physical', 'phy', 'physicality total'],
    'name': ['short_name', 'known as', 'name', 'long_name', 'full name'],
    'version': ['fifa_version', 'fc_version', 'version'],
}
STATS = ['pace', 'shooting', 'passing', 'dribbling', 'defending',
         'physical']


def find_columns(header):
    """Map each wanted field to the matching column of the CSV header."""
    lower = {h.strip().lower(): h for h in header}
    cols = {}
    for field, names in ALIASES.items():
        for name in names:
            if name in lower:
                cols[field] = lower[name]
                break
    return cols


def load(path):
    """Return names, feature matrix X and target vector y."""
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit('The CSV is empty.')
    cols = find_columns(rows[0].keys())
    missing = [c for c in ['overall'] + STATS if c not in cols]
    if missing:
        sys.exit('Missing columns: {}'.format(', '.join(missing)))

    # Datasets that hold several game editions: keep the newest one
    if 'version' in cols:
        versions = [r[cols['version']] for r in rows]
        latest = max(versions, key=lambda v: float(v or 0))
        rows = [r for r in rows if r[cols['version']] == latest]

    names, X, y = [], [], []
    for r in rows:
        try:
            feats = [float(r[cols[s]]) for s in STATS]
            target = float(r[cols['overall']])
        except (ValueError, TypeError):
            continue  # goalkeepers and broken rows
        names.append(r.get(cols.get('name', ''), '?'))
        X.append(feats)
        y.append(target)
    return names, np.array(X), np.array(y)


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 rating_demo.py players.csv')
    names, X, y = load(sys.argv[1])
    print('Players loaded (no goalkeepers): {}'.format(len(y)))

    # 80 / 20 split, fixed seed so the demo gives the same result every time
    rng = np.random.default_rng(27)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    train, test = idx[:cut], idx[cut:]

    # Standardise so the weights can be compared with each other
    mean, std = X[train].mean(axis=0), X[train].std(axis=0)
    Xs = (X - mean) / std
    A = np.hstack([Xs, np.ones((len(y), 1))])

    w, *_ = np.linalg.lstsq(A[train], y[train], rcond=None)
    pred = A @ w

    err = pred[test] - y[test]
    mae = np.abs(err).mean()
    r2 = 1 - (err ** 2).sum() / ((y[test] - y[test].mean()) ** 2).sum()

    print('\nTested on {} players the model never saw'.format(len(test)))
    print('  Average error : +/- {:.1f} points'.format(mae))
    print('  R^2           : {:.2f}'.format(r2))

    print('\nWeight of each stat (bigger = matters more):')
    for i in np.argsort(-np.abs(w[:-1])):
        print('  {:<10} {:+.2f}'.format(STATS[i], w[i]))

    print('\nTop rated players in the test set:')
    for i in test[np.argsort(-y[test])][:5]:
        print('  {:<22} real {:>3.0f}   model {:>5.1f}'.format(
            names[i][:22], y[i], pred[i]))


if __name__ == '__main__':
    main()
