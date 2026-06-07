"""
load_data.py
Loads and validates the three source CSV files.
Run this first to confirm data is correctly placed and readable.
"""

import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_all():
    files = {
        'application': 'application_train.csv',
        'bureau':      'bureau.csv',
        'previous':    'previous_application.csv',
    }

    dfs = {}
    for name, fname in files.items():
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")
        df = pd.read_csv(path)
        dfs[name] = df
        print(f"Loaded {name:12s} → {df.shape[0]:>8,} rows, {df.shape[1]:>3} cols")

    return dfs['application'], dfs['bureau'], dfs['previous']


if __name__ == '__main__':
    app, bureau, prev = load_all()
