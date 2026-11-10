from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
data = ROOT/'data'/'synthetic'
for f in sorted(data.glob('*.csv')):
    d = pd.read_csv(f)
    print(f'{f.name:30} {len(d):>7,} rows  {len(d.columns):>2} columns')
