"""Create lightweight EDA charts from generated synthetic reference tables."""
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'synthetic'
OUT = ROOT/'reports'/'figures'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(DATA/'crop_production.csv')
    w = pd.read_csv(DATA/'weather_data.csv')
    r = pd.read_csv(DATA/'crop_recommendation.csv')
    ax = p.groupby('crop').production_t.sum().nlargest(12).sort_values().plot.barh(
        figsize=(9, 5), color='#28734b', title='Synthetic production by crop (tonnes)')
    ax.set_xlabel('Tonnes')
    plt.tight_layout()
    plt.savefig(OUT/'production_by_crop.png', dpi=140)
    plt.close()
    ax = p.groupby('season').production_t.sum().plot.bar(
        figsize=(7, 4), color='#3b9b65', title='Synthetic seasonal production')
    ax.set_ylabel('Tonnes')
    plt.tight_layout()
    plt.savefig(OUT/'production_by_season.png', dpi=140)
    plt.close()
    ax = w.groupby('month').rainfall_mm.mean().plot.line(marker='o', figsize=(
        8, 4), color='#28734b', title='Synthetic monthly rainfall pattern')
    ax.set_ylabel('Mean rainfall (mm)')
    plt.tight_layout()
    plt.savefig(OUT/'monthly_rainfall.png', dpi=140)
    plt.close()
    corr = r.select_dtypes('number').corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap='YlGn', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=75)
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    fig.colorbar(im, ax=ax)
    ax.set_title('Crop recommendation feature correlation')
    fig.tight_layout()
    fig.savefig(OUT/'recommendation_correlations.png', dpi=140)
    plt.close(fig)
    print(f'Generated four synthetic EDA charts in {OUT}')


if __name__ == '__main__':
    main()
