"""Windows-friendly one-command AgroVision startup."""
from pathlib import Path
import sys
import subprocess
import importlib.util
import os
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
REQUIRED = ['fastapi', 'uvicorn', 'pandas', 'numpy',
            'sklearn', 'multipart', 'PIL', 'requests']


def project_virtualenv_python():
    """Return the interpreter inside the project-local virtual environment."""
    executable = 'python.exe' if os.name == 'nt' else 'python'
    scripts_dir = 'Scripts' if os.name == 'nt' else 'bin'
    return ROOT/'.venv'/scripts_dir/executable


def needs_project_venv_handoff(current_python, project_python):
    current = os.path.normcase(os.path.abspath(str(current_python)))
    target = os.path.normcase(os.path.abspath(str(project_python)))
    return current != target


def main():
    project_python = project_virtualenv_python()
    if project_python.is_file() and needs_project_venv_handoff(
            sys.executable, project_python):
        print(f'Switching to AgroVision virtual environment: {project_python}',
              flush=True)
        result = subprocess.run(
            [str(project_python), str(ROOT/'run.py'), *sys.argv[1:]],
            cwd=ROOT, env=os.environ.copy())
        raise SystemExit(result.returncode)

    if sys.version_info < (3, 10):
        raise SystemExit(
            'AgroVision requires Python 3.10 or newer (recommended: Python 3.11).')
    missing = [m for m in REQUIRED if importlib.util.find_spec(m) is None]
    if missing:
        print('Missing dependencies:', ', '.join(missing))
        print('Install them with: python -m pip install -r requirements.txt')
        raise SystemExit(1)
    missing_disease = [name for name in ('torch', 'torchvision')
                       if importlib.util.find_spec(name) is None]
    if missing_disease:
        print('Disease image model unavailable; missing: '+', '.join(missing_disease),
              flush=True)
        print(r'Install with: .\.venv\Scripts\python.exe -m pip install -r requirements-disease.txt',
              flush=True)
    for d in ('data/synthetic', 'data/real', 'models', 'notebooks', 'reports/figures', 'reports/model_evaluation', 'uploads', 'logs', 'tests'):
        (ROOT/d).mkdir(parents=True, exist_ok=True)
    if not (ROOT/'data/synthetic/crop_production.csv').exists():
        subprocess.run([sys.executable, str(
            ROOT/'scripts/generate_datasets.py')], check=True, cwd=ROOT)
    result = subprocess.run([sys.executable, str(
        ROOT/'scripts/validate_datasets.py')], cwd=ROOT)
    if result.returncode:
        raise SystemExit(
            'Dataset validation failed; see reports/dataset_validation_report.txt')
    print('Dataset validation passed.', flush=True)
    india_map = ROOT/'frontend/india_crop_map.html'
    india_boundaries = ROOT/'frontend/india_district_boundaries.geojson.gz'
    india_apy = ROOT/'frontend/india_district_apy_2024_25.json.gz'
    if not india_map.exists() or not india_boundaries.exists() or not india_apy.exists():
        subprocess.run([sys.executable, str(
            ROOT/'scripts/india_crop_map_generator.py')], check=True, cwd=ROOT)
    if not (ROOT/'reports/figures/production_by_crop.png').exists():
        subprocess.run([sys.executable, str(
            ROOT/'scripts/generate_figures.py')], check=True, cwd=ROOT)
    print('Report figures ready.', flush=True)
    db = ROOT/'data/agrovision.sqlite'
    import sqlite3
    with sqlite3.connect(db) as con:
        con.execute(
            'CREATE TABLE IF NOT EXISTS activity (id INTEGER PRIMARY KEY, action TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)')
    print('SQLite initialized.', flush=True)
    host = os.environ.get('AGROVISION_HOST', '127.0.0.1')
    # Managed app hosts (including Render) inject PORT at runtime. Keep the
    # existing local AGROVISION_PORT override for developers.
    port = int(os.environ.get('PORT', os.environ.get('AGROVISION_PORT', '8000')))
    print(
        f'AgroVision is ready at http://{host}:{port}  |  API docs: http://{host}:{port}/docs', flush=True)
    import uvicorn
    uvicorn.run('backend.app:app', host=host, port=port, reload=False)


if __name__ == '__main__':
    main()
