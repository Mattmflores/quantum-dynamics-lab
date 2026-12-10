"""Backfill thesis research artifacts without training ML models or rewriting Data/.
Run in the original quantum-dynamics environment after installing the reviewed notebook.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--notebook', type=Path, default=None)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    notebook = (args.notebook.expanduser().resolve() if args.notebook else
                root / 'Research' / 'SingleQubitDynamics.ipynb')
    assert (root / '.git').exists() and (root / 'Research').is_dir(), 'Not a project repository'
    nb = json.loads(notebook.read_text(encoding='utf-8'))
    cells = nb['cells']
    assert len(cells) >= 63 and 'export_research_table' in ''.join(cells[12]['source']), 'Install the reviewed notebook first.'
    metadata = json.loads((root / 'Data' / 'dataset_metadata.json').read_text())
    originals, hashes, summary = {}, {}, []
    for key, entry in metadata['datasets'].items():
        p = root / 'Data' / entry['filename']
        hashes[p] = checksum(p)
        assert hashes[p] == entry['sha256'], f'Dataset checksum mismatch: {p.name}'
        df = pd.read_csv(p, float_precision='round_trip')
        assert len(df) == entry['observations'] and df['trajectory_id'].nunique() == entry['trajectories']
        originals[key] = df
        summary.append({'Dataset': key.capitalize(), 'Filename': p.name, 'Observations': len(df), 'Variables': len(df.columns), 'File Size (MiB)': p.stat().st_size / 1024**2, 'Reload Validation': True})
    assert set(originals) == {'training', 'validation', 'testing'}
    print('Original dataset checksums verified. No data files will be rewritten.')
    generation_duration = float('nan')
    for output in cells[29].get('outputs', []):
        text = ''.join(output.get('data', {}).get('text/plain', ''))
        m = re.search(r'Generation duration \(seconds\)\s+([\d.]+)', text)
        if m:
            generation_duration = float(m.group(1))
            break
    if not np.isfinite(generation_duration):
        print('Original generation time not available; it will be blank in the summary CSV.')
    # Use archived dataset membership, not a new random split.
    membership_path = root / 'Results/05_MachineLearning/27_learning_curve_subset_membership.csv'
    membership = pd.read_csv(membership_path)
    train = originals['training']
    pairs, inverse = np.unique(train[['g','delta']].to_numpy(), axis=0, return_inverse=True)
    assert len(pairs) == 625
    groups = np.random.default_rng(42).permutation(len(pairs))[inverse.ravel()]
    distribution = []
    for (rep, count), subset in membership.groupby(['Repetition', 'Training Trajectories']):
        ids = subset['Optimization Group ID'].to_numpy()
        mask = np.isin(groups, ids)
        assert len(np.unique(ids)) == count and int(mask.sum()) == count * 101
        for f, col in [(99.9,'rwa_acceptable_99_9'), (99.0,'rwa_acceptable_99'), (95.0,'rwa_acceptable_95')]:
            labels = train.loc[mask, col].to_numpy(dtype=int)
            assert set(np.unique(labels)) == {0,1}
            distribution.append({'Repetition':rep,'Training Trajectories':count,'Required Fidelity (%)':f,'Acceptable':int(labels.sum()),'Unacceptable':int(len(labels)-labels.sum())})
    class_df = pd.DataFrame(distribution)
    assert len(class_df) == 30
    # All computations and figures are first written to a temporary repository.
    # The main repository is updated only after every validation passes.
    old_cwd = Path.cwd()
    original_show = plt.show
    plt.show = lambda *a, **kw: plt.close('all')
    with tempfile.TemporaryDirectory(prefix='quantum_exports_') as temp:
        scratch = Path(temp)
        (scratch / '.git').mkdir()
        (scratch / 'Research').mkdir()
        ns = {'__name__':'__main__', 'display':lambda *a, **kw: None,
              '_archived_data': originals, '_archived_generation_duration': generation_duration,
              '_archived_summary': summary}
        try:
            os.chdir(scratch / 'Research')
            for i, cell in enumerate(cells[:44], 1):
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                if i == 30:
                    a = source.index('# Generate the primary computational dataset')
                    b = source.index('# Preliminary dataset validation', a)
                    source = source[:a] + 'quantum_df = _archived_data["training"].copy()\ngeneration_duration = _archived_generation_duration\n\n' + source[b:]
                if i == 32:
                    a = source.index('# Primary structured dataset reserved for training')
                    b = source.index('# 3. Supplementary Dataset Validation', a)
                    source = source[:a] + 'training_df = quantum_df.copy()\nvalidation_df = _archived_data["validation"].copy()\ntest_df = _archived_data["testing"].copy()\n\n' + source[b:]
                if i == 33:
                    # Feature definitions are needed downstream; dataset exports are already verified.
                    a = source.index('BASE_FEATURES =')
                    b = source.index('# 4. Construct Reproducibility Metadata', a)
                    source = source[a:b] + '\nexport_research_table(pd.DataFrame(_archived_summary), "03_Dataset", "10_dataset_export_summary.csv")\n'
                print(f'Backfilling cell {i}...', flush=True)
                exec(compile(source, f'notebook_cell_{i}', 'exec'), ns)
            ns['export_research_table'](class_df, '05_MachineLearning', '33_learning_curve_class_distributions.csv')
            # Original data are read-only. Validate integrity again before writing exports.
            assert all(checksum(p) == h for p,h in hashes.items())
            new_figures = list((scratch / 'Figures').glob('*/*.png'))
            new_tables = list((scratch / 'Results').glob('*/*.csv'))
            early_figures = [p for p in new_figures if p.parent.name in ('01_Analytical','02_Numerical','03_Dataset')]
            assert len(early_figures) == 15, f'Expected 15 early figures, found {len(early_figures)}'
            corrected_plot = scratch / 'Figures/04_EDA/04_analytical_approximation_error_boxplots.png'
            assert corrected_plot.is_file()
            # Keep the existing EDA figures except for the corrected nonnegative error plot.
            # Copy all newly requested tables and the early/updated figures.
            copied, skipped = [], []
            for p in sorted(new_figures + new_tables):
                rel = p.relative_to(scratch)
                dst = root / rel
                if dst.exists() and p != corrected_plot:
                    skipped.append(str(rel))
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                copied.append(str(rel))
            # Refresh only the one changed inline plot, preserving all original ML outputs.
            # The original rendered PNG is the fourth figure in cell 37.
            images = [o for o in cells[36].get('outputs', []) if 'image/png' in o.get('data', {})]
            if len(images) == 5:
                images[3]['data']['image/png'] = base64.b64encode(corrected_plot.read_bytes()).decode('ascii')
                notebook.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
                print('Corrected embedded EDA boxplot in the notebook.')
            print('\nBackfill completed successfully.')
            print(f'New/updated files: {len(copied)}; existing files retained: {len(skipped)}')
            print('\n'.join(copied))
            print('Original datasets unchanged; no machine learning models retrained or modified.')
        finally:
            os.chdir(old_cwd)
            plt.show = original_show


if __name__ == '__main__':
    main()
