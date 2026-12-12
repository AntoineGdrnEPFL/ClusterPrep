#!/usr/bin/env python3
"""Strict matched-test analysis; descriptive summaries only, no significance tests."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from controlled_de_nde import PARTS, MODELS, read, require, scientific, membership, validate, verify_artifacts


def collect(protocol_dir, result_roots, project, run_map=None):
    from dataclasses import asdict
    from clusterprep.training import ExperimentConfig
    from clusterprep.models import _list_models_with_scattering
    verify_artifacts(protocol_dir)
    protocol = read(protocol_dir/'protocol.json')
    samples = protocol['samples']
    candidates = {}
    for root in result_roots:
        for file in root.rglob('config.json'):
            metadata = read(file)
            if 'config' in metadata and isinstance(metadata['config'], dict):
                candidates.setdefault(metadata['config'].get('name'), set()).add(file.parent.resolve())
    rows, predictions = [], []
    for entry in protocol['runs']:
        model, mode, fold = (entry[k] for k in ('model', 'mode', 'fold'))
        expected = read(protocol_dir/entry['config'])['experiments'][0]
        if run_map and entry['job_id'] in run_map:
            directory = Path(run_map[entry['job_id']]).resolve()
        elif entry['reused_run']:
            directory = project/entry['reused_run']
        else:
            matches = candidates.get(expected['name'], set())
            require(len(matches) == 1, f"Need exactly one run for {entry['job_id']}, found {len(matches)}; use --run-map for retries")
            directory = next(iter(matches))
        require(read(directory/'status.json')['status'] == 'completed', f'Incomplete run: {directory}')
        metadata = read(directory/'config.json')
        actual = asdict(ExperimentConfig(**metadata['config']))
        require(actual['mode'] == mode and (actual['name'] == expected['name'] or bool(entry['reused_run'])), 'Wrong run identity')
        effective = dict(expected)
        # Existing trainer disables MixUp for precomputed scattering before saving.
        if effective['model'] in _list_models_with_scattering():
            effective['use_mixup'] = False
        require(scientific(actual) == scientific(effective), f'Hyperparameter drift: {directory}')
        require(metadata['class_names'] == ['DE', 'NDE'], 'Label convention changed')
        if not entry['reused_run']:
            require(metadata.get('library_source_sha256') == protocol['current_library_source_sha256'], 'Training source changed after preparation')
        saved = read(directory/'splits.json')
        planned = protocol['folds'][fold][mode]
        require(membership(saved) == membership(planned), f'Unexpected training/validation/test membership: {directory}')
        validate(saved, samples, set().union(*membership(planned)))
        frame = pd.read_csv(directory/'test_predictions.csv')
        require(len(frame) == len(planned['test']) and set(frame['key']) == set(planned['test']), 'Test predictions missing, duplicated or unexpected')
        require(not frame.cluster_id.duplicated().any(), 'Repeated test parent cluster')
        for item in frame.to_dict('records'):
            sample = samples[item['key']]
            require(item['cluster_id'] == sample['cluster_id'], 'Prediction parent mismatch')
            require(item['label'] == ['DE', 'NDE'].index(sample['label']), 'Changed test label')
            require(item['prediction'] in (0, 1), 'Invalid prediction')
            require(str(item['has_chandra']).lower() in ('true', '1'), 'Nonpaired test observation')
        probabilities = frame[['probability_DE', 'probability_NDE']].to_numpy()
        require(np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
                and np.allclose(probabilities.sum(axis=1), 1, atol=1e-5), 'Invalid probabilities')
        rows.append({'model': model, 'architecture': MODELS[model], 'mode': mode, 'fold': fold,
                     'macro_f1': f1_score(frame.label, frame.prediction, average='macro', labels=[0, 1], zero_division=0),
                     **{f'n_{p}': len(planned[p]) for p in PARTS}, 'run': str(directory)})
        predictions.append(frame.assign(model=model, mode=mode, fold=fold, run=str(directory)))
    metrics, oof = pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)
    require(len(metrics) == 60, 'All six architectures and five paired comparisons are required')
    for _, group in oof.groupby(['model', 'mode']):
        require(len(group) == 85 and group.cluster_id.nunique() == 85, 'OOF coverage must be exactly 85 unique paired clusters')
    return metrics, oof


def export(metrics, oof, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    require(not output.exists(), 'Analysis output exists; choose a fresh directory')
    output.mkdir(parents=True)
    metrics.to_csv(output/'fold_metrics.csv', index=False)
    oof.to_csv(output/'out_of_fold_predictions.csv', index=False)
    oof[['fold', 'key', 'cluster_id', 'label']].drop_duplicates().sort_values(['fold', 'cluster_id']).to_csv(output/'test_clusters.csv', index=False)
    delta = metrics.pivot(index=['model', 'fold'], columns='mode', values='macro_f1').reset_index()
    delta['difference'] = delta.multimodal - delta.pair
    delta.to_csv(output/'paired_differences.csv', index=False)
    summary = metrics.groupby(['model', 'mode']).macro_f1.agg(['count', 'mean', 'std']).reset_index()
    summary.to_csv(output/'summary.csv', index=False)
    delta_summary = delta.groupby('model').difference.agg(['count', 'mean', 'std']).reset_index()
    delta_summary.to_csv(output/'difference_summary.csv', index=False)
    tex = [r'\begin{table}', r'\centering',
           r'\caption{DE/NDE macro-F1 on identical paired test clusters. Mean $\pm$ sample standard deviation across five folds; $\Delta$ is multimodal minus paired. Descriptive variability only; no significance test.}',
           r'\label{tab:controlled-de-nde}', r'\begin{tabular}{lccc}', r'\hline',
           r'Architecture & Paired & Multimodal & $\Delta$ \\', r'\hline']
    for model, name in MODELS.items():
        values = []
        for mode in ('pair', 'multimodal'):
            row = summary[(summary.model == model) & (summary['mode'] == mode)].iloc[0]
            values.append(f"${row['mean']:.3f} \\pm {row['std']:.3f}$")
        row = delta_summary[delta_summary.model == model].iloc[0]
        values.append(f"${row['mean']:+.3f} \\pm {row['std']:.3f}$")
        tex.append(name + ' & ' + ' & '.join(values) + r' \\')
    tex += [r'\hline', r'\end{tabular}', r'\end{table}']
    (output/'table4.tex').write_text('\n'.join(tex)+'\n')
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    for ax, (model, name) in zip(axes.flat, MODELS.items()):
        data = delta[delta.model == model].sort_values('fold')
        for row in data.itertuples():
            ax.plot([0, 1], [row.pair, row.multimodal], 'o-', alpha=.65, label=f'Fold {row.fold}')
        ax.plot([0, 1], [data.pair.mean(), data.multimodal.mean()], 'kD--', linewidth=2, label='Fold mean')
        ax.set(title=name, xticks=[0, 1], xticklabels=['Paired', 'Multimodal'], ylim=(0, 1), ylabel='Macro-F1')
        ax.grid(axis='y', alpha=.2)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle('Identical paired test clusters; lines connect the same fold')
    fig.tight_layout()
    for extension in ('pdf', 'png'):
        fig.savefig(output/f'figure5.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    (output/'statistical_assessment.md').write_text(
        'The corrected resampled t-test is not used. Its usual test/train-ratio correction '
        'does not justify the covariance of differences between learners trained on unequal '
        'populations: the paired strategy uses 49–55 training clusters and the multimodal '
        'strategy uses 136–152. Radio-only observations recur across folds, and validation '
        'composition also differs. Neither the paired ratio, the multimodal ratio nor their '
        'average supplies a derived correction for this design. Five overlapping CV fits '
        'are not five independent experiments; four nominal degrees of freedom provide '
        'little evidence about the sampling distribution of macro-F1 differences. '
        'Reported SDs describe fold variation, not standard errors or confidence intervals. '
        'No p-values, significance claims, corrected intervals or substitute naive t-tests '
        'are produced. More independent repetitions with prespecified inference, or an '
        'independent external test cohort, would be needed for a defensible inferential claim. '
        'The estimand includes adding radio-only validation data and the resulting model '
        'selection changes, not only adding training observations.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--results', type=Path, nargs='+', required=True)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run-map', type=Path, help='Explicit job_id -> absolute run directory for selected retries')
    args = p.parse_args()
    metrics, oof = collect(args.protocol, args.results, args.project, read(args.run_map) if args.run_map else None)
    export(metrics, oof, args.output)
    print(f'Validated and exported 30 matched fold comparisons to {args.output}')


if __name__ == '__main__':
    main()
