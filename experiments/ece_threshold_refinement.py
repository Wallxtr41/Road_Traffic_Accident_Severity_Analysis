"""Compare balanced-model thresholds on saved development OOF predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def metrics(rows, threshold):
    tp = fp = fn = tn = 0
    for row in rows:
        positive = row['target'] == 'Serious'
        predicted = float(row['p_serious']) >= threshold
        tp += positive and predicted
        fp += not positive and predicted
        fn += positive and not predicted
        tn += not positive and not predicted
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    negative_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return dict(precision=precision, recall=recall, f1=f1,
                macro_f1=(f1 + negative_f1) / 2,
                predicted_positive_share=(tp + fp) / len(rows),
                TP=tp, FP=fp, FN=fn, TN=tn)


def run(oof_path, split_path, out, recall_target=0.6):
    if not 0 < recall_target <= 1:
        raise ValueError('Recall target must be in (0, 1].')
    candidate = 'CART_gini_ccp_0p001'
    rows = [r for r in read_rows(oof_path)
            if r['method'] == 'balanced' and r['candidate'] == candidate]
    development = {r['row_id']: r for r in read_rows(split_path)
                   if r['partition'] == 'development'}
    if not rows or len(rows) != len(development):
        raise ValueError('Expected exactly one prediction per development row.')
    if len({r['row_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate development predictions.')
    if {r['row_id'] for r in rows} != set(development):
        raise ValueError('OOF membership differs from the shared development split.')
    for row in rows:
        expected = development[row['row_id']]
        if row['target'] != expected['target'] or row['fold'] != expected['inner_fold']:
            raise ValueError('OOF target or fold differs from the shared split.')
        if row['target'] not in {'Slight', 'Serious'} or not 0 <= float(row['p_serious']) <= 1:
            raise ValueError('Invalid target or probability.')
    folds = [[r for r in rows if r['fold'] == fold] for fold in sorted({r['fold'] for r in rows})]
    if len(folds) != 10:
        raise ValueError('Expected ten shared development folds.')
    reference = metrics(rows, 0.5)
    if tuple(reference[k] for k in ['TP', 'FP', 'FN', 'TN']) != (709, 2569, 812, 5762):
        raise ValueError('The 0.5 reference differs from the reviewed PR #8 results.')
    table = []
    for integer in range(400, 601, 5):
        threshold = integer / 1000
        row = dict(threshold=threshold, **metrics(rows, threshold))
        fold_results = [metrics(fold, threshold) for fold in folds]
        for key in ['precision', 'recall', 'f1']:
            row[key + '_fold_mean'] = mean(r[key] for r in fold_results)
            row[key + '_fold_std'] = stdev(r[key] for r in fold_results)
        table.append(row)
    feasible = [r for r in table if r['recall'] >= recall_target]
    chosen = max(feasible, key=lambda r: (r['precision'], r['f1'], r['threshold'])) if feasible else None
    best_f1 = max(table, key=lambda r: (r['f1'], r['precision'], r['threshold']))
    config = dict(source_pr=8, source_commit='bc659500d4dc2cc966b6028b54bb497bbaae8196',
                  candidate=candidate, method='balanced', positive_class='Serious + Fatal',
                  development_rows=len(rows), positive_rows=sum(r['target'] == 'Serious' for r in rows),
                  grid=dict(start=0.4, end=0.6, step=0.005), recall_target=recall_target,
                  target_status='Exploratory example, subject to team agreement',
                  rule='Highest pooled precision meeting recall target, then F1, then higher threshold',
                  selected_under_example_rule=chosen, best_f1_in_grid=best_f1,
                  input_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for name, path in [('oof', oof_path), ('split', split_path)]})
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'threshold_table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (out / 'experiment_config.json').write_text(json.dumps(config, indent=2) + '\n')
    selected = [r for r in table if r['threshold'] in [0.4, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55, 0.575, 0.6]]
    if chosen and chosen not in selected:
        selected.append(chosen)
    if best_f1 not in selected:
        selected.append(best_f1)
    selected.sort(key=lambda r: r['threshold'])
    lines = ['# Balanced-model threshold refinement', '',
             'Development OOF predictions from PR #8, commit bc659500d4dc2cc966b6028b54bb497bbaae8196.',
             'Model CART_gini_ccp_0p001 uses balanced class weights. The grid covers 0.400 to 0.600 in steps of 0.005.',
             'All 9,852 row IDs, labels and fold assignments match the shared development split.',
             'The 0.5 confusion matrix reproduces PR #8 exactly. Saved OOF probabilities are reused.', '',
             '| Threshold | Precision | Recall | F1 | TP | FP | FN |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for row in selected:
        lines.append('| {threshold:.3f} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {TP} | {FP} | {FN} |'.format(**row))
    lines += ['', '## Exploratory selection', '',
              'A recall target of {:.0%} is an example for discussion with the team.'.format(recall_target)]
    if chosen:
        lines.append('The highest precision satisfying that target within this grid occurs at threshold {threshold:.3f}, with precision {precision:.4f}, recall {recall:.4f} and F1 {f1:.4f}.'.format(**chosen))
    else:
        lines.append('No threshold in this grid satisfies the example recall target.')
    lines += ['The highest pooled F1 in this grid occurs at threshold {threshold:.3f}, with F1 {f1:.4f}.'.format(**best_f1), '',
              'These development scores support threshold selection. The final holdout supplies the performance estimate after the team fixes the operating point.',
              'Weighted tree probabilities depend on class weighting. Threshold choice represents a precision/recall tradeoff.',
              'The CSV also records fold means and standard deviations. The table above uses pooled OOF metrics.', '',
              '## Reproduce', '', '```bash',
              'python experiments/ece_threshold_refinement.py --oof outputs/irem_imbalance_threshold_v2/development_oof_predictions.csv --split outputs/ece_shared_split_v1/splits.csv --out outputs/ece_threshold_refinement_v1',
              '```', '', 'The source OOF file is supplied by PR #8. Use a fresh output directory for each run.']
    (out / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oof', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--recall-target', type=float, default=0.6)
    args = parser.parse_args()
    run(args.oof, args.split, args.out, args.recall_target)
