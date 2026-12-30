from decimal import Decimal, ROUND_HALF_UP


def parse_scores(path):
    values = {}
    with path.open() as stream:
        for line in stream:
            key, _, value = line.partition(':')
            if value.strip():
                values[key.strip()] = Decimal(value.strip())
    return values


def rounded(value, places, scale=1, compact=False):
    quantum = Decimal(1).scaleb(-places)
    result = format((value * scale).quantize(quantum, rounding=ROUND_HALF_UP), 'f')
    return result.rstrip('0').rstrip('.') if compact else result


def format_score_row(dataset, scores):
    joint_key = 'xyz_al' if dataset == 'freihand' else 'xyz_procrustes_al'
    row = [rounded(scores[f'{joint_key}_mean3d'], 2, scale=10),
           rounded(scores['mesh_al_mean3d'], 2, scale=10)]
    if dataset != 'freihand':
        row = [rounded(scores[f'{joint_key}_auc3d'], 3, compact=True), row[0],
               rounded(scores['mesh_al_auc3d'], 3, compact=True), row[1]]
    row.extend(rounded(scores[f'f_al_score_{threshold}'], 3, compact=True) for threshold in (5, 15))
    return '\t'.join(row)


def write_score_row(dataset, output_dir):
    scores = parse_scores(output_dir / 'scores.txt')
    row = format_score_row(dataset, scores)
    (output_dir / 'score_print.txt').write_text(row + '\n')
    print(f'{dataset}: {row}', flush=True)
