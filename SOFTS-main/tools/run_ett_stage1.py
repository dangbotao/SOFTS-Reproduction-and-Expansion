from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_suite import load_main_specs  # noqa: E402

ETT_DATASETS = {'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'}
STAGE1_HORIZONS = {96, 336}
DEFAULT_SEEDS = [2021, 2022, 2023]


@dataclass(frozen=True)
class Scheme:
    key: str
    label: str
    overrides: tuple[tuple[str, Any], ...]
    bootstrap_from_main: bool = False


SCHEMES = [
    Scheme('original', 'Original SOFTS', tuple(), bootstrap_from_main=True),
    Scheme('gated_star', 'Gated-STAR', (('scheme_name', 'gated_star'), ('gate_mode', 'vector'))),
    Scheme(
        'consistent_pooling',
        'Consistent-Pooling STAR',
        (('scheme_name', 'consistent_pooling'), ('star_pooling', 'expectation')),
    ),
    Scheme(
        'gated_consistent_pooling',
        'Gated-STAR + Consistent-Pooling',
        (('scheme_name', 'gated_consistent_pooling'), ('gate_mode', 'vector'), ('star_pooling', 'expectation')),
    ),
    Scheme(
        'multi_core_routed',
        'Multi-Core Routed STAR',
        (('scheme_name', 'multi_core_routed'), ('num_cores', 4), ('core_topk', 2)),
    ),
    Scheme(
        'multi_scale_patch',
        'Multi-Scale Patch-SOFTS',
        (('scheme_name', 'multi_scale_patch'), ('embedding_mode', 'multi_scale_patch'), ('patch_sizes', '8,16,24')),
    ),
    Scheme(
        'decomposition',
        'Decomposition-SOFTS',
        (('scheme_name', 'decomposition'), ('decomposition_mode', 'moving_avg')),
    ),
    Scheme(
        'hierarchical_star',
        'Hierarchical STAR',
        (('scheme_name', 'hierarchical_star'), ('hierarchical_groups', 4)),
    ),
    Scheme(
        'block_attnres',
        'Block AttnRes-SOFTS',
        (('scheme_name', 'block_attnres'), ('depth_aggregation', 'attn'), ('e_layers', 6)),
    ),
]


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT)).replace('\\', '/')
    except ValueError:
        return str(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        return None


def slugify(value: str) -> str:
    return value.lower().replace('/', '-').replace(' ', '_')


def stage1_specs():
    specs = []
    for spec in load_main_specs():
        if spec.dataset in ETT_DATASETS and spec.horizon in STAGE1_HORIZONS:
            specs.append(spec)
    specs.sort(key=lambda item: (item.dataset, item.horizon))
    return specs


def parse_args():
    parser = argparse.ArgumentParser(description='Run Stage-1 ETT screening schemes for SOFTS.')
    parser.add_argument('--schemes', nargs='*', help='optional scheme keys to run')
    parser.add_argument('--seeds', nargs='*', type=int, default=DEFAULT_SEEDS, help='random seeds to run')
    parser.add_argument('--dry-run', action='store_true', help='print all planned commands without executing them')
    parser.add_argument('--resume', action='store_true', help='skip runs with existing success metrics')
    parser.add_argument('--output-root', default=str(REPO_ROOT / 'suite_results' / 'ett_stage1'),
                        help='artifacts root directory')
    parser.add_argument('--python-executable', default=sys.executable, help='python executable used for child runs')
    parser.add_argument('--summary-only', action='store_true', help='only regenerate the leaderboard/summary')
    parser.add_argument('--bootstrap-original-from-main', action='store_true', default=True,
                        help='reuse existing seed-2021 original SOFTS ETT runs from suite_results/main')
    return parser.parse_args()


def selected_schemes(cli_args) -> list[Scheme]:
    allowed = set(cli_args.schemes or [])
    if not allowed:
        return list(SCHEMES)
    return [scheme for scheme in SCHEMES if scheme.key in allowed]


def metrics_path_for(output_root: Path, scheme: Scheme, base_spec, seed: int) -> Path:
    return output_root / 'metrics' / f'{scheme.key}_{slugify(base_spec.dataset)}_h{base_spec.horizon}_s{seed}.json'


def log_path_for(output_root: Path, scheme: Scheme, base_spec, seed: int) -> Path:
    return output_root / 'logs' / f'{scheme.key}_{slugify(base_spec.dataset)}_h{base_spec.horizon}_s{seed}.log'


def command_for(base_spec, scheme: Scheme, seed: int, python_executable: str, metrics_path: Path) -> list[str]:
    command = [python_executable, '-u', str(CODE_ROOT / 'run.py')]
    for key, value in base_spec.cli_items:
        flag = f'--{key}'
        if value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])
    for key, value in scheme.overrides:
        command.extend([f'--{key}', str(value)])
    command.extend(['--seed', str(seed), '--metrics_path', str(metrics_path)])
    return command


def bootstrap_original_metric(output_root: Path, base_spec, seed: int) -> bool:
    if seed != 2021:
        return False
    source_path = REPO_ROOT / 'suite_results' / 'main' / 'metrics' / f'{slugify(base_spec.dataset)}_h{base_spec.horizon}_stochastic.json'
    source_payload = load_json(source_path)
    if not source_payload or source_payload.get('status') != 'success':
        return False

    dest_path = metrics_path_for(output_root, SCHEMES[0], base_spec, seed)
    payload = dict(source_payload)
    payload['suite'] = 'ett_stage1'
    payload['scheme_key'] = 'original'
    payload['scheme_label'] = 'Original SOFTS'
    payload['seed'] = seed
    payload['bootstrap_source'] = relative_path(source_path)
    config = dict(payload.get('config', {}))
    config['seed'] = seed
    config['scheme_name'] = 'original'
    payload['config'] = config
    write_json(dest_path, payload)
    return True


def execute_run(base_spec, scheme: Scheme, seed: int, cli_args, output_root: Path) -> str:
    metrics_path = metrics_path_for(output_root, scheme, base_spec, seed)
    log_path = log_path_for(output_root, scheme, base_spec, seed)

    existing = load_json(metrics_path)
    if cli_args.resume and existing and existing.get('status') == 'success':
        print(f'[skip] {scheme.key} {base_spec.dataset} h{base_spec.horizon} seed={seed}')
        return 'skipped'

    if scheme.bootstrap_from_main and cli_args.bootstrap_original_from_main and bootstrap_original_metric(output_root, base_spec, seed):
        print(f'[bootstrapped] {scheme.key} {base_spec.dataset} h{base_spec.horizon} seed={seed}')
        return 'success'

    command = command_for(base_spec, scheme, seed, cli_args.python_executable, metrics_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    with log_path.open('w', encoding='utf-8') as log_file:
        log_file.write(subprocess.list2cmdline(command) + '\n\n')
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    duration = time.time() - start_time
    payload = load_json(metrics_path) or {}
    payload.update({
        'suite': 'ett_stage1',
        'scheme_key': scheme.key,
        'scheme_label': scheme.label,
        'seed': seed,
        'dataset': base_spec.dataset,
        'horizon': base_spec.horizon,
        'source_script': base_spec.source_script,
        'command': command,
        'log_path': relative_path(log_path),
        'duration_seconds': round(duration, 3),
        'finished_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
    })
    if result.returncode == 0 and payload.get('status') == 'success':
        write_json(metrics_path, payload)
        print(f'[done] {scheme.key} {base_spec.dataset} h{base_spec.horizon} seed={seed} ({duration:.1f}s)')
        return 'success'

    payload['status'] = 'failed'
    payload['returncode'] = result.returncode
    write_json(metrics_path, payload)
    print(f'[fail] {scheme.key} {base_spec.dataset} h{base_spec.horizon} seed={seed} -> {result.returncode}')
    return 'failed'


def collect_results(output_root: Path, schemes: list[Scheme], base_specs, seeds: list[int]):
    results: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for scheme in schemes:
        for base_spec in base_specs:
            for seed in seeds:
                payload = load_json(metrics_path_for(output_root, scheme, base_spec, seed))
                if payload:
                    results[(scheme.key, base_spec.dataset, base_spec.horizon, seed)] = payload
    return results


def summarise(output_root: Path, schemes: list[Scheme], base_specs, seeds: list[int]) -> dict[str, Any]:
    results = collect_results(output_root, schemes, base_specs, seeds)
    tasks = [(base_spec.dataset, base_spec.horizon, seed) for base_spec in base_specs for seed in seeds]

    rows = []
    for scheme in schemes:
        completed = []
        failed = []
        for dataset, horizon, seed in tasks:
            payload = results.get((scheme.key, dataset, horizon, seed))
            if payload and payload.get('status') == 'success':
                completed.append(payload)
            elif payload and payload.get('status') == 'failed':
                failed.append(f'{dataset}-h{horizon}-s{seed}')

        compared = []
        for payload in completed:
            dataset = payload['dataset']
            horizon = payload['horizon']
            seed = payload['seed']
            original = results.get(('original', dataset, horizon, seed))
            if original and original.get('status') == 'success':
                compared.append((payload, original))

        mse_values = [item['test_metrics']['mse'] for item in completed if 'test_metrics' in item]
        mae_values = [item['test_metrics']['mae'] for item in completed if 'test_metrics' in item]
        avg_mse = statistics.mean(mse_values) if mse_values else None
        avg_mae = statistics.mean(mae_values) if mae_values else None

        if scheme.key == 'original':
            avg_rel_mse_improvement = 0.0 if completed else None
            avg_rel_mae_improvement = 0.0 if completed else None
            win_rate = 0.5 if completed else None
            efficiency_ratio = 1.0 if completed else None
            stability_score = 0.5 if completed else None
            seed_scores = [0.0 for _ in seeds if any(
                (scheme.key, base_spec.dataset, base_spec.horizon, _) in results
                for base_spec in base_specs)]
        else:
            rel_mse = []
            rel_mae = []
            duration_ratios = []
            per_seed_rel = {}
            wins = 0
            for payload, original in compared:
                scheme_mse = payload['test_metrics']['mse']
                scheme_mae = payload['test_metrics']['mae']
                orig_mse = original['test_metrics']['mse']
                orig_mae = original['test_metrics']['mae']
                rel_mse_value = (orig_mse - scheme_mse) / orig_mse
                rel_mae_value = (orig_mae - scheme_mae) / orig_mae
                rel_mse.append(rel_mse_value)
                rel_mae.append(rel_mae_value)
                per_seed_rel.setdefault(payload['seed'], []).append(rel_mse_value)
                if scheme_mse < orig_mse:
                    wins += 1
                scheme_duration = payload.get('duration_seconds')
                original_duration = original.get('duration_seconds')
                if scheme_duration and original_duration:
                    duration_ratios.append(original_duration / scheme_duration)
            avg_rel_mse_improvement = statistics.mean(rel_mse) if rel_mse else None
            avg_rel_mae_improvement = statistics.mean(rel_mae) if rel_mae else None
            win_rate = wins / len(compared) if compared else None
            efficiency_ratio = statistics.mean(duration_ratios) if duration_ratios else None
            seed_scores = [statistics.mean(values) for values in per_seed_rel.values() if values]
            if len(seed_scores) > 1:
                stability_score = 1.0 / (1.0 + statistics.pstdev(seed_scores))
            elif seed_scores:
                stability_score = 0.5
            else:
                stability_score = None

        rows.append({
            'scheme_key': scheme.key,
            'scheme_label': scheme.label,
            'completed_tasks': len(completed),
            'expected_tasks': len(tasks),
            'failed_tasks': failed,
            'avg_mse': avg_mse,
            'avg_mae': avg_mae,
            'avg_rel_mse_improvement': avg_rel_mse_improvement,
            'avg_rel_mae_improvement': avg_rel_mae_improvement,
            'win_rate': win_rate,
            'efficiency_ratio': efficiency_ratio,
            'stability_score': stability_score,
        })

    def normalise(key: str):
        values = [row[key] for row in rows if row[key] is not None]
        if not values:
            return {row['scheme_key']: None for row in rows}
        lo, hi = min(values), max(values)
        if hi - lo < 1e-12:
            return {row['scheme_key']: 1.0 for row in rows}
        return {
            row['scheme_key']: None if row[key] is None else (row[key] - lo) / (hi - lo)
            for row in rows
        }

    rel_norm = normalise('avg_rel_mse_improvement')
    eff_norm = normalise('efficiency_ratio')
    for row in rows:
        win_rate = row['win_rate'] if row['win_rate'] is not None else 0.0
        stability = row['stability_score'] if row['stability_score'] is not None else 0.5
        rel_score = rel_norm[row['scheme_key']] if rel_norm[row['scheme_key']] is not None else 0.0
        eff_score = eff_norm[row['scheme_key']] if eff_norm[row['scheme_key']] is not None else 0.0
        row['final_score'] = 0.55 * rel_score + 0.25 * win_rate + 0.10 * stability + 0.10 * eff_score

    rows.sort(key=lambda item: item['final_score'], reverse=True)
    summary = {
        'suite': 'ett_stage1',
        'generated_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        'schemes': [scheme.key for scheme in schemes],
        'datasets': sorted({base_spec.dataset for base_spec in base_specs}),
        'horizons': sorted({base_spec.horizon for base_spec in base_specs}),
        'seeds': seeds,
        'completed_specs': sum(1 for payload in results.values() if payload.get('status') == 'success'),
        'failed_specs': [key for key, payload in results.items() if payload.get('status') == 'failed'],
        'rows': rows,
    }

    summary_json = output_root / 'summary.json'
    write_json(summary_json, summary)

    lines = [
        '# ETT Stage-1 Scheme Ranking',
        '',
        f"- Completed runs: {summary['completed_specs']}",
        f"- Failed runs: {len(summary['failed_specs'])}",
        f"- Datasets: {', '.join(summary['datasets'])}",
        f"- Horizons: {', '.join(str(horizon) for horizon in summary['horizons'])}",
        f"- Seeds: {', '.join(str(seed) for seed in seeds)}",
        '',
        '| Rank | Scheme | Done | Avg MSE | Avg MAE | Avg Rel MSE vs Original | Win-rate | Speed Ratio | Score |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for index, row in enumerate(rows, start=1):
        avg_mse_text = 'n/a' if row['avg_mse'] is None else f"{row['avg_mse']:.6f}"
        avg_mae_text = 'n/a' if row['avg_mae'] is None else f"{row['avg_mae']:.6f}"
        avg_rel_text = 'n/a' if row['avg_rel_mse_improvement'] is None else f"{row['avg_rel_mse_improvement']:.4%}"
        win_rate_text = 'n/a' if row['win_rate'] is None else f"{row['win_rate']:.2%}"
        efficiency_text = 'n/a' if row['efficiency_ratio'] is None else f"{row['efficiency_ratio']:.3f}"
        lines.append(
            f"| {index} | {row['scheme_label']} | {row['completed_tasks']}/{row['expected_tasks']} | "
            f"{avg_mse_text} | "
            f"{avg_mae_text} | "
            f"{avg_rel_text} | "
            f"{win_rate_text} | "
            f"{efficiency_text} | "
            f"{row['final_score']:.4f} |"
        )
    lines.append('')
    if summary['failed_specs']:
        lines.append('## Failed Runs')
        lines.append('')
        for item in summary['failed_specs']:
            lines.append(f'- {item}')
        lines.append('')

    (output_root / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def main():
    cli_args = parse_args()
    output_root = Path(cli_args.output_root).resolve()
    base_specs = stage1_specs()
    schemes = selected_schemes(cli_args)

    if cli_args.summary_only:
        summarise(output_root, schemes, base_specs, cli_args.seeds)
        return 0

    plan = [(scheme, base_spec, seed) for scheme in schemes for base_spec in base_specs for seed in cli_args.seeds]
    if cli_args.dry_run:
        print(f'Stage-1 ETT screening: {len(plan)} planned runs')
        for index, (scheme, base_spec, seed) in enumerate(plan, start=1):
            if scheme.bootstrap_from_main and cli_args.bootstrap_original_from_main and seed == 2021:
                print(f'[{index:03d}/{len(plan):03d}] {scheme.key} {base_spec.dataset} h{base_spec.horizon} s{seed} :: bootstrap from main')
            else:
                command = command_for(base_spec, scheme, seed, cli_args.python_executable, metrics_path_for(output_root, scheme, base_spec, seed))
                print(f'[{index:03d}/{len(plan):03d}] {scheme.key} {base_spec.dataset} h{base_spec.horizon} s{seed} :: {subprocess.list2cmdline(command)}')
        return 0

    counts = {'success': 0, 'failed': 0, 'skipped': 0}
    for scheme, base_spec, seed in plan:
        status = execute_run(base_spec, scheme, seed, cli_args, output_root)
        counts[status] += 1

    summary = summarise(output_root, schemes, base_specs, cli_args.seeds)
    print(
        f"Stage-1 ETT screening finished: success={counts['success']}, failed={counts['failed']}, "
        f"skipped={counts['skipped']}. Summary: {relative_path(output_root / 'summary.md')}"
    )
    return 1 if summary['failed_specs'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
