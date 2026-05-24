from __future__ import annotations

import argparse
import json
import shlex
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

from reference_tables import (  # noqa: E402
    MAIN_DATASET_ORDER,
    MODE_LABELS,
    TABLE2_AVG,
    TABLE3_AVG,
    TABLE3_DATASETS,
    TABLE6_SOFTS,
    TABLE9_ROBUSTNESS,
)

DEFAULT_EFFECTIVE_ARGS = {
    'task_name': 'long_term_forecast',
    'is_training': 1,
    'features': 'M',
    'target': 'OT',
    'freq': 'h',
    'checkpoints': './checkpoints/',
    'seq_len': 96,
    'label_len': 48,
    'seasonal_patterns': 'Monthly',
    'd_layers': 1,
    'moving_avg': 25,
    'factor': 1,
    'distil': True,
    'dropout': 0.0,
    'embed': 'timeF',
    'activation': 'gelu',
    'output_attention': False,
    'attention_type': 'full',
    'use_norm': 1,
    'num_workers': 4,
    'itr': 1,
    'train_epochs': 20,
    'batch_size': 32,
    'patience': 3,
    'learning_rate': 0.0001,
    'des': 'test',
    'loss': 'MSE',
    'lradj': 'type1',
    'use_amp': False,
    'use_gpu': True,
    'gpu': 0,
    'use_multi_gpu': False,
    'devices': '0,1,2,3',
    'save_model': False,
    'interaction_mode': 'star',
    'star_pooling': 'stochastic',
    'metrics_path': '',
}

INT_KEYS = {
    'is_training', 'seq_len', 'label_len', 'pred_len', 'enc_in', 'dec_in', 'c_out', 'd_model',
    'd_core', 'e_layers', 'd_layers', 'd_ff', 'moving_avg', 'factor', 'use_norm', 'num_workers',
    'itr', 'train_epochs', 'batch_size', 'patience', 'gpu'
}
FLOAT_KEYS = {'dropout', 'learning_rate'}
TRUE_FLAG_KEYS = {'output_attention', 'use_multi_gpu', 'save_model', 'use_amp'}
STORE_FALSE_FLAG_KEYS = {'distil'}
MODE_ORDER = ['ci', 'mean', 'max', 'weighted', 'stochastic']


@dataclass
class RunSpec:
    suite: str
    dataset: str
    horizon: int
    mode_key: str
    interaction_mode: str
    star_pooling: str
    cli_items: list[tuple[str, Any]]
    effective_args: dict[str, Any]
    source_script: str

    @property
    def key(self) -> tuple[str, int, str]:
        return self.dataset, self.horizon, self.mode_key

    @property
    def slug(self) -> str:
        return f'{self.dataset.lower()}_h{self.horizon}_{self.mode_key}'.replace('/', '-')

    @property
    def display_mode(self) -> str:
        return MODE_LABELS.get(self.mode_key, self.mode_key)


def parse_cli_items(script_path: Path) -> list[list[tuple[str, Any]]]:
    commands: list[list[tuple[str, Any]]] = []
    current_tokens: list[str] = []
    collecting = False
    shell_vars: dict[str, str] = {}

    def finalize_current() -> None:
        nonlocal current_tokens, collecting
        if not current_tokens:
            collecting = False
            return
        items: list[tuple[str, Any]] = []
        i = 0
        while i < len(current_tokens):
            token = current_tokens[i]
            if not token.startswith('--'):
                raise ValueError(f'Unexpected token {token!r} in {script_path}')
            key = token[2:]
            if i + 1 < len(current_tokens) and not current_tokens[i + 1].startswith('--'):
                items.append((key, current_tokens[i + 1]))
                i += 2
            else:
                items.append((key, True))
                i += 1
        commands.append(items)
        current_tokens = []
        collecting = False

    for raw_line in script_path.read_text(encoding='utf-8').splitlines():
        stripped = raw_line.strip()
        if collecting and not stripped:
            finalize_current()
            continue
        if collecting and stripped.startswith('python -u run.py'):
            finalize_current()
        if not stripped or stripped.startswith('#'):
            continue
        if '=' in stripped and not stripped.startswith('--') and not stripped.startswith('python '):
            key, value = stripped.split('=', 1)
            shell_vars[key.strip()] = value.strip()
            continue
        if stripped.startswith('python -u run.py'):
            collecting = True
            stripped = stripped[len('python -u run.py'):].strip()
        elif not collecting:
            continue

        has_continuation = raw_line.rstrip().endswith('\\')
        if has_continuation:
            stripped = stripped[:-1].strip()
        if stripped:
            tokens = shlex.split(stripped, posix=True)
            resolved_tokens = []
            for token in tokens:
                if token.startswith('$') and token[1:] in shell_vars:
                    resolved_tokens.append(shell_vars[token[1:]])
                else:
                    resolved_tokens.append(token)
            current_tokens.extend(resolved_tokens)
        if collecting and not has_continuation:
            finalize_current()

    if collecting and current_tokens:
        finalize_current()

    return commands


def normalize_value(key: str, value: Any) -> Any:
    if key in STORE_FALSE_FLAG_KEYS:
        return False
    if key in TRUE_FLAG_KEYS:
        return True
    if key in INT_KEYS:
        return int(value)
    if key in FLOAT_KEYS:
        return float(value)
    return value


def canonical_dataset_name(args: dict[str, Any]) -> str:
    data_name = args['data']
    if data_name == 'custom':
        stem = Path(str(args['data_path'])).stem.lower()
        return {
            'electricity': 'ECL',
            'traffic': 'Traffic',
            'weather': 'Weather',
        }[stem]
    if data_name == 'Solar':
        return 'Solar'
    if data_name == 'PEMS':
        return Path(str(args['data_path'])).stem.upper()
    return str(data_name)


def build_effective_args(cli_items: list[tuple[str, Any]]) -> dict[str, Any]:
    args = dict(DEFAULT_EFFECTIVE_ARGS)
    for key, value in cli_items:
        args[key] = normalize_value(key, value)
    return args


def dataset_sort_key(name: str) -> tuple[int, str]:
    order = {dataset: index for index, dataset in enumerate(MAIN_DATASET_ORDER)}
    return order.get(name, len(order)), name


def load_main_specs() -> list[RunSpec]:
    script_root = CODE_ROOT / 'scripts' / 'long_term_forecast'
    specs: list[RunSpec] = []
    for script_path in sorted(script_root.rglob('*.sh')):
        for cli_items in parse_cli_items(script_path):
            effective_args = build_effective_args(cli_items)
            dataset = canonical_dataset_name(effective_args)
            specs.append(
                RunSpec(
                    suite='main',
                    dataset=dataset,
                    horizon=int(effective_args['pred_len']),
                    mode_key='stochastic',
                    interaction_mode='star',
                    star_pooling='stochastic',
                    cli_items=cli_items,
                    effective_args=effective_args,
                    source_script=str(script_path.relative_to(REPO_ROOT)).replace('\\', '/'),
                )
            )
    specs.sort(key=lambda spec: (dataset_sort_key(spec.dataset), spec.horizon))
    return specs


def load_specs(suite: str) -> list[RunSpec]:
    main_specs = load_main_specs()
    if suite == 'main':
        return main_specs

    specs: list[RunSpec] = []
    for base_spec in main_specs:
        if base_spec.dataset not in TABLE3_DATASETS:
            continue
        for mode_key in MODE_ORDER:
            interaction_mode = 'ci' if mode_key == 'ci' else 'star'
            star_pooling = 'stochastic' if mode_key == 'ci' else mode_key
            effective_args = dict(base_spec.effective_args)
            effective_args['interaction_mode'] = interaction_mode
            effective_args['star_pooling'] = star_pooling
            specs.append(
                RunSpec(
                    suite='table3',
                    dataset=base_spec.dataset,
                    horizon=base_spec.horizon,
                    mode_key=mode_key,
                    interaction_mode=interaction_mode,
                    star_pooling=star_pooling,
                    cli_items=list(base_spec.cli_items),
                    effective_args=effective_args,
                    source_script=base_spec.source_script,
                )
            )
    specs.sort(key=lambda spec: (dataset_sort_key(spec.dataset), spec.horizon, MODE_ORDER.index(spec.mode_key)))
    return specs


def filter_specs(specs: list[RunSpec], dataset_filters: list[str] | None) -> list[RunSpec]:
    if not dataset_filters:
        return specs
    allowed = {dataset.casefold() for dataset in dataset_filters}
    return [spec for spec in specs if spec.dataset.casefold() in allowed]


def expected_count(suite: str) -> int:
    return 48 if suite == 'main' else 120


def suite_dir(output_root: Path, suite: str) -> Path:
    return output_root / suite


def metrics_path_for(output_root: Path, spec: RunSpec) -> Path:
    return suite_dir(output_root, spec.suite) / 'metrics' / f'{spec.slug}.json'


def log_path_for(output_root: Path, spec: RunSpec) -> Path:
    return suite_dir(output_root, spec.suite) / 'logs' / f'{spec.slug}.log'


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def build_command(spec: RunSpec, python_executable: str, metrics_path: Path) -> list[str]:
    command = [python_executable, '-u', str(CODE_ROOT / 'run.py')]
    for key, value in spec.cli_items:
        flag = f'--{key}'
        if value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])
    command.extend(['--interaction_mode', spec.interaction_mode])
    if spec.interaction_mode == 'star':
        command.extend(['--star_pooling', spec.star_pooling])
    command.extend(['--metrics_path', str(metrics_path)])
    return command


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT)).replace('\\', '/')
    except ValueError:
        return str(path)


def execute_spec(spec: RunSpec, python_executable: str, output_root: Path, resume: bool) -> str:
    metrics_path = metrics_path_for(output_root, spec)
    log_path = log_path_for(output_root, spec)
    existing = load_json(metrics_path)
    if resume and existing and existing.get('status') == 'success':
        print(f'[skip] {spec.slug} -> existing success metrics')
        return 'skipped'

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = build_command(spec, python_executable, metrics_path)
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

    metadata = {
        'suite': spec.suite,
        'dataset': spec.dataset,
        'horizon': spec.horizon,
        'mode_key': spec.mode_key,
        'mode_label': spec.display_mode,
        'interaction_mode': spec.interaction_mode,
        'star_pooling': spec.star_pooling,
        'source_script': spec.source_script,
        'command': command,
        'log_path': relative_path(log_path),
        'duration_seconds': round(duration, 3),
        'finished_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
    }

    payload = load_json(metrics_path)
    if result.returncode == 0 and payload and payload.get('status') == 'success':
        payload.update(metadata)
        write_json(metrics_path, payload)
        print(f'[done] {spec.slug} ({duration:.1f}s)')
        return 'success'

    failure_payload = payload or {}
    failure_payload.update(metadata)
    failure_payload['status'] = 'failed'
    failure_payload['returncode'] = result.returncode
    if result.returncode == 0:
        failure_payload['error'] = 'run.py completed without writing a success metrics payload'
    write_json(metrics_path, failure_payload)
    print(f'[fail] {spec.slug} -> return code {result.returncode}')
    return 'failed'


def format_metric_pair(metrics: dict[str, float] | None) -> str:
    if not metrics:
        return 'n/a'
    return f"{metrics['mse']:.3f}/{metrics['mae']:.3f}"


def summarize_main(specs: list[RunSpec], output_root: Path) -> dict[str, Any]:
    metrics_lookup = {spec.key: load_json(metrics_path_for(output_root, spec)) for spec in specs}
    failures = []
    missing = []
    success_count = 0
    for spec in specs:
        payload = metrics_lookup[spec.key]
        if not payload:
            missing.append({'dataset': spec.dataset, 'horizon': spec.horizon, 'mode': spec.display_mode})
        elif payload.get('status') != 'success':
            failures.append({
                'dataset': spec.dataset,
                'horizon': spec.horizon,
                'mode': spec.display_mode,
                'returncode': payload.get('returncode'),
                'log_path': payload.get('log_path'),
            })
        else:
            success_count += 1

    dataset_summaries = []
    abnormal_horizons = []
    robustness_outliers = []
    for dataset in MAIN_DATASET_ORDER:
        dataset_specs = [spec for spec in specs if spec.dataset == dataset]
        actual_rows: dict[int, dict[str, float]] = {}
        for spec in dataset_specs:
            payload = metrics_lookup[spec.key]
            if payload and payload.get('status') == 'success':
                actual_rows[spec.horizon] = payload['test_metrics']

        ref_rows = TABLE6_SOFTS[dataset]
        actual_avg = None
        if actual_rows:
            actual_avg = {
                'mse': sum(item['mse'] for item in actual_rows.values()) / len(actual_rows),
                'mae': sum(item['mae'] for item in actual_rows.values()) / len(actual_rows),
            }

        ref_avg = TABLE2_AVG[dataset]
        mse_diff = abs(actual_avg['mse'] - ref_avg['mse']) if actual_avg else None
        mae_diff = abs(actual_avg['mae'] - ref_avg['mae']) if actual_avg else None
        mse_threshold = max(0.01, ref_avg['mse'] * 0.05)
        mae_threshold = max(0.01, ref_avg['mae'] * 0.05)
        close_reproduction = bool(
            actual_avg
            and len(actual_rows) == len(ref_rows)
            and mse_diff <= mse_threshold
            and mae_diff <= mae_threshold
        )

        for horizon, ref_metrics in ref_rows.items():
            actual_metrics = actual_rows.get(horizon)
            if not actual_metrics:
                continue
            mse_delta = abs(actual_metrics['mse'] - ref_metrics['mse'])
            mae_delta = abs(actual_metrics['mae'] - ref_metrics['mae'])
            if mse_delta > max(0.02, ref_metrics['mse'] * 0.10) or mae_delta > max(0.02, ref_metrics['mae'] * 0.10):
                abnormal_horizons.append({
                    'dataset': dataset,
                    'horizon': horizon,
                    'paper': ref_metrics,
                    'actual': actual_metrics,
                    'mse_diff': round(mse_delta, 6),
                    'mae_diff': round(mae_delta, 6),
                })

        if dataset in TABLE9_ROBUSTNESS:
            for horizon, ref_metrics in TABLE9_ROBUSTNESS[dataset].items():
                actual_metrics = actual_rows.get(horizon)
                if not actual_metrics:
                    continue
                within_mse = abs(actual_metrics['mse'] - ref_metrics['mse']) <= ref_metrics['mse_std']
                within_mae = abs(actual_metrics['mae'] - ref_metrics['mae']) <= ref_metrics['mae_std']
                if not (within_mse and within_mae):
                    robustness_outliers.append({
                        'dataset': dataset,
                        'horizon': horizon,
                        'paper': ref_metrics,
                        'actual': actual_metrics,
                    })

        dataset_summaries.append({
            'dataset': dataset,
            'completed_horizons': len(actual_rows),
            'expected_horizons': len(ref_rows),
            'paper_avg': ref_avg,
            'actual_avg': actual_avg,
            'mse_abs_diff': round(mse_diff, 6) if mse_diff is not None else None,
            'mae_abs_diff': round(mae_diff, 6) if mae_diff is not None else None,
            'avg_thresholds': {'mse': mse_threshold, 'mae': mae_threshold},
            'close_reproduction': close_reproduction,
        })

    summary = {
        'suite': 'main',
        'generated_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        'total_specs': len(specs),
        'completed_specs': success_count,
        'failed_specs': failures,
        'missing_specs': missing,
        'dataset_summaries': dataset_summaries,
        'abnormal_horizons': abnormal_horizons,
        'robustness_outliers': robustness_outliers,
    }
    summary_path = suite_dir(output_root, 'main') / 'summary.json'
    write_json(summary_path, summary)

    lines = [
        '# Main Suite Summary',
        '',
        f"- Completed: {success_count}/{len(specs)}",
        f"- Failed: {len(failures)}",
        f"- Missing: {len(missing)}",
        '',
        '## Dataset Averages',
        '',
        '| Dataset | Done | Paper MSE/MAE | Actual MSE/MAE | |ΔMSE| | |ΔMAE| | Close |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for row in dataset_summaries:
        lines.append(
            f"| {row['dataset']} | {row['completed_horizons']}/{row['expected_horizons']} | "
            f"{format_metric_pair(row['paper_avg'])} | {format_metric_pair(row['actual_avg'])} | "
            f"{row['mse_abs_diff'] if row['mse_abs_diff'] is not None else 'n/a'} | "
            f"{row['mae_abs_diff'] if row['mae_abs_diff'] is not None else 'n/a'} | "
            f"{'yes' if row['close_reproduction'] else 'no'} |"
        )

    lines.extend(['', '## Abnormal Horizons', ''])
    if abnormal_horizons:
        for item in abnormal_horizons:
            lines.append(
                f"- {item['dataset']} horizon {item['horizon']}: "
                f"paper {format_metric_pair(item['paper'])}, actual {format_metric_pair(item['actual'])}, "
                f"|ΔMSE|={item['mse_diff']:.3f}, |ΔMAE|={item['mae_diff']:.3f}"
            )
    else:
        lines.append('- None')

    lines.extend(['', '## Beyond Table 9 Error Bars', ''])
    if robustness_outliers:
        for item in robustness_outliers:
            lines.append(
                f"- {item['dataset']} horizon {item['horizon']}: "
                f"paper {item['paper']['mse']:.3f}±{item['paper']['mse_std']:.3f} / "
                f"{item['paper']['mae']:.3f}±{item['paper']['mae_std']:.3f}, "
                f"actual {item['actual']['mse']:.3f}/{item['actual']['mae']:.3f}"
            )
    else:
        lines.append('- None')

    lines.extend(['', '## Failed Or Missing Runs', ''])
    if failures or missing:
        for item in failures:
            lines.append(
                f"- FAILED {item['dataset']} horizon {item['horizon']} ({item['mode']}), "
                f"return code {item['returncode']}, log {item['log_path']}"
            )
        for item in missing:
            lines.append(
                f"- MISSING {item['dataset']} horizon {item['horizon']} ({item['mode']})"
            )
    else:
        lines.append('- None')

    (suite_dir(output_root, 'main') / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def summarize_table3(specs: list[RunSpec], output_root: Path) -> dict[str, Any]:
    metrics_lookup = {spec.key: load_json(metrics_path_for(output_root, spec)) for spec in specs}
    failures = []
    missing = []
    success_count = 0
    for spec in specs:
        payload = metrics_lookup[spec.key]
        if not payload:
            missing.append({'dataset': spec.dataset, 'horizon': spec.horizon, 'mode': spec.display_mode})
        elif payload.get('status') != 'success':
            failures.append({
                'dataset': spec.dataset,
                'horizon': spec.horizon,
                'mode': spec.display_mode,
                'returncode': payload.get('returncode'),
                'log_path': payload.get('log_path'),
            })
        else:
            success_count += 1

    rows = []
    for dataset in TABLE3_DATASETS:
        for mode_key in MODE_ORDER:
            mode_specs = [spec for spec in specs if spec.dataset == dataset and spec.mode_key == mode_key]
            actual_rows = []
            for spec in mode_specs:
                payload = metrics_lookup[spec.key]
                if payload and payload.get('status') == 'success':
                    actual_rows.append(payload['test_metrics'])

            actual_avg = None
            if actual_rows:
                actual_avg = {
                    'mse': sum(item['mse'] for item in actual_rows) / len(actual_rows),
                    'mae': sum(item['mae'] for item in actual_rows) / len(actual_rows),
                }
            paper_avg = TABLE3_AVG[dataset][mode_key]
            rows.append({
                'dataset': dataset,
                'mode_key': mode_key,
                'mode_label': MODE_LABELS[mode_key],
                'completed_horizons': len(actual_rows),
                'expected_horizons': len(mode_specs),
                'paper_avg': paper_avg,
                'actual_avg': actual_avg,
                'mse_abs_diff': round(abs(actual_avg['mse'] - paper_avg['mse']), 6) if actual_avg else None,
                'mae_abs_diff': round(abs(actual_avg['mae'] - paper_avg['mae']), 6) if actual_avg else None,
            })

    summary = {
        'suite': 'table3',
        'generated_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        'total_specs': len(specs),
        'completed_specs': success_count,
        'failed_specs': failures,
        'missing_specs': missing,
        'rows': rows,
    }
    summary_path = suite_dir(output_root, 'table3') / 'summary.json'
    write_json(summary_path, summary)

    lines = [
        '# Table 3 Ablation Summary',
        '',
        f"- Completed: {success_count}/{len(specs)}",
        f"- Failed: {len(failures)}",
        f"- Missing: {len(missing)}",
        '',
        '| Dataset | Mode | Done | Paper MSE/MAE | Actual MSE/MAE | |ΔMSE| | |ΔMAE| |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['mode_label']} | {row['completed_horizons']}/{row['expected_horizons']} | "
            f"{format_metric_pair(row['paper_avg'])} | {format_metric_pair(row['actual_avg'])} | "
            f"{row['mse_abs_diff'] if row['mse_abs_diff'] is not None else 'n/a'} | "
            f"{row['mae_abs_diff'] if row['mae_abs_diff'] is not None else 'n/a'} |"
        )

    lines.extend(['', '## Failed Or Missing Runs', ''])
    if failures or missing:
        for item in failures:
            lines.append(
                f"- FAILED {item['dataset']} horizon {item['horizon']} ({item['mode']}), "
                f"return code {item['returncode']}, log {item['log_path']}"
            )
        for item in missing:
            lines.append(
                f"- MISSING {item['dataset']} horizon {item['horizon']} ({item['mode']})"
            )
    else:
        lines.append('- None')

    (suite_dir(output_root, 'table3') / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def summarize_suite(suite: str, specs: list[RunSpec], output_root: Path) -> dict[str, Any]:
    if suite == 'main':
        return summarize_main(specs, output_root)
    return summarize_table3(specs, output_root)


def main() -> int:
    parser = argparse.ArgumentParser(description='Run SOFTS experiment suites on Windows/PowerShell.')
    parser.add_argument('--suite', choices=['main', 'table3'], required=True, help='suite to run')
    parser.add_argument('--dry-run', action='store_true', help='print all planned commands without executing them')
    parser.add_argument('--resume', action='store_true', help='skip runs with existing success metrics')
    parser.add_argument('--datasets', nargs='*', help='optional dataset filter, e.g. ETTm1 Weather PEMS03')
    parser.add_argument('--output-root', default=str(REPO_ROOT / 'suite_results'), help='artifacts root directory')
    parser.add_argument('--python-executable', default=sys.executable, help='python executable used for child runs')
    cli_args = parser.parse_args()

    output_root = Path(cli_args.output_root).resolve()
    specs = filter_specs(load_specs(cli_args.suite), cli_args.datasets)
    if not cli_args.datasets and len(specs) != expected_count(cli_args.suite):
        raise RuntimeError(f'Expected {expected_count(cli_args.suite)} specs for {cli_args.suite}, got {len(specs)}')

    if cli_args.dry_run:
        print(f'Suite {cli_args.suite}: {len(specs)} runs')
        for index, spec in enumerate(specs, start=1):
            command = build_command(spec, cli_args.python_executable, metrics_path_for(output_root, spec))
            print(
                f'[{index:03d}/{len(specs):03d}] {spec.dataset} horizon={spec.horizon} '
                f'mode={spec.display_mode} :: {subprocess.list2cmdline(command)}'
            )
        return 0

    status_counts = {'success': 0, 'failed': 0, 'skipped': 0}
    for spec in specs:
        status = execute_spec(spec, cli_args.python_executable, output_root, cli_args.resume)
        status_counts[status] += 1

    summary = summarize_suite(cli_args.suite, specs, output_root)
    print(
        f"Suite {cli_args.suite} finished: success={status_counts['success']}, "
        f"failed={status_counts['failed']}, skipped={status_counts['skipped']}. "
        f"Summary: {relative_path(suite_dir(output_root, cli_args.suite) / 'summary.md')}"
    )
    if summary['failed_specs'] or summary['missing_specs']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
