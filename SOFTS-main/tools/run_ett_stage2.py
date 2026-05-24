from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_ROOT = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import run as run_entry  # noqa: E402
from data_provider.data_factory import data_provider  # noqa: E402
from models import SOFTS  # noqa: E402
from run_suite import load_main_specs  # noqa: E402

ETT_DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2']
FULL_SEQ_LENS = [96, 336, 512]
FULL_PRED_LENS = [336, 720]
FULL_SEEDS = [2021, 2022, 2023]
SMOKE_DATASETS = ['ETTh2', 'ETTm1']
SMOKE_PAIRS = [(96, 336), (336, 720)]
SMOKE_SEEDS = [2021]
BENCHMARK_CONFIGS = [('ETTh1', 336, 720), ('ETTm1', 512, 720)]
BENCHMARK_SCHEMES = ['original', 'decomposition', 'decomp_gated', 'decomp_linear_gated', 'light_temporal']


@dataclass(frozen=True)
class Scheme:
    key: str
    label: str
    overrides: tuple[tuple[str, Any], ...]
    bootstrap_from_stage1: bool = False
    collect_diagnostics: bool = False


@dataclass(frozen=True)
class Stage2Spec:
    phase: str
    scheme: Scheme
    dataset: str
    seq_len: int
    pred_len: int
    seed: int
    base_spec: Any

    @property
    def key(self) -> tuple[str, str, int, int, int]:
        return self.scheme.key, self.dataset, self.seq_len, self.pred_len, self.seed

    @property
    def slug(self) -> str:
        return f'{self.scheme.key}_{self.dataset.lower()}_sl{self.seq_len}_h{self.pred_len}_s{self.seed}'


SCHEMES = [
    Scheme('original', 'Original SOFTS', tuple(), bootstrap_from_stage1=True),
    Scheme('decomposition', 'Decomposition-SOFTS', (
        ('scheme_name', 'decomposition'),
        ('decomposition_mode', 'moving_avg'),
    )),
    Scheme('gated_star', 'Gated-STAR', (
        ('scheme_name', 'gated_star'),
        ('gate_mode', 'vector'),
    ), collect_diagnostics=True),
    Scheme('decomp_gated', 'Decomposition + Gated-STAR', (
        ('scheme_name', 'decomp_gated'),
        ('decomposition_mode', 'moving_avg'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_linear_trend', 'Decomposition + Linear Trend', (
        ('scheme_name', 'decomp_linear_trend'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'linear'),
    )),
    Scheme('decomp_linear_trend_k49', 'Decomp Linear Trend k49', (
        ('scheme_name', 'decomp_linear_trend_k49'),
        ('decomposition_mode', 'moving_avg'),
        ('moving_avg', 49),
        ('trend_branch_mode', 'linear'),
    )),
    Scheme('decomp_linear_trend_k97', 'Decomp Linear Trend k97', (
        ('scheme_name', 'decomp_linear_trend_k97'),
        ('decomposition_mode', 'moving_avg'),
        ('moving_avg', 97),
        ('trend_branch_mode', 'linear'),
    )),
    Scheme('decomp_linear_gated', 'Decomposition + Linear Trend + Gated-STAR', (
        ('scheme_name', 'decomp_linear_gated'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_linear_gated_k13', 'Decomp Linear Gated k13', (
        ('scheme_name', 'decomp_linear_gated_k13'),
        ('decomposition_mode', 'moving_avg'),
        ('moving_avg', 13),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_linear_gated_k49', 'Decomp Linear Gated k49', (
        ('scheme_name', 'decomp_linear_gated_k49'),
        ('decomposition_mode', 'moving_avg'),
        ('moving_avg', 49),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_linear_gated_k97', 'Decomp Linear Gated k97', (
        ('scheme_name', 'decomp_linear_gated_k97'),
        ('decomposition_mode', 'moving_avg'),
        ('moving_avg', 97),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_multikernel_linear', 'Decomp Multi-Kernel Linear Trend', (
        ('scheme_name', 'decomp_multikernel_linear'),
        ('decomposition_mode', 'multi_moving_avg'),
        ('moving_avg_kernels', '25,49,97'),
        ('trend_branch_mode', 'linear'),
    ), collect_diagnostics=True),
    Scheme('decomp_multikernel_linear_gated', 'Decomp Multi-Kernel Linear Gated', (
        ('scheme_name', 'decomp_multikernel_linear_gated'),
        ('decomposition_mode', 'multi_moving_avg'),
        ('moving_avg_kernels', '25,49,97'),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_residual_linear_gated', 'Decomp Residual-Blend Linear Gated', (
        ('scheme_name', 'decomp_residual_linear_gated'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
        ('forecast_fusion_mode', 'static_residual'),
        ('forecast_fusion_init', -1.0),
    ), collect_diagnostics=True),
    Scheme('decomp_residual_linear_gated_k97', 'Decomp Residual-Blend Linear Gated k97', (
        ('scheme_name', 'decomp_residual_linear_gated_k97'),
        ('decomposition_mode', 'moving_avg'),
        ('moving_avg', 97),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
        ('forecast_fusion_mode', 'static_residual'),
        ('forecast_fusion_init', -1.0),
    ), collect_diagnostics=True),
    Scheme('decomp_linear_seasonal_gated', 'Decomp Linear Seasonal-Gated', (
        ('scheme_name', 'decomp_linear_seasonal_gated'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'seasonal_gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_linear_static_seasonal', 'Decomp Linear Static Seasonal-Gated', (
        ('scheme_name', 'decomp_linear_static_seasonal'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'static_seasonal_gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_channel_linear_gated', 'Decomp Channel-Linear Gated', (
        ('scheme_name', 'decomp_channel_linear_gated'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'channel_linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_channel_linear_seasonal', 'Decomp Channel-Linear Seasonal-Gated', (
        ('scheme_name', 'decomp_channel_linear_seasonal'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_branch_mode', 'channel_linear'),
        ('gate_mode', 'vector'),
        ('branch_fusion', 'seasonal_gated'),
    ), collect_diagnostics=True),
    Scheme('decomp_frequency', 'Decomposition + Frequency-aware Inverted Embedding', (
        ('scheme_name', 'decomp_frequency'),
        ('decomposition_mode', 'moving_avg'),
        ('trend_embedding_mode', 'single'),
        ('seasonal_embedding_mode', 'frequency_summary'),
    )),
    Scheme('light_temporal', 'Light Temporal Encoder + STAR', (
        ('scheme_name', 'light_temporal'),
        ('embedding_mode', 'light_temporal'),
    )),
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


def selected_schemes(cli_args) -> list[Scheme]:
    allowed = set(cli_args.schemes or [])
    if not allowed:
        return list(SCHEMES)
    return [scheme for scheme in SCHEMES if scheme.key in allowed]


def stage2_base_specs() -> dict[tuple[str, int], Any]:
    base_specs = {}
    for spec in load_main_specs():
        if spec.dataset in ETT_DATASETS and spec.horizon in FULL_PRED_LENS:
            base_specs[(spec.dataset, spec.horizon)] = spec
    return base_specs


def parse_args():
    parser = argparse.ArgumentParser(description='Run SOFTS Stage-2 ETT experiments.')
    parser.add_argument('--phase', choices=['smoke', 'full', 'summary-only'], required=True)
    parser.add_argument('--resume', action='store_true', help='skip runs with existing success metrics')
    parser.add_argument('--dry-run', action='store_true', help='print planned runs without executing them')
    parser.add_argument('--schemes', nargs='*', help='optional scheme filter')
    parser.add_argument('--datasets', nargs='*', help='optional dataset filter')
    parser.add_argument('--seq-lens', nargs='*', type=int, help='optional seq_len filter')
    parser.add_argument('--pred-lens', nargs='*', type=int, help='optional pred_len filter')
    parser.add_argument('--seeds', nargs='*', type=int, help='optional seed filter')
    parser.add_argument('--output-root', default=str(REPO_ROOT / 'suite_results' / 'ett_stage2'))
    parser.add_argument('--python-executable', default=sys.executable)
    return parser.parse_args()


def artifact_paths(output_root: Path, phase: str) -> dict[str, Path]:
    if phase == 'smoke':
        return {
            'metrics_dir': output_root / 'smoke_metrics',
            'logs_dir': output_root / 'smoke_logs',
            'summary_json': output_root / 'smoke_summary.json',
            'summary_md': output_root / 'smoke_summary.md',
            'raw_csv': output_root / 'smoke_raw_results.csv',
            'pairwise_csv': output_root / 'smoke_pairwise_vs_original.csv',
        }
    return {
        'metrics_dir': output_root / 'metrics',
        'logs_dir': output_root / 'logs',
        'summary_json': output_root / 'summary.json',
        'summary_md': output_root / 'summary.md',
        'raw_csv': output_root / 'raw_results.csv',
        'pairwise_csv': output_root / 'pairwise_vs_original.csv',
        'speed_md': output_root / 'speed_benchmark.md',
    }


def metrics_path_for(paths: dict[str, Path], spec: Stage2Spec) -> Path:
    return paths['metrics_dir'] / f'{spec.slug}.json'


def log_path_for(paths: dict[str, Path], spec: Stage2Spec) -> Path:
    return paths['logs_dir'] / f'{spec.slug}.log'


def command_for(spec: Stage2Spec, python_executable: str, metrics_path: Path) -> list[str]:
    command = [python_executable, '-u', str(CODE_ROOT / 'run.py')]
    for key, value in spec.base_spec.cli_items:
        flag = f'--{key}'
        if value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])

    overrides = [
        ('model_id', f'{spec.dataset}_{spec.seq_len}_{spec.pred_len}'),
        ('seq_len', spec.seq_len),
        ('label_len', 48),
        ('pred_len', spec.pred_len),
    ]
    if spec.phase == 'smoke':
        overrides.extend([
            ('train_epochs', 1),
            ('patience', 1),
        ])
    if sys.platform.startswith('win'):
        overrides.append(('num_workers', 0))
    overrides.extend(spec.scheme.overrides)
    overrides.append(('seed', spec.seed))
    overrides.append(('metrics_path', str(metrics_path)))

    for key, value in overrides:
        command.extend([f'--{key}', str(value)])
    if spec.scheme.collect_diagnostics:
        command.append('--collect_diagnostics')
    return command


def run_arg_namespace(spec: Stage2Spec, metrics_path: Path | None = None):
    metrics_path = metrics_path or Path('benchmark.json')
    command = command_for(spec, sys.executable, metrics_path)
    parser = run_entry.build_parser()
    return run_entry.configure_runtime(parser.parse_args(command[3:]))


def build_specs(cli_args, schemes: list[Scheme]) -> list[Stage2Spec]:
    base_specs = stage2_base_specs()
    dataset_filters = cli_args.datasets or (SMOKE_DATASETS if cli_args.phase == 'smoke' else ETT_DATASETS)
    allowed_datasets = [dataset for dataset in (SMOKE_DATASETS if cli_args.phase == 'smoke' else ETT_DATASETS)
                        if dataset in set(dataset_filters)]
    allowed_seq_lens = cli_args.seq_lens or (sorted({pair[0] for pair in SMOKE_PAIRS}) if cli_args.phase == 'smoke' else FULL_SEQ_LENS)
    allowed_pred_lens = cli_args.pred_lens or (sorted({pair[1] for pair in SMOKE_PAIRS}) if cli_args.phase == 'smoke' else FULL_PRED_LENS)
    allowed_seeds = cli_args.seeds or (SMOKE_SEEDS if cli_args.phase == 'smoke' else FULL_SEEDS)

    specs = []
    if cli_args.phase == 'smoke':
        for scheme in schemes:
            for dataset in SMOKE_DATASETS:
                if dataset not in allowed_datasets:
                    continue
                for seq_len, pred_len in SMOKE_PAIRS:
                    if seq_len not in allowed_seq_lens or pred_len not in allowed_pred_lens:
                        continue
                    base_spec = base_specs[(dataset, pred_len)]
                    for seed in allowed_seeds:
                        specs.append(Stage2Spec('smoke', scheme, dataset, seq_len, pred_len, seed, base_spec))
    else:
        for scheme in schemes:
            for dataset in ETT_DATASETS:
                if dataset not in allowed_datasets:
                    continue
                for pred_len in FULL_PRED_LENS:
                    if pred_len not in allowed_pred_lens:
                        continue
                    base_spec = base_specs[(dataset, pred_len)]
                    for seq_len in FULL_SEQ_LENS:
                        if seq_len not in allowed_seq_lens:
                            continue
                        for seed in allowed_seeds:
                            specs.append(Stage2Spec('full', scheme, dataset, seq_len, pred_len, seed, base_spec))
    return specs


def bootstrap_original_metric(output_root: Path, spec: Stage2Spec, metrics_path: Path) -> bool:
    if spec.phase != 'full' or not spec.scheme.bootstrap_from_stage1 or spec.seq_len != 96:
        return False
    source_path = REPO_ROOT / 'suite_results' / 'ett_stage1' / 'metrics' / (
        f'original_{spec.dataset.lower()}_h{spec.pred_len}_s{spec.seed}.json'
    )
    source_payload = load_json(source_path)
    if not source_payload or source_payload.get('status') != 'success':
        return False

    payload = dict(source_payload)
    payload['suite'] = 'ett_stage2'
    payload['phase'] = 'full'
    payload['scheme_key'] = spec.scheme.key
    payload['scheme_label'] = spec.scheme.label
    payload['dataset'] = spec.dataset
    payload['seq_len'] = spec.seq_len
    payload['pred_len'] = spec.pred_len
    payload['seed'] = spec.seed
    payload['bootstrap_source'] = relative_path(source_path)
    config = dict(payload.get('config', {}))
    config['seq_len'] = spec.seq_len
    config['pred_len'] = spec.pred_len
    config['seed'] = spec.seed
    payload['config'] = config
    write_json(metrics_path, payload)
    return True


def annotate_stage2_payload(payload: dict[str, Any], spec: Stage2Spec, log_path: Path | None = None) -> dict[str, Any]:
    annotated = dict(payload)
    annotated.update({
        'suite': 'ett_stage2',
        'phase': spec.phase,
        'scheme_key': spec.scheme.key,
        'scheme_label': spec.scheme.label,
        'dataset': spec.dataset,
        'seq_len': spec.seq_len,
        'pred_len': spec.pred_len,
        'seed': spec.seed,
        'source_script': spec.base_spec.source_script,
    })
    if log_path is not None:
        annotated['log_path'] = relative_path(log_path)
    return annotated


def execute_spec(spec: Stage2Spec, cli_args, paths: dict[str, Path]) -> str:
    metrics_path = metrics_path_for(paths, spec)
    log_path = log_path_for(paths, spec)

    existing = load_json(metrics_path)
    if cli_args.resume and existing and existing.get('status') == 'success':
        existing = annotate_stage2_payload(existing, spec, log_path)
        write_json(metrics_path, existing)
        print(f'[skip] {spec.slug}')
        return 'skipped'

    if bootstrap_original_metric(Path(cli_args.output_root), spec, metrics_path):
        print(f'[bootstrapped] {spec.slug}')
        return 'success'

    command = command_for(spec, cli_args.python_executable, metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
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

    payload = annotate_stage2_payload(load_json(metrics_path) or {}, spec, log_path)
    payload.update({
        'command': command,
        'duration_seconds': round(duration, 3),
        'finished_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
    })

    if result.returncode == 0 and payload.get('status') == 'success':
        write_json(metrics_path, payload)
        print(f'[done] {spec.slug} ({duration:.1f}s)')
        return 'success'

    payload['status'] = 'failed'
    payload['returncode'] = result.returncode
    write_json(metrics_path, payload)
    print(f'[fail] {spec.slug} -> {result.returncode}')
    return 'failed'


def collect_results(paths: dict[str, Path], specs: list[Stage2Spec]) -> dict[tuple[str, str, int, int, int], dict[str, Any]]:
    results = {}
    for spec in specs:
        payload = load_json(metrics_path_for(paths, spec))
        if payload:
            results[spec.key] = payload
    return results


def write_raw_results_csv(paths: dict[str, Path], specs: list[Stage2Spec], results: dict[tuple[str, str, int, int, int], dict[str, Any]]) -> None:
    rows = []
    for spec in specs:
        payload = results.get(spec.key)
        if not payload:
            continue
        rows.append({
            'scheme_key': spec.scheme.key,
            'scheme_label': spec.scheme.label,
            'dataset': spec.dataset,
            'seq_len': spec.seq_len,
            'pred_len': spec.pred_len,
            'seed': spec.seed,
            'status': payload.get('status'),
            'mse': payload.get('test_metrics', {}).get('mse'),
            'mae': payload.get('test_metrics', {}).get('mae'),
            'duration_seconds': payload.get('duration_seconds'),
            'log_path': payload.get('log_path'),
            'finished_at': payload.get('finished_at'),
            'diagnostics_json': json.dumps(payload.get('test_metrics', {}).get('diagnostics', {}), ensure_ascii=False),
        })
    with paths['raw_csv'].open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            'scheme_key', 'scheme_label', 'dataset', 'seq_len', 'pred_len', 'seed',
            'status', 'mse', 'mae', 'duration_seconds', 'log_path', 'finished_at', 'diagnostics_json'
        ])
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def write_pairwise_csv(paths: dict[str, Path], specs: list[Stage2Spec], results: dict[tuple[str, str, int, int, int], dict[str, Any]]) -> None:
    rows = []
    for spec in specs:
        if spec.scheme.key == 'original':
            continue
        payload = results.get(spec.key)
        original = results.get(('original', spec.dataset, spec.seq_len, spec.pred_len, spec.seed))
        if not payload or payload.get('status') != 'success' or not original or original.get('status') != 'success':
            continue
        scheme_mse = payload['test_metrics']['mse']
        scheme_mae = payload['test_metrics']['mae']
        original_mse = original['test_metrics']['mse']
        original_mae = original['test_metrics']['mae']
        rows.append({
            'scheme_key': spec.scheme.key,
            'scheme_label': spec.scheme.label,
            'dataset': spec.dataset,
            'seq_len': spec.seq_len,
            'pred_len': spec.pred_len,
            'seed': spec.seed,
            'original_mse': original_mse,
            'original_mae': original_mae,
            'scheme_mse': scheme_mse,
            'scheme_mae': scheme_mae,
            'delta_mse': original_mse - scheme_mse,
            'delta_mae': original_mae - scheme_mae,
            'rel_mse_improvement': (original_mse - scheme_mse) / original_mse,
            'rel_mae_improvement': (original_mae - scheme_mae) / original_mae,
        })
    with paths['pairwise_csv'].open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            'scheme_key', 'scheme_label', 'dataset', 'seq_len', 'pred_len', 'seed',
            'original_mse', 'original_mae', 'scheme_mse', 'scheme_mae',
            'delta_mse', 'delta_mae', 'rel_mse_improvement', 'rel_mae_improvement'
        ])
        writer.writeheader()
        if rows:
            writer.writerows(rows)


def format_optional(value, fmt: str) -> str:
    if value is None:
        return 'n/a'
    return format(value, fmt)


def summarise(paths: dict[str, Path], specs: list[Stage2Spec], phase_name: str) -> dict[str, Any]:
    results = collect_results(paths, specs)
    write_raw_results_csv(paths, specs, results)
    write_pairwise_csv(paths, specs, results)

    rows = []
    failed_specs = []
    missing_specs = []
    for scheme in {spec.scheme for spec in specs}:
        completed = []
        for spec in specs:
            if spec.scheme.key != scheme.key:
                continue
            payload = results.get(spec.key)
            if payload and payload.get('status') == 'success':
                completed.append((spec, payload))
            elif payload and payload.get('status') == 'failed':
                failed_specs.append(spec.slug)
            else:
                missing_specs.append(spec.slug)

        compared = []
        per_seed_rel = {}
        wins = 0
        for spec, payload in completed:
            original = results.get(('original', spec.dataset, spec.seq_len, spec.pred_len, spec.seed))
            if not original or original.get('status') != 'success':
                continue
            scheme_mse = payload['test_metrics']['mse']
            scheme_mae = payload['test_metrics']['mae']
            original_mse = original['test_metrics']['mse']
            original_mae = original['test_metrics']['mae']
            rel_mse = (original_mse - scheme_mse) / original_mse
            rel_mae = (original_mae - scheme_mae) / original_mae
            compared.append((rel_mse, rel_mae))
            per_seed_rel.setdefault(spec.seed, []).append(rel_mse)
            if scheme_mse < original_mse:
                wins += 1

        mse_values = [payload['test_metrics']['mse'] for _, payload in completed]
        mae_values = [payload['test_metrics']['mae'] for _, payload in completed]
        avg_rel_mse = statistics.mean(item[0] for item in compared) if compared else None
        avg_rel_mae = statistics.mean(item[1] for item in compared) if compared else None
        seed_means = [statistics.mean(values) for values in per_seed_rel.values() if values]
        seed_std = statistics.pstdev(seed_means) if len(seed_means) > 1 else (0.0 if seed_means else None)
        win_rate = wins / len(compared) if compared else None
        accepted = bool(
            completed
            and len(completed) == sum(1 for spec in specs if spec.scheme.key == scheme.key)
            and avg_rel_mse is not None
            and avg_rel_mse > 0.0
            and win_rate is not None
            and win_rate >= 0.60
        )
        rows.append({
            'scheme_key': scheme.key,
            'scheme_label': scheme.label,
            'completed_tasks': len(completed),
            'expected_tasks': sum(1 for spec in specs if spec.scheme.key == scheme.key),
            'avg_mse': statistics.mean(mse_values) if mse_values else None,
            'avg_mae': statistics.mean(mae_values) if mae_values else None,
            'avg_rel_mse_improvement': avg_rel_mse,
            'avg_rel_mae_improvement': avg_rel_mae,
            'win_rate': win_rate,
            'seed_std': seed_std,
            'accepted': accepted,
        })

    def sort_key(item):
        rel = item['avg_rel_mse_improvement']
        win = item['win_rate']
        seed_std = item['seed_std']
        return (
            float('-inf') if rel is None else -rel,
            float('-inf') if win is None else -win,
            float('inf') if seed_std is None else seed_std,
            float('inf') if item['avg_mse'] is None else item['avg_mse'],
        )

    rows.sort(key=sort_key)
    summary = {
        'suite': 'ett_stage2',
        'phase': phase_name,
        'generated_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        'completed_specs': sum(1 for payload in results.values() if payload.get('status') == 'success'),
        'failed_specs': sorted(set(failed_specs)),
        'missing_specs': sorted(set(missing_specs)),
        'rows': rows,
    }
    write_json(paths['summary_json'], summary)

    lines = [
        f'# ETT Stage-2 {phase_name.capitalize()} Summary',
        '',
        f"- Completed runs: {summary['completed_specs']}/{len(specs)}",
        f"- Failed runs: {len(summary['failed_specs'])}",
        f"- Missing runs: {len(summary['missing_specs'])}",
        '',
        '| Rank | Scheme | Done | Avg MSE | Avg MAE | Avg Rel MSE vs Original | Win-rate | Seed Std | Accepted |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"| {index} | {row['scheme_label']} | {row['completed_tasks']}/{row['expected_tasks']} | "
            f"{format_optional(row['avg_mse'], '.6f')} | "
            f"{format_optional(row['avg_mae'], '.6f')} | "
            f"{format_optional(row['avg_rel_mse_improvement'], '.4%')} | "
            f"{format_optional(row['win_rate'], '.2%')} | "
            f"{format_optional(row['seed_std'], '.6f')} | "
            f"{'yes' if row['accepted'] else 'no'} |"
        )
    lines.append('')
    if summary['failed_specs']:
        lines.append('## Failed Runs')
        lines.append('')
        for item in summary['failed_specs']:
            lines.append(f'- {item}')
        lines.append('')
    if summary['missing_specs']:
        lines.append('## Missing Runs')
        lines.append('')
        for item in summary['missing_specs']:
            lines.append(f'- {item}')
        lines.append('')

    paths['summary_md'].write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def prepare_benchmark_batch(args):
    args.num_workers = 0
    data_set, data_loader = data_provider(args, 'train')
    batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(data_loader))
    batch_x = batch_x.float().to(args.device if hasattr(args, 'device') else ('cuda:0' if args.use_gpu else 'cpu'))
    batch_y = batch_y.float()
    if 'PEMS' in args.data or 'Solar' in args.data:
        batch_x_mark = None
        batch_y_mark = None
    else:
        batch_x_mark = batch_x_mark.float().to(batch_x.device)
        batch_y_mark = batch_y_mark.float().to(batch_x.device)
    dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(batch_x.device)
    return batch_x, batch_x_mark, dec_inp, batch_y_mark


def benchmark_forward(model, batch, warmup=50, timed_iters=100):
    batch_x, batch_x_mark, dec_inp, batch_y_mark = batch
    device = batch_x.device
    with torch.no_grad():
        for _ in range(warmup):
            model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()
        for _ in range(timed_iters):
            model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - start_time
    return duration / timed_iters


def run_speed_benchmark(output_root: Path) -> None:
    paths = artifact_paths(output_root, 'full')
    results = []
    base_specs = stage2_base_specs()
    scheme_lookup = {scheme.key: scheme for scheme in SCHEMES}
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    for dataset, seq_len, pred_len in BENCHMARK_CONFIGS:
        original_scheme = scheme_lookup['original']
        benchmark_spec = Stage2Spec('full', original_scheme, dataset, seq_len, pred_len, 2021, base_specs[(dataset, pred_len)])
        args = run_arg_namespace(benchmark_spec, output_root / 'benchmark.json')
        args.device = device
        batch = prepare_benchmark_batch(args)
        batch_size = batch[0].size(0)
        for scheme_key in BENCHMARK_SCHEMES:
            scheme = scheme_lookup[scheme_key]
            spec = Stage2Spec('full', scheme, dataset, seq_len, pred_len, 2021, base_specs[(dataset, pred_len)])
            model_args = run_arg_namespace(spec, output_root / 'benchmark.json')
            model = SOFTS.Model(model_args).float().to(device)
            model.eval()
            iter_seconds = benchmark_forward(model, batch)
            results.append({
                'dataset': dataset,
                'seq_len': seq_len,
                'pred_len': pred_len,
                'scheme_label': scheme.label,
                'batch_size': batch_size,
                'ms_per_iter': iter_seconds * 1000.0,
                'samples_per_sec': batch_size / iter_seconds,
            })
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    lines = [
        '# Stage-2 Speed Benchmark',
        '',
        '- Warmup iterations: 50',
        '- Timed iterations: 100',
        '- Timer: forward-only, same batch reused across compared schemes per config',
        '',
        '| Dataset | Seq Len | Pred Len | Scheme | Batch Size | ms/iter | samples/sec |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for item in results:
        lines.append(
            f"| {item['dataset']} | {item['seq_len']} | {item['pred_len']} | {item['scheme_label']} | "
            f"{item['batch_size']} | {item['ms_per_iter']:.3f} | {item['samples_per_sec']:.3f} |"
        )
    paths['speed_md'].write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    cli_args = parse_args()
    output_root = Path(cli_args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    schemes = selected_schemes(cli_args)
    phase_name = 'full' if cli_args.phase in {'full', 'summary-only'} else 'smoke'
    specs = build_specs(cli_args, schemes) if cli_args.phase != 'summary-only' else build_specs(
        argparse.Namespace(
            phase='full',
            datasets=cli_args.datasets,
            seq_lens=cli_args.seq_lens,
            pred_lens=cli_args.pred_lens,
            seeds=cli_args.seeds,
        ),
        schemes,
    )
    paths = artifact_paths(output_root, phase_name)

    if cli_args.dry_run:
        print(f'Stage-2 {cli_args.phase}: {len(specs)} planned runs')
        for index, spec in enumerate(specs, start=1):
            command = command_for(spec, cli_args.python_executable, metrics_path_for(paths, spec))
            print(f'[{index:03d}/{len(specs):03d}] {spec.slug} :: {subprocess.list2cmdline(command)}')
        return 0

    if cli_args.phase == 'summary-only':
        summarise(paths, specs, phase_name)
        return 0

    counts = {'success': 0, 'failed': 0, 'skipped': 0}
    for spec in specs:
        status = execute_spec(spec, cli_args, paths)
        counts[status] += 1

    summary = summarise(paths, specs, phase_name)
    if cli_args.phase == 'full' and not summary['failed_specs'] and not summary['missing_specs']:
        run_speed_benchmark(output_root)
    print(
        f"Stage-2 {cli_args.phase} finished: success={counts['success']}, failed={counts['failed']}, "
        f"skipped={counts['skipped']}. Summary: {relative_path(paths['summary_md'])}"
    )
    return 1 if summary['failed_specs'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
