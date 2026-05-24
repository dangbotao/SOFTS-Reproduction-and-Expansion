from __future__ import annotations

from typing import Dict

MODE_LABELS = {
    'ci': 'w/o STAR',
    'mean': 'Mean',
    'max': 'Max',
    'weighted': 'Weighted',
    'stochastic': 'Stochastic',
}

MAIN_DATASET_ORDER = [
    'ETTm1',
    'ETTm2',
    'ETTh1',
    'ETTh2',
    'ECL',
    'Traffic',
    'Weather',
    'Solar',
    'PEMS03',
    'PEMS04',
    'PEMS07',
    'PEMS08',
]

TABLE3_DATASETS = ['ECL', 'Traffic', 'Weather', 'Solar', 'ETTh2', 'PEMS04']


def _parse_metric_rows(raw: str) -> Dict[int, Dict[str, float]]:
    rows = {}
    for line in raw.strip().splitlines():
        horizon, mse, mae = line.split()
        rows[int(horizon)] = {'mse': float(mse), 'mae': float(mae)}
    return rows


def _average_metric_rows(rows: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    count = len(rows)
    return {
        'mse': round(sum(item['mse'] for item in rows.values()) / count, 3),
        'mae': round(sum(item['mae'] for item in rows.values()) / count, 3),
    }


def _parse_mode_rows(raw: str) -> Dict[str, Dict[str, float]]:
    rows = {}
    for line in raw.strip().splitlines():
        mode, mse, mae = line.split()
        rows[mode] = {'mse': float(mse), 'mae': float(mae)}
    return rows


def _parse_robustness_rows(raw: str) -> Dict[int, Dict[str, float]]:
    rows = {}
    for line in raw.strip().splitlines():
        horizon, mse, mse_std, mae, mae_std = line.split()
        rows[int(horizon)] = {
            'mse': float(mse),
            'mse_std': float(mse_std),
            'mae': float(mae),
            'mae_std': float(mae_std),
        }
    return rows


_TABLE6_RAW = {
    'ETTm1': """
    96 0.325 0.361
    192 0.375 0.389
    336 0.405 0.412
    720 0.466 0.447
    """,
    'ETTm2': """
    96 0.180 0.261
    192 0.246 0.306
    336 0.319 0.352
    720 0.405 0.401
    """,
    'ETTh1': """
    96 0.381 0.399
    192 0.435 0.431
    336 0.480 0.452
    720 0.499 0.488
    """,
    'ETTh2': """
    96 0.297 0.347
    192 0.373 0.394
    336 0.410 0.426
    720 0.411 0.433
    """,
    'ECL': """
    96 0.143 0.233
    192 0.158 0.248
    336 0.178 0.269
    720 0.218 0.305
    """,
    'Traffic': """
    96 0.376 0.251
    192 0.398 0.261
    336 0.415 0.269
    720 0.447 0.287
    """,
    'Weather': """
    96 0.166 0.208
    192 0.217 0.253
    336 0.282 0.300
    720 0.356 0.351
    """,
    'Solar': """
    96 0.200 0.230
    192 0.229 0.253
    336 0.243 0.269
    720 0.245 0.272
    """,
    'PEMS03': """
    12 0.064 0.165
    24 0.083 0.188
    48 0.114 0.223
    96 0.156 0.264
    """,
    'PEMS04': """
    12 0.074 0.176
    24 0.088 0.194
    48 0.110 0.219
    96 0.135 0.244
    """,
    'PEMS07': """
    12 0.057 0.152
    24 0.073 0.173
    48 0.096 0.195
    96 0.120 0.218
    """,
    'PEMS08': """
    12 0.074 0.171
    24 0.104 0.201
    48 0.164 0.253
    96 0.211 0.253
    """,
}

TABLE6_SOFTS = {name: _parse_metric_rows(raw) for name, raw in _TABLE6_RAW.items()}
TABLE2_AVG = {name: _average_metric_rows(rows) for name, rows in TABLE6_SOFTS.items()}

_TABLE3_RAW = {
    'ECL': """
    ci 0.187 0.273
    mean 0.174 0.266
    max 0.180 0.270
    weighted 0.184 0.275
    stochastic 0.174 0.264
    """,
    'Traffic': """
    ci 0.442 0.281
    mean 0.420 0.277
    max 0.406 0.271
    weighted 0.440 0.292
    stochastic 0.409 0.267
    """,
    'Weather': """
    ci 0.261 0.281
    mean 0.261 0.281
    max 0.259 0.280
    weighted 0.263 0.284
    stochastic 0.255 0.278
    """,
    'Solar': """
    ci 0.247 0.272
    mean 0.234 0.262
    max 0.246 0.269
    weighted 0.264 0.280
    stochastic 0.229 0.256
    """,
    'ETTh2': """
    ci 0.381 0.406
    mean 0.379 0.404
    max 0.379 0.401
    weighted 0.379 0.403
    stochastic 0.373 0.400
    """,
    'PEMS04': """
    ci 0.143 0.245
    mean 0.106 0.212
    max 0.116 0.223
    weighted 0.109 0.218
    stochastic 0.102 0.208
    """,
}

TABLE3_AVG = {name: _parse_mode_rows(raw) for name, raw in _TABLE3_RAW.items()}

_TABLE9_RAW = {
    'ETTm1': """
    96 0.325 0.002 0.361 0.002
    192 0.375 0.002 0.389 0.003
    336 0.405 0.004 0.412 0.003
    720 0.466 0.004 0.447 0.002
    """,
    'Weather': """
    96 0.166 0.002 0.208 0.002
    192 0.217 0.003 0.253 0.002
    336 0.282 0.001 0.300 0.001
    720 0.356 0.002 0.351 0.002
    """,
    'Traffic': """
    96 0.376 0.002 0.251 0.001
    192 0.398 0.002 0.261 0.002
    336 0.415 0.002 0.269 0.002
    720 0.447 0.002 0.287 0.001
    """,
    'PEMS03': """
    12 0.064 0.002 0.165 0.002
    24 0.083 0.002 0.188 0.002
    48 0.114 0.004 0.223 0.003
    96 0.156 0.001 0.264 0.001
    """,
    'PEMS04': """
    12 0.074 0.000 0.176 0.000
    24 0.088 0.000 0.194 0.000
    48 0.110 0.001 0.219 0.002
    96 0.135 0.003 0.244 0.003
    """,
    'PEMS07': """
    12 0.057 0.000 0.152 0.000
    24 0.073 0.003 0.173 0.004
    48 0.096 0.002 0.195 0.002
    96 0.120 0.003 0.218 0.003
    """,
}

TABLE9_ROBUSTNESS = {name: _parse_robustness_rows(raw) for name, raw in _TABLE9_RAW.items()}
