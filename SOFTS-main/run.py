import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
from datetime import datetime

import numpy as np
import torch

from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


def build_parser():
    parser = argparse.ArgumentParser(description='SOFTS')
    # basic config
    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')
    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--d_core', type=int, default=512, help='dimension of core')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.0, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--attention_type', type=str, default="full", help='the attention type of transformer')
    parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm')
    parser.add_argument('--interaction_mode', type=str, default='star', choices=['star', 'ci'],
                        help='cross-channel interaction mode')
    parser.add_argument('--star_pooling', type=str, default='stochastic',
                        choices=['stochastic', 'mean', 'max', 'weighted', 'expectation'],
                        help='pooling strategy inside STAR, only used when interaction_mode=star')
    parser.add_argument('--scheme_name', type=str, default='', help='optional experiment scheme tag')
    parser.add_argument('--embedding_mode', type=str, default='single',
                        choices=['single', 'multi_scale_patch', 'frequency_summary', 'light_temporal'],
                        help='channel embedding strategy')
    parser.add_argument('--trend_embedding_mode', type=str, default='',
                        choices=['', 'single', 'multi_scale_patch', 'frequency_summary', 'light_temporal'],
                        help='optional trend-branch embedding mode, falls back to embedding_mode')
    parser.add_argument('--seasonal_embedding_mode', type=str, default='',
                        choices=['', 'single', 'multi_scale_patch', 'frequency_summary', 'light_temporal'],
                        help='optional seasonal-branch embedding mode, falls back to embedding_mode')
    parser.add_argument('--patch_sizes', type=str, default='',
                        help='comma-separated patch sizes for multi_scale_patch embedding')
    parser.add_argument('--freq_topk', type=int, default=4,
                        help='top-k rFFT magnitudes used by frequency_summary embedding')
    parser.add_argument('--temporal_hidden_dim', type=int, default=32,
                        help='hidden channels used by light_temporal embedding')
    parser.add_argument('--temporal_pool_bins', type=int, default=8,
                        help='adaptive pooling bins used by light_temporal embedding')
    parser.add_argument('--gate_mode', type=str, default='none',
                        choices=['none', 'scalar', 'vector', 'group'],
                        help='optional STAR write-back gate')
    parser.add_argument('--gate_groups', type=int, default=1,
                        help='number of groups when gate_mode=group')
    parser.add_argument('--num_cores', type=int, default=1,
                        help='number of latent cores used by STAR')
    parser.add_argument('--core_topk', type=int, default=0,
                        help='optional top-k routing over latent cores; 0 disables top-k masking')
    parser.add_argument('--hierarchical_groups', type=int, default=1,
                        help='number of local groups for hierarchical STAR; 1 disables hierarchy')
    parser.add_argument('--depth_aggregation', type=str, default='last',
                        choices=['last', 'attn'],
                        help='how to aggregate encoder depth outputs')
    parser.add_argument('--decomposition_mode', type=str, default='none',
                        choices=['none', 'moving_avg', 'multi_moving_avg'],
                        help='optional trend/seasonal decomposition strategy')
    parser.add_argument('--moving_avg_kernels', type=str, default='25,49,97',
                        help='comma-separated moving-average kernels for multi_moving_avg decomposition')
    parser.add_argument('--trend_branch_mode', type=str, default='star',
                        choices=['star', 'linear', 'channel_linear'],
                        help='trend branch forecaster when decomposition is enabled')
    parser.add_argument('--branch_fusion', type=str, default='sum',
                        choices=['sum', 'gated', 'seasonal_gated', 'static_gated', 'static_seasonal_gated'],
                        help='how to fuse decomposition branches after prediction')
    parser.add_argument('--forecast_fusion_mode', type=str, default='none',
                        choices=['none', 'static_residual'],
                        help='optional fusion between original SOFTS forecast and decomposition forecast')
    parser.add_argument('--forecast_fusion_init', type=float, default=-2.0,
                        help='initial logit for static_residual forecast fusion')
    parser.add_argument('--collect_diagnostics', action='store_true', default=False,
                        help='collect gate diagnostics for stage-2 experiments')

    # optimization
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=20, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')

    parser.add_argument('--save_model', action='store_true')
    parser.add_argument('--metrics_path', type=str, default='', help='optional json path to save structured metrics')
    return parser


def configure_runtime(args):
    fix_seed = args.seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    torch.set_num_threads(6)

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
    return args


def build_setting(current_args):
    def compact_text(value, max_len=12):
        text = ''.join(ch for ch in str(value).lower() if ch.isalnum())
        return text[:max_len] if text else 'na'

    signature_payload = {
        key: value
        for key, value in vars(current_args).items()
        if key not in {
            'metrics_path',
            'save_model',
            'checkpoints',
            'gpu',
            'use_gpu',
            'use_multi_gpu',
            'devices',
            'device_ids',
            'num_workers',
        }
    }
    signature = hashlib.sha1(
        json.dumps(signature_payload, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()[:10]

    tokens = [
        compact_text(current_args.task_name, 4),
        compact_text(current_args.model, 8),
        compact_text(current_args.data, 8),
        compact_text(current_args.model_id, 16),
        'f{}'.format(compact_text(current_args.features, 3)),
        'sl{}'.format(current_args.seq_len),
        'll{}'.format(current_args.label_len),
        'pl{}'.format(current_args.pred_len),
        'dm{}'.format(current_args.d_model),
        'el{}'.format(current_args.e_layers),
        'im{}'.format(compact_text(current_args.interaction_mode, 6)),
    ]
    if current_args.interaction_mode == 'star':
        tokens.append('sp{}'.format(compact_text(current_args.star_pooling, 6)))
    if current_args.scheme_name:
        tokens.append('sc{}'.format(compact_text(current_args.scheme_name, 12)))
    tokens.append('sd{}'.format(current_args.seed))
    tokens.append('h{}'.format(signature))
    return '_'.join(tokens)


def save_metrics(current_args, setting, train_summary, test_metrics):
    if not current_args.metrics_path:
        return
    metrics_dir = os.path.dirname(current_args.metrics_path)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)
    payload = {
        'status': 'success',
        'saved_at': datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        'setting': setting,
        'config': vars(current_args),
        'train_summary': train_summary,
        'test_metrics': test_metrics,
    }
    with open(current_args.metrics_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def train(args):
    exp_cls = Exp_Long_Term_Forecast
    setting = build_setting(args)
    exp = exp_cls(args)
    print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
    exp.train(setting)
    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
    test_metrics = exp.test(setting)
    save_metrics(args, setting, getattr(exp, 'last_train_summary', None), test_metrics)
    torch.cuda.empty_cache()
    return test_metrics


def main():
    mp.freeze_support()
    parser = build_parser()
    args = configure_runtime(parser.parse_args())

    print('Args in experiment:')
    print(args)

    if args.is_training:
        train(args)
    else:
        exp_cls = Exp_Long_Term_Forecast
        setting = build_setting(args)
        exp = exp_cls(args)
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        test_metrics = exp.test(setting, test=1)
        save_metrics(args, setting, getattr(exp, 'last_train_summary', None), test_metrics)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
