"""Measures the real inference cost of each preset: C_base, C_extra, parameters, latency.

C_base is one interval with a_t = 0, and C_base + C_extra is one interval with a_t = 1,
both through the actual inference_step, so new modules are counted (section 5.7).

  python tools/profile_cost.py --presets PCM7v2
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from crvio.config import apply_preset, build_parser  # noqa: E402
from crvio.vio import build_model  # noqa: E402


def attach_mac_counter(model):
    count = {'macs': 0}

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
            count['macs'] += m.weight.numel() * out.numel() // (out.shape[0] * out.shape[1]) * out.shape[0]
        elif isinstance(m, nn.Linear):
            count['macs'] += m.weight.numel() * out.numel() // out.shape[-1]
        elif isinstance(m, nn.LSTM):
            # Four gates of input + hidden weights per layer and per step.
            T = inp[0].shape[1]
            B = inp[0].shape[0]
            count['macs'] += sum(p.numel() for n, p in m.named_parameters() if 'weight' in n) * T * B
    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Conv1d, nn.Linear, nn.LSTM))]
    return count, handles


def _bench_latency(fn, device, repeats):
    warmup = min(50, max(5, repeats // 4))
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) / repeats * 1e3


def _param_breakdown(model):
    groups = {}
    for name, p in model.named_parameters():
        parts = name.split('.')
        key = f'{parts[0]}.{parts[1]}' if parts[0] == 'Feature_net' and len(parts) > 1 else parts[0]
        groups[key] = groups.get(key, 0) + p.numel()
    return {k: v for k, v in sorted(groups.items(), key=lambda x: -x[1])}


def _profile_baseline(baseline_dir, device, repeats):
    spec = importlib.util.spec_from_file_location('b0_model', os.path.join(baseline_dir, 'model.py'))
    b0_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b0_mod)
    bopt = SimpleNamespace(
        img_w=512, img_h=256, v_f_len=512, i_f_len=256, imu_dropout=0,
        rnn_hidden_size=1024, rnn_dropout_out=0.2, rnn_dropout_between=0.2, fuse_method='cat',
    )
    model = b0_mod.DeepVIO(bopt).to(device).eval()
    total = sum(p.numel() for p in model.parameters())
    pair = torch.zeros(1, 6, 256, 512, device=device)
    imu6 = torch.zeros(1, 1, 11, 6, device=device)
    hc0 = (torch.zeros(1, 2, 1024, device=device), torch.zeros(1, 2, 1024, device=device))
    fv_zero = torch.zeros(1, 1, 512, device=device)
    dec_skip = torch.tensor([[[0.0, 1.0]]], device=device)
    dec_call = torch.tensor([[[1.0, 0.0]]], device=device)

    def step_skip():
        fi = model.Feature_net.inertial_encoder(imu6)
        _ = model.Policy_net.net(torch.cat((fi[:, 0, :], hc0[0][:, -1, :]), -1))
        return model.Pose_net(fv_zero, fv_zero, fi, dec_skip, hc0)

    def step_full():
        fi = model.Feature_net.inertial_encoder(imu6)
        _ = model.Policy_net.net(torch.cat((fi[:, 0, :], hc0[0][:, -1, :]), -1))
        fv = model.Feature_net.visual_head(model.Feature_net.encode_image(pair).flatten(1)).unsqueeze(1)
        return model.Pose_net(fv, fv_zero, fi, dec_call, hc0)

    count, handles = attach_mac_counter(model)
    with torch.no_grad():
        count['macs'] = 0
        step_skip()
        mac_base = count['macs']
        count['macs'] = 0
        step_full()
        mac_full = count['macs']
    for h in handles:
        h.remove()

    t_base = _bench_latency(step_skip, device, repeats)
    t_full = _bench_latency(step_full, device, repeats)
    t_25 = 0.75 * t_base + 0.25 * t_full
    t_10 = 0.90 * t_base + 0.10 * t_full
    c_extra = (mac_full - mac_base) / mac_full
    return {
        'name': 'B0',
        'amp': 'none',
        'params': total,
        'params_M': total / 1e6,
        'param_breakdown': _param_breakdown(model),
        'macs_base': mac_base,
        'macs_full': mac_full,
        'macs_base_M': mac_base / 1e6,
        'macs_full_M': mac_full / 1e6,
        'c_extra': c_extra,
        't_base_ms': t_base,
        't_full_ms': t_full,
        't_at_25_ms': t_25,
        't_at_10_ms': t_10,
        'fps_at_25': 1000.0 / t_25,
        'fps_at_10': 1000.0 / t_10,
    }


def _profile_preset(name, amp, device, repeats):
    opt = apply_preset(build_parser().parse_args(['--preset', name, '--amp', amp]))
    model = build_model(opt).to(device).eval()
    total = sum(p.numel() for p in model.parameters())

    img = torch.zeros(1, 3, opt.img_h, opt.img_w, device=device)
    imu = torch.zeros(1, 11, 7, device=device)
    state = model.init_state(1, device)
    zero, one = torch.zeros(1, 1, device=device), torch.ones(1, 1, device=device)

    count, handles = attach_mac_counter(model)
    with_skip = opt.use_policy
    macs = {}
    with torch.no_grad():
        for key, force in (('base', zero), ('full', one)):
            if key == 'base' and not with_skip:
                macs[key] = 0
                continue
            count['macs'] = 0
            model.inference_step(img, img, imu, state, force_visual=force, collect_diag=False)
            macs[key] = count['macs']
    for h in handles:
        h.remove()

    t_base = _bench_latency(
        lambda: model.inference_step(img, img, imu, state, force_visual=zero, collect_diag=False),
        device, repeats) if with_skip else float('nan')
    t_full = _bench_latency(
        lambda: model.inference_step(img, img, imu, state, force_visual=one, collect_diag=False),
        device, repeats)
    c_extra = (macs['full'] - macs['base']) / macs['full'] if with_skip else float('nan')
    t_25 = 0.75 * t_base + 0.25 * t_full if with_skip else float('nan')
    t_10 = 0.90 * t_base + 0.10 * t_full if with_skip else float('nan')
    return {
        'name': name,
        'amp': amp,
        'params': total,
        'params_M': total / 1e6,
        'param_breakdown': _param_breakdown(model),
        'macs_base': macs['base'],
        'macs_full': macs['full'],
        'macs_base_M': macs['base'] / 1e6,
        'macs_full_M': macs['full'] / 1e6,
        'c_extra': c_extra,
        't_base_ms': t_base,
        't_full_ms': t_full,
        't_at_25_ms': t_25,
        't_at_10_ms': t_10,
        'fps_at_25': (1000.0 / t_25) if with_skip else float('nan'),
        'fps_at_10': (1000.0 / t_10) if with_skip else float('nan'),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--presets', nargs='+', default=['PCM7v2'])
    cli.add_argument('--gpu', type=int, default=0)
    cli.add_argument('--repeats', type=int, default=200)
    cli.add_argument('--amp', default='none', choices=['none', 'bf16'])
    cli.add_argument('--baseline_dir', default=None, help='optional path to BaseLine_Code to profile B0')
    cli.add_argument('--out', default=None, help='optional JSON output file')
    args = cli.parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() and args.gpu >= 0 else 'cpu')

    device_info = {
        'type': device.type,
        'name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'torch': torch.__version__,
        'repeats': args.repeats,
        'amp': args.amp,
    }
    print(f'Device: {device_info["name"]} | torch={torch.__version__} | amp={args.amp} | repeats={args.repeats}')
    print(f'{"model":8}{"params(M)":>10}{"C_base(M)":>11}{"C_full(M)":>11}'
          f'{"c_extra":>9}{"t_base(ms)":>12}{"t_full(ms)":>12}{"t@25%(ms)":>11}{"FPS@25%":>10}')

    results = []
    if args.baseline_dir:
        results.append(_profile_baseline(args.baseline_dir, device, args.repeats))
    for name in args.presets:
        results.append(_profile_preset(name, args.amp, device, args.repeats))

    for r in results:
        print(f'{r["name"]:8}{r["params_M"]:10.2f}{r["macs_base_M"]:11.2f}{r["macs_full_M"]:11.2f}'
              f'{r["c_extra"]:9.4f}{r["t_base_ms"]:12.3f}{r["t_full_ms"]:12.3f}'
              f'{r["t_at_25_ms"]:11.3f}{r["fps_at_25"]:10.1f}')

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({'device': device_info, 'results': results}, f, indent=2)


if __name__ == '__main__':
    main()
