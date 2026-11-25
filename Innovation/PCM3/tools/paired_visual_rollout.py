"""Compare calling and skipping once from the same state, then replay identical actions.

Horizon counts intervals *after* the intervention. Score relative SE(3) endpoints
from the common start, in metres and degrees. Run on training/validation routes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crvio.config import load_opt
from crvio.losses import pose_loss_per_step
from crvio.vio import PCMVIO, VIOState
from utils.kitti_eval import data_partition


class ReplayModel(PCMVIO):
    """All lanes receive exactly the same camera pair at a given timestamp."""
    def encode_visual_pair(self, pair):
        if self.current_feature is None:
            self.current_feature = super().encode_visual_pair(pair[:1])
        return self.current_feature.expand(len(pair), -1)


def join_states(states):
    return VIOState(torch.cat([s.h for s in states], dim=1),
                    torch.cat([s.c for s in states], dim=1),
                    torch.cat([s.tau for s in states], dim=0))


@torch.inference_mode()
def collect(model, part, device, horizon, limit):
    n = len(part.poses_rel)
    n = min(n, limit) if limit else n
    if n < horizon + 2:
        raise ValueError('sequence is shorter than the requested fork')
    reference = np.empty((n, 6), dtype=np.float32)
    other = np.full((n, horizon + 1, 6), np.nan, dtype=np.float32)
    calls = np.zeros(n, dtype=bool)
    probability = np.full(n, np.nan)
    state = model.init_state(1, device)
    active = None
    t = 0
    for chunk in range(len(part)):
        images, imu, _ = part[chunk]
        images = images.to(device)
        imu = imu.unsqueeze(0).to(device)
        windows = model.imu_windows(imu, torch.ones_like(imu[..., :1]), len(images) - 1)
        for i in range(len(images) - 1):
            x, y, w = images[i:i + 1], images[i + 1:i + 2], windows[:, i]
            model.current_feature = None
            pose, next_state, info = model.inference_step(
                x, y, w, state, force_visual=w.new_ones(1, 1) if t == 0 else None)
            reference[t] = pose[0].cpu().numpy()
            calls[t] = bool(info['a'].item())
            if t:
                probability[t] = info['p'].item()
                # Lane 0 forks now. Older forks retain their own recurrent states
                # and replay today's reference action, including across chunks.
                batch = join_states([state, active]) if active is not None else state
                count = len(batch.tau)
                forced = info['a'].expand(count, 1).clone()
                forced[0] = 1 - forced[0]
                poses, updated, replay = model.inference_step(
                    x.expand(count, -1, -1, -1), y.expand(count, -1, -1, -1),
                    w.expand(count, -1, -1), batch, force_visual=forced)
                if not torch.equal(replay['a'], forced):
                    raise RuntimeError('forced fork or replay action changed')
                ages = np.arange(count)
                other[t - ages, ages] = poses.cpu().numpy()
                active = VIOState(updated.h[:, :horizon].contiguous(),
                                  updated.c[:, :horizon].contiguous(),
                                  updated.tau[:horizon].contiguous())
                # Independently replay the first fork, unbatched, across all horizons.
                if t <= horizon + 1:
                    if t == 1:
                        audit_state = state
                    audit_action = forced[:1] if t == 1 else info['a']
                    model.current_feature = None
                    audit_pose, audit_state, _ = model.inference_step(
                        x, y, w, audit_state, force_visual=audit_action)
                    torch.testing.assert_close(audit_pose[0], poses[t - 1], rtol=1e-4, atol=3e-6)
            state = next_state
            t += 1
            if t == n:
                return reference, other, calls, probability
    raise ValueError(f'expected {n} intervals, found {t}')


def transforms(poses):
    rotations = Rotation.from_euler('xyz', poses[..., :3].reshape(-1, 3)).as_matrix()
    matrices = np.zeros((*poses.shape[:-1], 4, 4), dtype=np.float64)
    matrices[..., :3, :3] = rotations.reshape(*poses.shape[:-1], 3, 3)
    matrices[..., :3, 3] = poses[..., 3:]
    matrices[..., 3, 3] = 1
    return matrices


def endpoint_errors(poses, targets):
    pred = np.broadcast_to(np.eye(4), (len(poses), 4, 4))
    gt = pred
    translations, angles = [], []
    for k in range(poses.shape[1]):
        pred = pred @ transforms(poses[:, k])
        gt = gt @ transforms(targets[:, k])
        translations.append(np.linalg.norm(pred[:, :3, 3] - gt[:, :3, 3], axis=-1))
        residual = gt[:, :3, :3].transpose(0, 2, 1) @ pred[:, :3, :3]
        angles.append(np.rad2deg(Rotation.from_matrix(residual).magnitude()))
    return np.stack(translations, axis=1), np.stack(angles, axis=1)


def score(reference, other, calls, probability, gt, horizons):
    last = max(horizons)
    starts = np.arange(1, len(reference) - last)
    idx = starts[:, None] + np.arange(last + 1)
    factual, flipped, truth = reference[idx], other[starts], gt[idx]
    if not np.isfinite(flipped).all():
        raise ValueError('incomplete alternate trajectory')
    mask = calls[starts, None, None]
    look = np.where(mask, factual, flipped)
    skip = np.where(mask, flipped, factual)
    lt, lr = endpoint_errors(look, truth)
    st, sr = endpoint_errors(skip, truth)
    # Positive gain means that calling at the fork reduced endpoint error.
    trans = (st - lt)[:, horizons]
    rot = (sr - lr)[:, horizons]
    now_skip, now_look, now_truth = [torch.from_numpy(v[:, 0]).double() for v in (skip, look, truth)]
    training_gain = (pose_loss_per_step(now_skip, now_truth) - pose_loss_per_step(now_look, now_truth)).numpy()
    raw = dict(start=starts, horizons=horizons, called=calls[starts], p_call=probability[starts],
               immediate_training_gain=training_gain,
               skip_trans_m=st[:, horizons], look_trans_m=lt[:, horizons],
               skip_rot_deg=sr[:, horizons], look_rot_deg=lr[:, horizons])
    stats = {}
    for col, h in enumerate(horizons):
        reversed_trans = trans[:, 0] * trans[:, col] < 0
        stats[str(h)] = dict(
            trans_flip_pct=float(100 * reversed_trans.mean()),
            immediate_skip_later_look_pct=float(100 * ((trans[:, 0] < 0) & (trans[:, col] > 0)).mean()),
            immediate_look_later_skip_pct=float(100 * ((trans[:, 0] > 0) & (trans[:, col] < 0)).mean()),
            mean_abs_trans_gain_mm=float(1000 * np.abs(trans[:, col]).mean()),
            flip_and_both_gaps_over_1mm_pct=float(100 * (reversed_trans & (np.abs(trans[:, 0]) > .001)
                                                          & (np.abs(trans[:, col]) > .001)).mean()),
            rot_flip_pct=float(100 * (rot[:, 0] * rot[:, col] < 0).mean()))
    return raw, dict(starts=len(starts), call_pct=float(100 * calls[starts].mean()), horizons=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True, type=Path)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--sequences', required=True, nargs='+')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--future', nargs='+', type=int, default=[3, 5])
    parser.add_argument('--limit', type=int, default=0, help='smoke-test interval count per route')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--memory-gib', type=float, default=4)
    args = parser.parse_args()
    horizons = sorted(set([0, *args.future]))
    if min(args.future) < 1:
        parser.error('future intervals must be positive')
    device = torch.device(args.device)
    if device.type == 'cuda':
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1, args.memory_gib * 2**30 / total), device)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    opt = load_opt(ck['opt'])
    if ck['stage'] != 2 or opt.pcm_version != 4 or opt.max_skip != 0:
        raise ValueError('expected a stage-2 PCM4 checkpoint with unrestricted policy actions')
    opt.data_dir = args.data_dir
    model = ReplayModel(opt)
    model.load_state_dict(ck['model'])
    del ck
    model.to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    for seq in args.sequences:
        torch.manual_seed(args.seed)
        part = data_partition(opt, seq)
        begin = time.monotonic()
        trajectories = collect(model, part, device, max(horizons), args.limit)
        raw, summary = score(*trajectories, np.asarray(part.poses_rel), horizons)
        summary.update(sequence=seq, seed=args.seed, ckpt=str(args.ckpt), seconds=time.monotonic() - begin)
        np.savez_compressed(args.out / f'{seq}.npz', **raw)
        (args.out / f'{seq}.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
