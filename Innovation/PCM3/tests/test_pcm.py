"""PCM v3 invariants, recipe pieces and the checkpoint contract, checked with small inputs on the CPU or GPU."""
import math
import json
import os
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from crvio import losses as L  # noqa: E402
from crvio import pcm_losses as PL  # noqa: E402
from crvio import recipe as RC  # noqa: E402
from crvio.config import PRESETS, apply_preset, build_parser, load_opt  # noqa: E402
from crvio.evaluation import make_policy_fn  # noqa: E402
from crvio.geometry import euler_to_matrix, rotation_error, so3_exp, so3_log  # noqa: E402
from crvio.perturb import PerturbConfig, apply_perturbation  # noqa: E402
from crvio.pcm import PredictiveCommonMotion  # noqa: E402
from crvio.vio import LEGACY_SNAPSHOT, PCM12_SNAPSHOT, PCMVIO, RiskBucketPolicy, VIOState, build_model  # noqa: E402
from train_crvio import load_pretrained_model  # noqa: E402
from utils.utils import eulerAnglesToRotationMatrix, euler_from_matrix  # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
B, T, IMG_H, IMG_W = 3, 6, 64, 128
# The preset PCM3, and the same without the gated complement (pcm_complement false): both code paths of fuse.
BOTH = ['PCM3', 'PCM3_nocomp']


def make_opt(preset='PCM3', *extra):
    base = ['--preset', preset] if preset != 'PCM3_nocomp' else ['--preset', 'PCM3', '--pcm_complement', 'false']
    return apply_preset(build_parser().parse_args(
        base + ['--img_w', str(IMG_W), '--img_h', str(IMG_H), '--b_R', '0.01', '--b_d', '0.5', *extra]))


def make_model(preset='PCM3', *extra):
    torch.manual_seed(0)
    return build_model(make_opt(preset, *extra)).to(DEVICE)


def make_batch(b=B, t=T):
    torch.manual_seed(1)
    imgs = 0.2 * torch.randn(b, t + 1, 3, IMG_H, IMG_W, device=DEVICE)
    imus = torch.randn(b, 10 * t + 1, 6, device=DEVICE)
    mask = torch.ones(b, 10 * t + 1, 1, device=DEVICE)
    gt = 0.01 * torch.randn(b, t, 6, device=DEVICE)
    q = torch.ones(b, t, device=DEVICE)
    return imgs, imus, mask, gt, q


@pytest.fixture
def exact(monkeypatch):
    """float64 on CPU: agreement between code paths is checked at 1e-10, so a real logic
    difference cannot hide behind float32 rounding, which untrained deep nets amplify."""
    monkeypatch.setattr(sys.modules[__name__], 'DEVICE', torch.device('cpu'))
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def grad_norm(params):
    return sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)


def stage2_terms(model, temp=1.0):
    imgs, imus, mask, gt, q = make_batch()
    out = model.forward_train(imgs, imus, mask, stage=2, temp=temp)
    return out, L.stage2_loss(out, gt, q, model.opt)


# ------------------------------------------------------------------ geometry
def test_euler_matches_baseline_and_label_convention():
    for _ in range(20):
        e = np.random.uniform(-0.4, 0.4, 3)
        ours = euler_to_matrix(torch.as_tensor(e)).numpy()
        assert np.allclose(ours, eulerAnglesToRotationMatrix(e), atol=1e-12)
        M = np.eye(4)
        M[:3, :3] = ours
        assert np.allclose(euler_from_matrix(M), e, atol=1e-9)


def test_so3_log_exp_against_scipy():
    phi = np.random.uniform(-1.0, 1.0, (64, 3))
    R = Rotation.from_rotvec(phi).as_matrix()
    assert np.allclose(so3_exp(torch.as_tensor(phi)).numpy(), R, atol=1e-10)
    assert np.allclose(so3_log(torch.as_tensor(R)).numpy(), phi, atol=1e-8)


def test_so3_gradients_finite_at_identity():
    euler = torch.zeros(4, 3, requires_grad=True, dtype=torch.float32)
    err = rotation_error(euler_to_matrix(euler), euler_to_matrix(torch.zeros(4, 3)))
    (err ** 2).sum().backward()
    assert torch.isfinite(euler.grad).all()
    phi = torch.zeros(4, 3, requires_grad=True, dtype=torch.float32)
    so3_exp(phi).sum().backward()
    assert torch.isfinite(phi.grad).all()


# ------------------------------------------------------------------ checkpoint contract
CONTRACT = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'pcm3_state_keys.json')))


def test_state_dict_keys_order_and_shapes_match_the_v3_contract():
    """(h) Keys, their order (= parameters() order used by --resume optimizer states and the EMA) and shapes at the
    default sizes, as in tests/data/pcm3_state_keys.json. Rename or reorder nothing in PCMVIO / PCM; new parameters go
    after the existing ones."""
    model = build_model(apply_preset(build_parser().parse_args(['--preset', 'PCM3'])))
    assert [[k, list(v.shape)] for k, v in model.state_dict().items()] == CONTRACT['PCM3']['state_dict']
    assert [n for n, _ in model.named_parameters()] == CONTRACT['PCM3']['parameters']
    names = [n for n, _ in model.PCM_net.named_parameters()]
    assert names[:5] == ['gate_a', 'gate_c', 'gain_alpha', 'gain_beta', 'q_raw']
    assert not any('gate_counts' in k for k in model.state_dict())


def test_v3_checkpoint_options_load_and_older_designs_are_refused():
    v3 = vars(make_opt('PCM3'))
    model = build_model(load_opt(v3))
    assert isinstance(model, PCMVIO) and model.PCM_net.complement and v3['pcm_version'] == 3
    v2 = {k: v for k, v in v3.items() if k != 'pcm_version'}          # PCM / PCMC checkpoints carry no pcm_version
    for old in (dict(v2, preset='PCMC', pcm_phi_var=False, pcm_detach_gain=True, lambda_pi=0.01),
                dict(v3, preset='PCM', pcm_version=2)):
        with pytest.raises(ValueError, match=PCM12_SNAPSHOT):
            build_model(load_opt(old))
    with pytest.raises(ValueError, match=LEGACY_SNAPSHOT):
        build_model(load_opt(dict(v2, preset='BM', fusion='direct')))


def test_presets_keep_the_recipe_and_drop_the_v2_options():
    assert sorted(PRESETS) == ['PCM3', 'PCM4', 'PCM5', 'PCM6', 'PCM6v2', 'PCM6v3', 'PCM6v4', 'PCM7', 'PCM7v2']
    assert build_parser().get_default('preset') == 'PCM3'
    a = vars(apply_preset(build_parser().parse_args([])))
    assert a['preset'] == 'PCM3' and a['pcm_version'] == 3 and a['lambda_fuse'] == 0.05 and a['pcm_complement']
    assert a['pcm_gate'] and a['pcm_tau_max'] == 9.0
    assert a['fusion'] == 'pcm' and a['direct_hidden'] == 1244 and a['gyro_shortcut'] and a['speed_balance']
    assert a['optimizer'] == 'adamw' and a['ema_decay'] > 0 and a['stage2_freeze_visual'] and a['target_usage'] > 0
    assert a['perturb'] == 'mixed' and 'blank' in a['visual_types'] and a['still_aug'] > 0
    assert a['policy_signal'] == 'full'
    for opt in (make_opt('PCM3'), make_opt('PCM4')):
        assert opt.policy_type == 'mlp' and not opt.policy_rel_drift
        assert not opt.s0_use_xi and opt.fuse_frozen_weight == 1.0
    for gone in (('--use_prior', 'true'), ('--pcm_phi_var', 'true'), ('--pcm_detach_gain', 'false'),
                 ('--lambda_pi', '0.01'), ('--preset', 'PCMC')):
        with pytest.raises(SystemExit):             # options of the older designs are gone
            make_opt('PCM3', *gone)
    with pytest.raises(ValueError):
        make_opt('PCM3', '--pcm_blocks', '16,32')


def test_ground_arm_command_line_parses():
    """The full training command of scripts/ground_arm.sh with the v3 preset."""
    args = ('--preset PCM3 --stage 1 --data_dir /root/VIO/data_ground --train_seq m2_bridge2 m2_street1 m2_switch '
            'm3_dynamic01 m3_shaturn01 m3_wheelfloat01 --val_seq m2_tree --test_seq m2_building2 m2_street2 '
            'm3_varyingillu01 m3_occlusion01 --img_cache /root/VIO/cache/ground_256x512 --dt 0.0666667 '
            '--epochs_stage1 40 --epochs_stage2 40 --workers 8 --gpu 0 --amp bf16 --batch_size 32 --lr_stage1 3.5e-4 '
            '--visual_types noise photometric occlusion blur blank --experiment_name pcm3_g --seed 1').split()
    opt = apply_preset(build_parser().parse_args(args))
    assert opt.pcm_complement and opt.amp == 'bf16' and opt.batch_size == 32 and opt.seed == 1
    assert opt.pcm_version == 3 and opt.lambda_fuse == 0.05 and opt.dt == pytest.approx(0.0666667)
    assert opt.visual_types == ['noise', 'photometric', 'occlusion', 'blur', 'blank']


# ------------------------------------------------------------------ inference invariants
@pytest.mark.parametrize('preset', BOTH)
def test_no_visual_path_does_not_depend_on_images(preset):
    model = make_model(preset).eval()
    imgs, imus, mask, _, _ = make_batch()
    windows = model.imu_windows(imus, mask, T)
    state = model.init_state(B, DEVICE)
    zero = torch.zeros(B, 1, device=DEVICE)
    a = model.inference_step(imgs[:, 0], imgs[:, 1], windows[:, 0], state, force_visual=zero)
    b = model.inference_step(imgs[:, 2] * 0.3, imgs[:, 4] + 0.2, windows[:, 0], state, force_visual=zero)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1].h, b[1].h) and torch.equal(a[1].tau, b[1].tau)
    assert torch.equal(a[2]['pcm']['lv_p'], b[2]['pcm']['lv_p'])


@pytest.mark.parametrize('preset', BOTH)
def test_visual_encoder_really_skipped(preset):
    model = make_model(preset).eval()
    calls = []
    model.Feature_net.conv1.register_forward_hook(lambda m, i, o: calls.append(i[0].shape[0]))
    imgs, imus, mask, _, _ = make_batch()
    windows = model.imu_windows(imus, mask, T)
    state = model.init_state(B, DEVICE)
    model.inference_step(imgs[:, 0], imgs[:, 1], windows[:, 0], state, force_visual=torch.zeros(B, 1, device=DEVICE))
    assert calls == []
    a = torch.tensor([[1.], [0.], [1.]], device=DEVICE)
    model.inference_step(imgs[:, 0], imgs[:, 1], windows[:, 0], state, force_visual=a)
    assert calls == [2]      # only the two samples that called vision


@pytest.mark.parametrize('preset', BOTH)
def test_mixed_batch_returns_the_right_candidate_and_no_state_mutation(exact, preset):
    model = make_model(preset).eval()
    imgs, imus, mask, _, _ = make_batch()
    windows = model.imu_windows(imus, mask, T)
    state = VIOState(torch.randn(2, B, 1024), torch.randn(2, B, 1024), torch.full((B, 1), 0.2))
    before = [x.clone() for x in state]
    ones, zeros = torch.ones(B, 1), torch.zeros(B, 1)
    mixed = torch.tensor([[1.], [0.], [1.]])
    call = lambda a: model.inference_step(imgs[:, 0], imgs[:, 1], windows[:, 0], state, force_visual=a)
    p1, s1, _ = call(ones)
    p0, s0, _ = call(zeros)
    pm, sm, info = call(mixed)
    assert all(torch.equal(x, y) for x, y in zip(state, before))
    assert not torch.allclose(p1, p0)
    for i, use in enumerate([True, False, True]):
        ref_p, ref_s = (p1, s1) if use else (p0, s0)
        assert torch.allclose(pm[i], ref_p[i], atol=1e-10)
        assert torch.allclose(sm.h[:, i], ref_s.h[:, i], atol=1e-10)
        assert torch.allclose(sm.tau[i], ref_s.tau[i], atol=1e-10)
    assert len(sm) == 3                                        # VIOState is (h, c, tau) again
    assert torch.allclose(info['elapsed'], torch.full((B, 1), 0.3))
    # (e) a call resets tau, a skipped interval adds dt
    assert sm.tau[[0, 2], 0].tolist() == [0.0, 0.0] and sm.tau[1, 0].item() == pytest.approx(0.3)


def train_infer_agreement(model, imgs, imus, mask, out, sched):
    """Inference with the schedule of a training forward must reproduce the selected candidate, tau and the prior."""
    res, _ = model.forward_infer(imgs, imus, mask, schedule=sched)
    sel = torch.where(sched[..., None] > 0.5, out['pose1'], out['pose0'])
    assert torch.allclose(res['pose'], sel, atol=1e-10)
    assert torch.allclose(res['elapsed'], out['tau'], atol=1e-12)
    assert torch.allclose(res['pcm_lv_p'], out['lv_p'], atol=1e-10)
    called = sched[..., None] > 0.5        # diagnostics of T^1 where vision was called, the prior's elsewhere
    assert torch.allclose(res['pcm_k'][called[..., 0]], out['k'][called[..., 0]], atol=1e-10)
    assert torch.allclose(res['pcm_p_still'][called], out['p_still'][called], atol=1e-10)
    return res


@pytest.mark.parametrize('preset', BOTH)
def test_train_and_inference_paths_agree(exact, preset):
    """(g) Stage 1 with a fixed schedule, and stage 2 with its own straight-through decisions replayed at inference."""
    model = make_model(preset).eval()
    imgs, imus, mask, gt, q = make_batch()
    sched = torch.ones(B, T)
    sched[:, 2:5] = 0
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    res = train_infer_agreement(model, imgs, imus, mask, out, sched)
    # the prior reads log tau and steps: the masked run must change them
    assert res['elapsed'][0, :, 0].tolist() == pytest.approx([0.1, 0.1, 0.1, 0.2, 0.3, 0.4])
    torch.manual_seed(5)
    out2 = model.forward_train(imgs, imus, mask, stage=2, temp=1.0)
    a = out2['a'][..., 0]
    assert 0 < float(a[:, 1:].sum()) < a[:, 1:].numel()        # both decisions occur in the replay
    train_infer_agreement(model, imgs, imus, mask, out2, a)


@pytest.mark.parametrize('preset', BOTH)
def test_chunked_inference_carries_state_and_tau(exact, preset):
    model = make_model(preset).eval()
    imgs, imus, mask, _, _ = make_batch(b=1, t=T)
    schedule = torch.tensor([[1, 0, 0, 0, 0, 0]], dtype=torch.float64)
    whole, _ = model.forward_infer(imgs, imus, mask, schedule=schedule)
    first, st = model.forward_infer(imgs[:, :4], imus[:, :31], mask[:, :31], schedule=schedule[:, :3])
    second, _ = model.forward_infer(imgs[:, 3:], imus[:, 30:], mask[:, 30:], state=st, is_first=False,
                                    schedule=schedule[:, 3:])
    assert torch.allclose(whole['pose'], torch.cat([first['pose'], second['pose']], 1), atol=1e-10)
    assert second['elapsed'][0, 0, 0].item() == pytest.approx(0.3)


def test_full_vision_without_policy_never_builds_the_no_visual_path():
    model = make_model('PCM3', '--use_policy', 'false').eval()
    assert model.Policy_net is None
    calls = []
    orig = model._decode
    model._decode = lambda *a: (calls.append(1), orig(*a))[1]
    imgs, imus, mask, _, _ = make_batch()
    out, _ = model.forward_infer(imgs, imus, mask)
    assert len(calls) == T and 'pose0' not in out and out['a'].all()


@pytest.mark.parametrize('preset', BOTH)
def test_rejected_vision_equals_no_vision(exact, preset):
    """(f) pi = 0: T^1 and T^0 of every interval are exactly equal (pose, state), in training and inference."""
    model = make_model(preset).eval()
    with torch.no_grad():
        model.PCM_net.gate_a.fill_(-1e4)          # pi = 0: every image rejected
    imgs, imus, mask, gt, q = make_batch()
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T))
    assert torch.equal(out['pose1'], out['pose0'])
    assert float(out['pi'].abs().max()) == 0.0
    windows = model.imu_windows(imus, mask, T)
    state = VIOState(torch.randn(2, B, 1024), torch.randn(2, B, 1024), torch.full((B, 1), 0.2))
    p1, s1, _ = model.inference_step(imgs[:, 0], imgs[:, 1], windows[:, 0], state, force_visual=torch.ones(B, 1))
    p0, s0, i0 = model.inference_step(imgs[:, 0], imgs[:, 1], windows[:, 0], state, force_visual=torch.zeros(B, 1))
    assert torch.equal(p1, p0) and torch.equal(s1.h, s0.h) and torch.equal(s1.c, s0.c)
    assert torch.equal(p0, i0['pose0'])
    assert (s1.tau == 0).all() and torch.allclose(s0.tau, torch.full((B, 1), 0.3))   # a rejected call is still a call


@pytest.mark.parametrize('preset', BOTH)
def test_no_vision_path_ignores_images_over_a_sequence(preset):
    model = make_model(preset).eval()
    imgs, imus, mask, gt, q = make_batch()
    sched = torch.zeros(B, T, device=DEVICE)
    sched[:, 0] = 1
    r1, _ = model.forward_infer(imgs, imus, mask, schedule=sched)
    imgs2 = imgs.clone()
    imgs2[:, 2:] = torch.randn_like(imgs2[:, 2:])
    r2, _ = model.forward_infer(imgs2, imus, mask, schedule=sched)
    assert torch.allclose(r1['pose'][:, 2:], r2['pose'][:, 2:], atol=1e-5)


def test_prior_mean_is_capped_in_tau_and_sigma_p_grows_linearly_past_the_cap(exact):
    """(c) z_hat and the V_p part read the tau feature capped at pcm_tau_max (9); var_p = exp(V_p) + q * steps keeps
    growing, linearly in steps, past the cap."""
    model = make_model('PCM3').eval()
    fi = torch.randn(2, 256)
    h = torch.randn(2, 1024)
    dt = model.opt.dt
    at = lambda steps: model._inertial_branch(fi, h, torch.full((2, 1), steps * dt))
    assert not torch.allclose(at(9)['z_hat'], at(3)['z_hat'])
    var = {n: at(n)['lv_p'].exp() for n in (9, 12, 20, 50)}
    for n in (12, 20, 50):
        assert torch.allclose(at(n)['z_hat'], at(9)['z_hat'], atol=1e-12)
    q = model.PCM_net.q()
    assert torch.allclose(q, torch.full((2,), 0.01), atol=1e-12)
    for n in (12, 20, 50):
        assert torch.allclose(var[n] - var[9], (n - 9) * q.expand(2, 2), atol=1e-10)
    with torch.no_grad():
        model.PCM_net.q_raw.fill_(0.0)                          # q = log 2: the slope follows q
    v2 = {n: at(n)['lv_p'].exp() for n in (20, 50)}
    assert torch.allclose(v2[50] - v2[20], torch.full((2, 2), 30 * np.log(2.0)), atol=1e-10)


def test_innovation_is_centred_and_the_interval_rule_follows_tau(exact):
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T))
    expect = (out['vb']['z'] - out['z_hat']).reshape(-1, model.PCM_net.z_dim).mean(0)
    assert torch.allclose(model.PCM_net.eps_mean, expect)
    net = model.PCM_net.eval()
    zh = torch.randn(4, net.z_dim)
    with torch.no_grad():
        net.eps_mean.copy_(torch.randn(net.z_dim))
    _, info = net.fuse(torch.randn(4, 256), zh, torch.zeros(4, 2), zh + net.eps_mean, torch.zeros(4, 2),
                       torch.randn(4, 256))
    assert float(info['nis'].abs().max()) < 1e-12                  # a constant offset is no innovation
    # tau restarts at every call (rejected or not); the interval rule reads it; training replays the same tau
    model.eval()
    with torch.no_grad():
        model.PCM_net.gate_a.fill_(-1e4)
    res, st = model.forward_infer(imgs, imus, mask, policy_fn=make_policy_fn('interval', 3, dt=model.opt.dt))
    assert res['a'][0, 1:, 0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]   # every 3rd interval
    assert torch.allclose(res['elapsed'][:, :, 0],
                          torch.tensor([1, 1, 2, 3, 1, 2], dtype=torch.float64).expand(B, T) * model.opt.dt)
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=res['a'][..., 0])
    assert torch.allclose(out['tau'], res['elapsed'])


def test_max_skip_forces_a_call_after_max_skip_intervals(exact):
    model = make_model('PCM3', '--max_skip', '3').eval()
    imgs, imus, mask, gt, q = make_batch()
    never = lambda s, elapsed: (torch.zeros_like(elapsed), torch.zeros_like(elapsed))
    res, _ = model.forward_infer(imgs, imus, mask, policy_fn=never)
    assert res['a'][0, :, 0].tolist() == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def test_stillness_probability_scales_the_translation(exact):
    """(d) p_still -> 1 (stillness logit +50 for every code): the translation of both candidates is ~0 in training and
    inference, the rotation is unchanged; p_still -> 0 restores the regressor's translation."""
    model = make_model('PCM3').eval()
    imgs, imus, mask, gt, q = make_batch()
    sched = torch.ones(B, T)
    sched[:, 2:4] = 0
    outs = {}
    for bias in (50.0, -50.0):
        with torch.no_grad():
            model.PCM_net.H_still.weight.zero_()
            model.PCM_net.H_still.bias.fill_(bias)
        outs[bias] = (model.forward_train(imgs, imus, mask, stage=1, schedule=sched),
                      model.forward_infer(imgs, imus, mask, schedule=sched)[0])
    (still, still_inf), (moving, moving_inf) = outs[50.0], outs[-50.0]
    assert float(still['p_still'].min()) > 1 - 1e-12 and float(moving['p_still'].max()) < 1e-12
    for key in ('pose1', 'pose0'):
        assert float(still[key][..., 3:].abs().max()) < 1e-12
        assert float(moving[key][..., 3:].abs().max()) > 1e-3
        assert torch.allclose(still[key][..., :3], moving[key][..., :3], atol=1e-12)
    assert float(still_inf['pose'][..., 3:].abs().max()) < 1e-12
    assert float(still_inf['pcm_p_still'].min()) > 1 - 1e-12


# ------------------------------------------------------------------ PCM+ complement
def test_complement_carries_the_image_feature_scaled_by_the_gain():
    model = make_model('PCM3').eval()
    net = model.PCM_net
    assert net.complement and net.Phi[0].in_features == net.z_dim + 2 * 256
    assert not make_model('PCM3_nocomp').PCM_net.complement
    x_i, zh, lv = torch.randn(3, 256, device=DEVICE), torch.randn(3, net.z_dim, device=DEVICE), torch.zeros(3, 2, device=DEVICE)
    z_v = zh + net.eps_mean                                    # no innovation: only the complement differs
    xa, xb = torch.randn(3, 256, device=DEVICE), torch.randn(3, 256, device=DEVICE)
    fa, ia = net.fuse(x_i, zh, lv, z_v, lv, xa)
    fb, _ = net.fuse(x_i, zh, lv, z_v, lv, xb)
    assert float((fa - fb).abs().max()) > 1e-4                 # the image feature reaches Phi
    with pytest.raises(AssertionError):                        # PCM+ needs the image feature with every image
        net.fuse(x_i, zh, lv, z_v, lv)
    with torch.no_grad():
        net.gate_a.fill_(-1e4)                                 # rejected: the complement vanishes too
    fa0, _ = net.fuse(x_i, zh, lv, z_v, lv, xa)
    fb0, _ = net.fuse(x_i, zh, lv, z_v, lv, xb)
    f_none, _ = net.fuse(x_i, zh, lv)
    assert torch.allclose(fa0, fb0) and torch.allclose(fa0, f_none)


FUSE_SCALARS = ('gain_alpha', 'gain_beta', 'gate_a', 'gate_c')


def test_lstm_input_uses_the_detached_gain_and_mu_loss_the_live_one():
    """The pose loss must not open the gate (or raise the gain) to get more image: the LSTM input f reaches none of
    alpha, beta, a, c (sg g in mu and in the complement); mu_loss = sg(z_hat) + gain(g) * sg(eps) reaches only them."""
    net = make_model('PCM3').PCM_net.train()
    x_i = torch.randn(3, 256, device=DEVICE)
    zh = torch.randn(3, net.z_dim, device=DEVICE, requires_grad=True)
    lv = torch.zeros(3, 2, device=DEVICE)
    z_v = (zh.detach() + torch.randn(3, net.z_dim, device=DEVICE)).requires_grad_()
    f, info = net.fuse(x_i, zh, lv, z_v, lv + 0.5, torch.randn(3, 256, device=DEVICE))
    f.sum().backward()
    for n in FUSE_SCALARS:
        assert getattr(net, n).grad is None or float(getattr(net, n).grad.abs().max()) == 0.0, n
    w = net.Phi[0].weight.grad
    assert float(w[:, -256:].abs().sum()) > 0                 # Phi learns from the complement
    assert float(z_v.grad.abs().sum()) > 0                    # and from the innovation
    net.zero_grad()
    zh.grad = z_v.grad = None
    info['mu_loss'].pow(2).sum().backward()
    assert zh.grad is None and z_v.grad is None
    assert all(float(getattr(net, n).grad.abs().sum()) > 0 for n in FUSE_SCALARS)
    assert sorted(n for n, p in net.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0) \
        == sorted(FUSE_SCALARS)


def test_gain_and_gate_start_at_the_v2_values_with_the_parameter_scale():
    net = make_model('PCM3').PCM_net
    assert net.PARAM_SCALE == 10.0
    alpha, beta = net.gain_params()
    a, c = net.gate_params()
    for v, ref in ((alpha, 1.0), (beta, 0.0), (a, 4.0), (c, 1.6)):
        assert torch.allclose(v, torch.full((2,), ref, device=DEVICE), atol=1e-6)
    assert torch.allclose(torch.sigmoid(a - c * 2.5), torch.full((2,), 0.5, device=DEVICE), atol=1e-6)     # pi = 0.5 at NIS 2.5
    with torch.no_grad():                                      # one unit of the raw parameter = PARAM_SCALE units
        net.gain_alpha.add_(0.1)
        net.gate_a.add_(0.1)
    assert torch.allclose(net.gain_params()[0], torch.full((2,), 2.0, device=DEVICE)) and torch.allclose(
        net.gate_params()[0], torch.full((2,), 5.0, device=DEVICE))


# ------------------------------------------------------------------ gradient plumbing and objectives
@pytest.mark.parametrize('preset', BOTH)
def test_every_module_trains_in_both_stages_and_infers(preset):
    model = make_model(preset).train()
    imgs, imus, mask, gt, q = make_batch()
    blank = torch.zeros(B, T, device=DEVICE)
    blank[0, 1:4] = 1
    frozen = torch.zeros(B, T, device=DEVICE)
    frozen[0, 2:4] = 1
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=L.stage1_schedule(B, T, model.opt, DEVICE))
    terms = L.stage1_loss(out, gt, q, model.opt, blank=blank, frozen=frozen)
    for key in ('pose', 'pose0', 'ground_v', 'ground_p', 'var_v', 'var_p', 'xpred', 'still', 'fuse', 'total'):
        assert torch.isfinite(terms[key]), key
    assert 'pi_loss' not in terms
    terms['total'].backward()
    L.diagnostics(out)
    dead = [n for n, p in model.named_parameters() if p.grad is None and not n.startswith('Policy_net')]
    assert dead == [], dead
    for n in FUSE_SCALARS + ('q_raw',):
        assert float(getattr(model.PCM_net, n).grad.abs().sum()) > 0, n
    model.zero_grad()
    out, terms = stage2_terms(model)
    terms['total'].backward()
    assert torch.isfinite(terms['total']) and 'p' in out
    assert model.Policy_net.net[0].in_features == model.PCM_net.z_dim + 1024 + 6 + 1
    model.eval()
    res, _ = model.forward_infer(imgs, imus, mask)
    assert res['pose'].shape == (B, T, 6)
    off = make_model(preset, '--pcm_gate', 'false').train()          # ablation: pi = 1, a and c unused
    out = off.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    assert float(out['pi'].min()) == 1.0
    L.stage1_loss(out, gt, q, off.opt, blank=blank, frozen=frozen)['total'].backward()
    assert off.PCM_net.gate_a.grad is None and float(off.PCM_net.gain_alpha.grad.abs().sum()) > 0


def test_straight_through_is_hard_forward_and_soft_backward():
    model = make_model('PCM3').train()
    out, terms = stage2_terms(model)
    assert set(out['a'].detach().unique().tolist()) <= {0.0, 1.0}
    terms['pose'].backward()
    assert grad_norm(model.Policy_net.parameters()) > 0


def test_policy_cost_does_not_train_the_estimator_by_default():
    for extra, leaks in (((), False), (('--policy_detach_features', 'false'), True)):
        model = make_model('PCM3', *extra).train()
        _, terms = stage2_terms(model)
        terms['cost'].backward()
        est = [p for n, p in model.named_parameters() if not n.startswith('Policy_net')]
        assert grad_norm(model.Policy_net.parameters()) > 0
        assert (grad_norm(est) > 0) == leaks
        # the prior log variances reach the policy only as a detached signal
        assert grad_norm(model.PCM_net.V_p.parameters()) == 0


def test_policy_signal_zero_removes_the_prior_variances_from_the_policy_input():
    full, zero = make_model('PCM3').eval(), make_model('PCM3', '--policy_signal', 'zero').eval()
    ib = full._inertial_branch(torch.randn(2, 256, device=DEVICE), torch.randn(2, 1024, device=DEVICE),
                               torch.full((2, 1), 0.3, device=DEVICE))
    seen = []
    for m in (full, zero):
        m.Policy_net.net[0].register_forward_hook(lambda mod, inp, out: seen.append(inp[0]))
        m._policy_logits(ib, torch.randn(2, 1024, device=DEVICE), torch.full((2, 1), 0.3, device=DEVICE))
    z = full.PCM_net.z_dim + 1024
    assert torch.equal(seen[0][:, z:z + 2], ib['lv_p']) and (seen[0][:, z + 2:z + 6] == 0).all()
    assert (seen[1][:, z:z + 6] == 0).all()


def test_stage1_policy_frozen_and_schedule_followed():
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    sched = L.sample_deploy_schedule(B, T, 0.1, 10.0, 0.1, DEVICE)
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    L.stage1_loss(out, gt, q, model.opt)['total'].backward()
    assert grad_norm(model.Policy_net.parameters()) == 0
    assert torch.equal(out['a'][..., 0], sched.index_fill(1, torch.tensor([0], device=DEVICE), 1.0))


def test_stage1_supervises_the_no_visual_candidate_from_t0_from_step():
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    sched = L.sample_deploy_schedule(B, T, 0.1, 10.0, 0.1, DEVICE)
    with torch.no_grad():   # only the gradient reaching T^0 is inspected
        out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    pose0 = out['pose0'].clone().requires_grad_()
    terms = L.stage1_loss(dict(out, pose0=pose0), gt, q, model.opt)
    terms['total'].backward()
    ref = pose0.detach().clone().requires_grad_()
    L.pose_loss_per_step(ref[:, 1:], gt[:, 1:]).mean().backward()
    assert terms['pose0'].item() > 0
    assert torch.allclose(pose0.grad, ref.grad, rtol=1e-5, atol=0)
    pose0.grad = None
    L.stage1_loss(dict(out, pose0=pose0), gt, q, make_opt('PCM3', '--lambda_0', '0'))['total'].backward()
    assert pose0.grad.abs().max() == 0


def test_no_visual_supervision_skips_the_zero_state_step():
    """Step 0 starts from the zero state: T^0 cannot observe speed there, so its pose loss (stage 1 and 2) may not
    reach it; --t0_from_step 0 restores the every-interval loss."""
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    sched = L.sample_deploy_schedule(B, T, 0.1, 10.0, 0.1, DEVICE)
    with torch.no_grad():
        out1 = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
        out2 = model.forward_train(imgs, imus, mask, stage=2, temp=1.0)
    for opt_args, step0_free in (((), True), (('--t0_from_step', '0'), False)):
        opt = make_opt('PCM3', *opt_args)
        p1, p2 = out1['pose0'].clone().requires_grad_(), out2['pose0'].clone().requires_grad_()
        L.stage1_loss(dict(out1, pose0=p1), gt, q, opt)['total'].backward()
        L.stage2_loss(dict(out2, pose0=p2), gt, q, opt)['total'].backward()
        for g in (p1.grad, p2.grad):
            assert (g[:, 0].abs().max() == 0) == step0_free and g[:, 1:].abs().max() > 0


def test_stage2_anchor_supervises_both_candidates_and_keeps_the_policy_signal():
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    with torch.no_grad():
        out = model.forward_train(imgs, imus, mask, stage=2, temp=1.0)
    a = torch.ones(B, T, 1, device=DEVICE).requires_grad_()
    pose0, pose1 = out['pose0'].clone().requires_grad_(), out['pose1'].clone().requires_grad_()
    L.stage2_loss(dict(out, a=a, pose0=pose0, pose1=pose1), gt, q, model.opt)['total'].backward()
    assert (pose1.grad.abs().sum(-1) > 0).all()                 # T1 learns at every interval
    assert (pose0.grad[:, 1:].abs().sum(-1) > 0).all() and (pose0.grad[:, 0] == 0).all()   # from t0_from_step
    pose1.data[:, 1] = gt[:, 1]                                 # vision would help at step 1
    a.grad = None
    L.stage2_loss(dict(out, a=a, pose0=pose0, pose1=pose1), gt, q, model.opt)['total'].backward()
    assert bool((a.grad[:, 1, 0] < 0).all())                    # pushes towards calling vision there


def test_pcm_terms_weight_and_stage2_scaling():
    """Stage 2 adds the PCM terms with eta_r; stage 1 at full weight."""
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    with torch.no_grad():
        o1 = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
        o2 = model.forward_train(imgs, imus, mask, stage=2, temp=1.0)
    t1 = L.stage1_loss(o1, gt, q, model.opt)
    assert torch.allclose(t1['total'], t1['pose'] + model.opt.lambda_0 * t1['pose0'] + t1['pcm'])
    t2 = L.stage2_loss(o2, gt, q, model.opt)
    assert torch.allclose(t2['total'], t2['pose'] + model.opt.lambda_c * t2['cost'] + model.opt.eta_r * t2['pcm'])


# ------------------------------------------------------------------ PCM losses and statistics
def test_gain_starts_at_the_variance_ratio_and_calibration_trains_only_the_variance_heads():
    """k = sigmoid(alpha (lp - lv) + beta) from detached log variances, = var_p / (var_p + var_v) at init; the V heads
    read detached features, so only the calibration NLL trains them (and q), and it never reaches the encoders."""
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    assert torch.allclose(out['k'], torch.sigmoid(out['lv_p'] - out['vb']['lv_v']), atol=1e-6)
    L.pose_loss_per_step(out['pose1'], gt).mean().backward()
    for n, p in model.PCM_net.named_parameters():
        if n.startswith(('V_p.', 'V_v.', 'q_raw')):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, n
    model.zero_grad()
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    terms = PL.pcm_terms(out, gt, q, None, model.opt)
    (terms['var_v'] + terms['var_p']).backward()
    assert float(model.PCM_net.V_v[-1].weight.grad.abs().sum()) > 0
    assert float(model.PCM_net.V_p[-1].weight.grad.abs().sum()) > 0
    assert float(model.PCM_net.q_raw.grad.abs().sum()) > 0          # q is trained by the var_p NLL
    for n, p in model.named_parameters():      # calibration trains the V heads and q, nothing else
        if not n.startswith(('PCM_net.V_p.', 'PCM_net.V_v.', 'PCM_net.q_raw')):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, n


def test_pose_loss_never_trains_the_fusion_scalars_and_the_fusion_loss_trains_only_them():
    """(a) The pose losses (T1, T0, stage-2 selection) reach none of alpha, beta, a, c; the fusion loss reaches exactly
    alpha, beta, a, c (not the encoders, P_i / P_v, the readout heads, Phi or the LSTM)."""
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    blank = torch.zeros(B, T, device=DEVICE)
    blank[0, 1:4] = 1
    sched = torch.ones(B, T, device=DEVICE)
    sched[:, 3:5] = 0
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    terms = L.stage1_loss(out, gt, q, model.opt, blank=blank)
    (terms['pose'] + terms['pose0']).backward()
    for n in FUSE_SCALARS:
        assert getattr(model.PCM_net, n).grad is None, n
    model.zero_grad()
    out, t2 = stage2_terms(model)
    t2['pose'].backward()
    for n in FUSE_SCALARS:
        assert getattr(model.PCM_net, n).grad is None, n
    model.zero_grad()
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    terms = L.stage1_loss(out, gt, q, model.opt, blank=blank)
    (model.opt.lambda_fuse * terms['fuse']).backward()
    touched = {n for n, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert touched == {'PCM_net.' + n for n in FUSE_SCALARS}, sorted(touched)


def small_pcm(gate=False):
    torch.manual_seed(0)
    return PredictiveCommonMotion(8, 8, (16, 32, 8, 0), 16, 8, gate=gate, complement=True)


def code_errors(gen, n, z_dim, shared, own):
    """Per-dimension errors with a shared component: (n, z_dim)."""
    return shared * torch.randn(n, z_dim, generator=gen) + own * torch.randn(n, z_dim, generator=gen)


def test_learned_gain_finds_the_optimum_under_correlated_errors():
    """(b) Prior and image errors share a component (e_p = s + n_p, e_v = s + n_v). The fused error e_p + k (e_v - e_p)
    is smallest at k* = var(n_p) / (var(n_p) + var(n_v)), below the independent-error gain var_p / (var_p + var_v) when
    the prior's own error is the smaller one (the v2 audit: k_rot 0.39 vs 0.16-0.23). Two groups with different
    variance ratios (so alpha and beta are both identified); only alpha, beta train, on the fusion loss as in
    pcm_terms (readout of mu_loss with detached heads against the truth)."""
    net = small_pcm(gate=False)
    groups = [dict(s2=1.0, p2=0.25, v2=1.0), dict(s2=1.0, p2=0.5, v2=0.75)]
    for gr in groups:
        var_p, var_v = gr['s2'] + gr['p2'], gr['s2'] + gr['v2']
        gr['lp'], gr['lv'] = np.log(var_p), np.log(var_v)
        gr['k_opt'] = gr['p2'] / (gr['p2'] + gr['v2'])
        gr['k_indep'] = var_p / (var_p + var_v)
    optim = torch.optim.Adam([net.gain_alpha, net.gain_beta], lr=3e-3)
    gen = torch.Generator().manual_seed(0)
    n, z = 256, net.z_dim
    for step in range(1500):
        zs, zh, zv, lp, lv = [], [], [], [], []
        for gr in groups:
            z_true = torch.randn(n, z, generator=gen)
            shared = np.sqrt(gr['s2']) * torch.randn(n, z, generator=gen)
            zs.append(z_true)
            zh.append(z_true + shared + np.sqrt(gr['p2']) * torch.randn(n, z, generator=gen))
            zv.append(z_true + shared + np.sqrt(gr['v2']) * torch.randn(n, z, generator=gen))
            lp.append(torch.full((n, 2), gr['lp']))
            lv.append(torch.full((n, 2), gr['lv']))
        zs, zh, zv, lp, lv = (torch.cat(x) for x in (zs, zh, zv, lp, lv))
        _, info = net.fuse(torch.zeros(2 * n, 8), zh, lp, zv, lv, torch.zeros(2 * n, 8))
        r, t, _ = net.readout(info['mu_loss'], detach_params=True)
        r0, t0, _ = net.readout(zs)
        loss = ((r - r0) ** 2).mean() + ((t - t0) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    alpha, beta = (x.detach() for x in net.gain_params())
    for gr in groups:
        k = torch.sigmoid(alpha * (gr['lp'] - gr['lv']) + beta)
        assert torch.allclose(k, torch.full((2,), gr['k_opt']), atol=0.04), (k, gr)
    k_a = torch.sigmoid(alpha * (groups[0]['lp'] - groups[0]['lv']) + beta)
    assert bool((groups[0]['k_indep'] - k_a > 0.12).all()), (k_a, groups[0]['k_indep'])


def test_fusion_loss_teaches_the_gate_to_close_on_confidently_wrong_images():
    """No gate label since v3: with clean images (small NIS, vision helps) and frozen-like ones (large NIS, the image
    is wrong), the fusion loss alone must close the gate on the wrong images and keep it open on the clean ones."""
    net = small_pcm(gate=True)
    optim = torch.optim.Adam([net.gain_alpha, net.gain_beta, net.gate_a, net.gate_c], lr=3e-3)
    gen = torch.Generator().manual_seed(1)
    n, z = 256, net.z_dim
    lp, lv = torch.zeros(2 * n, 2), torch.zeros(2 * n, 2)
    for step in range(1500):
        z_true = torch.randn(2 * n, z, generator=gen)
        zh = z_true + torch.randn(2 * n, z, generator=gen)
        e_v = 0.5 * torch.randn(2 * n, z, generator=gen)
        e_v[n:] = 3.0 * torch.randn(n, z, generator=gen)        # wrong images: large error, no relation to the truth
        _, info = net.fuse(torch.zeros(2 * n, 8), zh, lp, z_true + e_v, lv, torch.zeros(2 * n, 8))
        if step == 0:
            g0 = info['k'] * info['pi']          # clean ~0.49, wrong ~0.38
        r, t, _ = net.readout(info['mu_loss'], detach_params=True)
        r0, t0, _ = net.readout(z_true)
        loss = ((r - r0) ** 2).mean() + ((t - t0) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    # optimum per group: 0.8 (clean) and 0.1 (wrong); the per-sample NIS of the two groups overlaps, so the reachable
    # means are ~0.65 and ~0.19
    g = info['k'] * info['pi']
    clean, wrong = float(g[:n].mean()), float(g[n:].mean())
    assert clean > 0.55 and wrong < 0.25 and wrong < 0.6 * float(g0[n:].mean()) and clean - wrong > 0.35, (clean, wrong)


def test_xpred_target_is_detached_and_scale_free():
    z_v = torch.randn(4, 5, 8, requires_grad=True)
    z_hat = torch.randn(4, 5, 8, requires_grad=True)
    steps = torch.tensor([1.0, 2.0, 5.0, 9.0, 1.0]).expand(4, 5)
    w = torch.ones(4, 5)
    var = z_v.detach().reshape(-1, 8).var(0, unbiased=False)
    PL.xpred_loss(z_hat, z_v, steps, w, var).backward()
    assert z_v.grad is None and z_hat.grad is not None
    const = PL.xpred_loss(torch.zeros(4, 5, 8) + z_v.detach().reshape(-1, 8).mean(0), z_v, steps, w, var)
    assert 0.6 < float(const) < 1.4          # predicting the mean scores ~1 per dimension
    scaled = PL.xpred_loss(10 * z_hat.detach(), 10 * z_v.detach(), steps, w, 100 * var)
    assert torch.allclose(scaled, PL.xpred_loss(z_hat.detach(), z_v.detach(), steps, w, var), rtol=1e-4)


def test_zv_variance_is_an_ema_across_batches():
    model = make_model('PCM3').train()
    imgs, imus, mask, gt, q = make_batch()
    assert float(model.PCM_net.zv_var_n) == 0
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    first = out['zv_var'].clone()
    assert torch.allclose(first, out['vb']['z'].detach().reshape(-1, model.PCM_net.z_dim).var(0, unbiased=False))
    model.forward_train(2 * imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    assert float(model.PCM_net.zv_var_n) == 2 and not torch.equal(model.PCM_net.zv_var, first)
    model.eval()
    model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    assert float(model.PCM_net.zv_var_n) == 2                  # eval forwards leave the statistics alone


def test_nan_mean_marks_empty_classes():
    v = torch.ones(2, 3)
    assert torch.isnan(PL.nan_mean(v, torch.zeros(2, 3)))
    assert float(PL.nan_mean(v * 2, torch.ones(2, 3))) == 2.0


def test_adaptive_weights_are_bounded_and_stillness_is_class_balanced():
    ref = torch.tensor(1e-3)
    w_solved = PL.adaptive_weight(0.1, ref, torch.tensor(1e-9), PL.STILL_FLOOR)
    assert float(w_solved) == pytest.approx(0.1 * 1e-3 / PL.STILL_FLOOR)      # no blow-up when a term is solved
    assert float(PL.adaptive_weight(0.1, ref, torch.tensor(2.0), 0.1)) == pytest.approx(0.1 * 1e-3 / 2.0)
    target = torch.zeros(1, 40)
    target[0, :2] = 1.0                       # 5% positives
    logit = torch.full((1, 40), -3.0)
    w = torch.ones(1, 40)
    bal = PL.balanced_bce(logit, target, w)
    plain = torch.nn.functional.binary_cross_entropy_with_logits(logit, target)
    assert float(bal) > 3 * float(plain)      # missed positives count as much as all negatives together
    none = PL.balanced_bce(logit, torch.zeros(1, 40), w)
    assert torch.allclose(none, torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.zeros(1, 40)))


def test_weighted_mean_is_normalized_by_valid_samples():
    v = torch.tensor([[1.0, 100.0]])
    assert L.weighted_mean(v, torch.tensor([[1.0, 0.0]])).item() == pytest.approx(1.0)
    assert L.weighted_mean(v, torch.zeros(1, 2)).item() == 0.0


# ------------------------------------------------------------------ recipe
def test_gyro_shortcut_starts_at_zero_and_integrates_the_gyro():
    model = make_model('PCM3')
    assert torch.count_nonzero(model.gyro_W.weight) == 0
    w = torch.zeros(2, 4, 11, 7)
    w[..., 5] = 0.3          # rad/s about z for one interval of dt = 0.1 s
    rv = model.gyro_rotvec(w)
    assert torch.allclose(rv[..., 2], torch.full((2, 4), 0.03)) and torch.allclose(rv[..., :2], torch.zeros(2, 4, 2))


def test_gyro_shortcut_adds_to_both_candidates_in_train_and_inference(exact):
    model = make_model('PCM3').eval()
    with torch.no_grad():
        model.gyro_W.weight.copy_(torch.eye(3))
    imgs, imus, mask, gt, q = make_batch()
    sched = torch.ones(B, T)
    sched[:, 2:4] = 0
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    res, _ = model.forward_infer(imgs, imus, mask, schedule=sched)
    sel = torch.where(sched[..., None] > 0.5, out['pose1'], out['pose0'])
    assert torch.allclose(res['pose'], sel, atol=1e-10)
    rv = model.gyro_rotvec(model.imu_windows(imus, mask, T))
    with torch.no_grad():
        model.gyro_W.weight.zero_()
    out0 = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    assert torch.allclose(out['pose1'][:, 0, :3] - out0['pose1'][:, 0, :3], rv[:, 0], atol=1e-10)


def test_gyro_map_fit_recovers_a_known_axis_map():
    from types import SimpleNamespace
    rng = np.random.default_rng(0)
    M = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
    samples = []
    for _ in range(50):
        w = rng.normal(0, 0.2, (101, 6))
        w[:, 3:6] = np.repeat(rng.normal(0, 0.2, (10, 3)), 10, axis=0)[np.r_[0:100, 99]]
        g = w[:, 3:6]
        rot = np.array([0.5 * (g[10 * k:10 * k + 11][:-1] + g[10 * k:10 * k + 11][1:]).sum(0) * 0.01 for k in range(10)])
        gts = np.zeros((10, 6))
        gts[:, :3] = rot @ M.T
        samples.append({'imus': w, 'gts': gts})
    fit, r2 = RC.fit_gyro_map(SimpleNamespace(samples=samples), 0.1, stride=1)
    assert np.allclose(fit, M, atol=1e-6) and (r2 > 0.999).all()


def test_stillness_windows_have_identity_labels_and_still_sensors():
    torch.manual_seed(0)
    imgs, imus, mask, gt, q = make_batch(b=64)
    imus[..., 2] += 9.8
    i2, m2, g2 = RC.apply_stillness(imgs, imus, gt, 0.5)
    still = (g2.abs().sum((1, 2)) == 0)
    assert 10 < int(still.sum()) < 54
    s = still.nonzero()[0, 0]
    assert (i2[s] - i2[s, :1]).abs().max() < 0.05 and m2[s, :, 3:].abs().max() < 0.02
    assert abs(float(m2[s, :, 2].mean()) - float(imus[s, :, 2].mean())) < 0.05
    assert torch.equal(i2[~still], imgs[~still]) and torch.equal(g2[~still], gt[~still])


def test_adamw_groups_skip_decay_on_vectors_and_stage2_freezes_the_visual_encoder():
    model = make_model('PCM3')
    opt = model.opt
    groups = RC.param_groups(model, 2, opt)
    optim = RC.make_optimizer(groups, opt)
    assert isinstance(optim, torch.optim.AdamW)
    for g in optim.param_groups:
        assert (g['weight_decay'] == 0) == g['name'].endswith('_nd')
        assert all((p.ndim <= 1) == g['name'].endswith('_nd') for p in g['params'])
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert frozen and all(RC.is_visual_encoder_param(n) for n in frozen)
    assert not any(n.startswith('Feature_net.inertial_encoder') for n in frozen)
    in_opt = {id(p) for g in optim.param_groups for p in g['params']}
    assert all(id(p) not in in_opt for n, p in model.named_parameters() if n in frozen)
    stage1 = RC.param_groups(model, 1, opt)
    assert [g['name'] for g in stage1] == ['est'] and all(p.requires_grad for p in stage1[0]['params'])
    assert not any(p.requires_grad for p in model.Policy_net.parameters())


def test_ema_tracks_weights_and_copies_buffers():
    model = make_model('PCM3')
    ema = RC.EMA(model, 0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
        for b in model.buffers():
            if b.dtype.is_floating_point:
                b.add_(3.0)
    before = [p.clone() for p in ema.model.parameters()]
    ema.update(model)      # n = 1: decay min(0.5, 2/11)
    d = 2.0 / 11.0
    for pe, p0, p in zip(ema.model.parameters(), before, model.parameters()):
        assert torch.allclose(pe, d * p0 + (1 - d) * p)
    assert all(torch.equal(be, b) for be, b in zip(ema.model.buffers(), model.buffers()))


def test_batchnorm_recalibration_is_the_clean_average_and_keeps_momentum():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4)).train()
    for _ in range(20):                       # "perturbed" training batches inflate the statistics
        net(torch.randn(32, 4) * 5)
    clean = [torch.randn(32, 4) for _ in range(6)]
    n = RC.recalibrate_batchnorm(net.eval(), clean, net, max_batches=4)
    bn = net[1]
    with torch.no_grad():
        h = [net[0](x) for x in clean[:4]]
    assert n == 4 and bn.momentum == 0.1 and not net.training
    assert torch.allclose(bn.running_mean, torch.stack([x.mean(0) for x in h]).mean(0), atol=1e-6)
    assert torch.allclose(bn.running_var, torch.stack([x.var(0) for x in h]).mean(0), atol=1e-5)


def test_cosine_lr_warms_up_linearly_then_decays_to_the_floor():
    from crvio.config import cosine_lr
    peak, total, warmup = 2.5e-4, 1000, 100
    lrs = [cosine_lr(s, total, warmup, peak, 0.01) for s in range(total)]
    assert lrs[0] == pytest.approx(peak / warmup) and lrs[warmup - 1] == pytest.approx(peak)
    assert lrs[warmup] == pytest.approx(peak) and lrs[-1] == pytest.approx(0.01 * peak)
    assert all(a >= b for a, b in zip(lrs[warmup:], lrs[warmup + 1:]))      # monotone after warmup
    mid = warmup + (total - warmup - 1) / 2
    assert cosine_lr(mid, total, warmup, peak, 0.01) == pytest.approx(0.505 * peak)
    assert cosine_lr(5000, total, warmup, peak, 0.01) == pytest.approx(0.01 * peak)


def test_stage2_resume_continues_the_usage_dual_variable():
    import train_crvio as TC
    opt = make_opt('PCM3')
    assert TC.resumed_lambda_c(opt, None) == opt.lambda_c
    stage1 = {'stage': 1, 'opt': dict(vars(opt), lambda_c=0.05)}
    stage2 = {'stage': 2, 'opt': dict(vars(opt), lambda_c=0.05)}
    assert TC.resumed_lambda_c(opt, stage1) == opt.lambda_c      # stage 2 starts from the initial value anyway
    assert TC.resumed_lambda_c(opt, stage2) == 0.05


def test_deploy_schedule_reaches_low_rates_and_whole_masked_windows():
    torch.manual_seed(0)
    a = L.sample_deploy_schedule(4000, 10, 0.1, 10.0, 0.1, torch.device('cpu'))
    assert (a[:, 0] == 1).all()
    rate = a[:, 1:].mean(1)
    assert 0.4 < float(rate.mean()) < 0.75
    assert float((rate == 0).float().mean()) > 0.09        # p_none plus chance
    assert float((rate < 0.3).float().mean()) > 0.2


def test_b0_markov_schedule_is_mostly_visual_with_contiguous_runs():
    """crvio.losses.sample_visual_schedule is kept for B0 (train_b0_mask.py)."""
    torch.manual_seed(0)
    a = L.sample_visual_schedule(4000, 10, 0.15, 3.0, torch.device('cpu'))
    assert (a[:, 0] == 1).all()
    assert 0.6 < a[:, 1:].mean() < 0.85
    prev, cur = a[:, :-1], a[:, 1:]
    assert 0.6 < ((prev == 0) & (cur == 0)).float().sum() / (prev == 0).float().sum() < 0.72


# ------------------------------------------------------------------ perturbation
def clean_batch(b=8, t=10):
    imgs = 0.3 * torch.rand(b, t + 1, 3, 32, 64) - 0.15
    imus = torch.randn(b, 10 * t + 1, 6)
    return imgs, imus


def test_clean_mode_is_identity():
    imgs, imus = clean_batch()
    i2, u2, m, qv, qi = apply_perturbation(imgs, imus, PerturbConfig())
    assert i2 is imgs and u2 is imus and m.all() and qv.all() and qi.all()


def test_single_modality_modes_touch_only_that_modality():
    imgs, imus = clean_batch()
    i2, u2, m, qv, qi = apply_perturbation(imgs, imus, PerturbConfig(mode='visual'), seed=3)
    assert torch.equal(u2, imus) and not torch.equal(i2, imgs) and qi.all() and m.all()
    i2, u2, m, qv, qi = apply_perturbation(imgs, imus, PerturbConfig(mode='imu'), seed=3)
    assert torch.equal(i2, imgs) and not torch.equal(u2, imus) and qv.all()


def test_perturbation_is_reproducible_in_range_and_keeps_input():
    imgs, imus = clean_batch()
    img0, imu0 = imgs.clone(), imus.clone()
    torch.manual_seed(0)
    a = apply_perturbation(imgs, imus, PerturbConfig(mode='mixed'), seed=7)
    torch.manual_seed(0)
    b = apply_perturbation(imgs, imus, PerturbConfig(mode='mixed'), seed=7)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert torch.equal(imgs, img0) and torch.equal(imus, imu0)
    assert a[0].min() >= -0.5 and a[0].max() <= 0.5


def test_severe_flags_interval_and_missing_mask():
    imgs, imus = clean_batch()
    _, _, _, qv, _ = apply_perturbation(imgs, imus, PerturbConfig(mode='visual', p_severe=1.0, visual_types=('blur',),
                                                                  full_window=True), seed=1)
    assert (qv == 0).all()
    _, _, _, qv, _ = apply_perturbation(imgs, imus, PerturbConfig(mode='visual', p_severe=0.0, full_window=True), seed=1)
    assert (qv == 1).all()
    _, u2, m, _, qi = apply_perturbation(imgs, imus, PerturbConfig(mode='imu', p_severe=1.0, imu_types=('missing',),
                                                                   full_window=False), seed=2)
    assert (m == 0).any() and (qi == 0).any() and (u2[m[..., 0] == 0] == 0).all()


def test_misalignment_is_never_a_positive_pair():
    imgs, imus = clean_batch()
    _, u2, _, qv, qi = apply_perturbation(imgs, imus, PerturbConfig(misalign_samples=3))
    assert (qv == 0).all() and (qi == 0).all() and not torch.equal(u2, imus)


def test_perturbation_frozen_mask_marks_the_copied_frames_and_keeps_everything_else():
    cfg = PerturbConfig(mode='visual', visual_types=('blank',))
    imgs = torch.randn(40, 11, 3, 8, 16)
    imus = torch.randn(40, 101, 6)
    torch.manual_seed(0)       # sensor noise of the blank kinds uses the torch generator
    a = apply_perturbation(imgs, imus, cfg, seed=3, return_blank=True)
    torch.manual_seed(0)
    b = apply_perturbation(imgs, imus, cfg, seed=3, return_frozen=True)
    assert len(a) == 6 and len(b) == 7
    for x, y in zip(a, b[:6]):
        assert torch.equal(x, y)
    frozen, blank, out = b[6], b[5], b[0]
    assert float(frozen.sum()) > 0 and bool((frozen <= blank).all())
    for i in range(40):
        idx = frozen[i].nonzero().flatten()
        if len(idx) == 0:
            continue
        s0 = int(idx[0])
        for t in idx.tolist():          # every marked interval starts on the copied first frame of the span
            assert torch.equal(out[i, t], out[i, s0])
        if s0 > 0:
            assert blank[i, s0 - 1] == 1 and frozen[i, s0 - 1] == 0   # reads two real frames


def test_still_probability_starts_at_the_prior_and_is_bayes_corrected():
    net = make_model('PCM3').PCM_net
    assert float(net.H_still.weight.abs().max()) == 0.0 and float(net.H_still.bias.abs().max()) == 0.0
    assert float(net.still_prob(torch.zeros(1))) == pytest.approx(net.STILL_PRIOR)
    logit = torch.tensor([math.log(net.STILL_PRIOR / (1 - net.STILL_PRIOR))])     # balanced-BCE logit of the prior
    assert float(net.still_prob(-logit)) == pytest.approx(0.5)


# ------------------------------------------------------------------ PCM v4 improvements
def _make_v4(*extra):
    opt = apply_preset(build_parser().parse_args(
        ['--preset', 'PCM4', '--img_w', str(IMG_W), '--img_h', str(IMG_H), '--b_R', '0.01', '--b_d', '0.5', *extra]))
    torch.manual_seed(0)
    return build_model(opt).to(DEVICE), opt


def test_pcm4_preset_trains_both_stages_and_s0_is_causal():
    model, opt = _make_v4()
    assert opt.pcm_version == 4 and opt.use_qi_mask and opt.clean_ema_stats and opt.fuse_balanced
    assert opt.pose0_uncertainty and opt.xpred_max_steps == 4.5 and opt.val_extra_modes == ['rand25', 'rand0']
    assert model.U_pose0 is not None
    imgs, imus, mask, gt, q = make_batch()
    sched = torch.ones(B, T, device=DEVICE)
    sched[:, 2:5] = 0.0
    # Stage 1 forward/backward trains U_pose0 cleanly
    model.train()
    out1 = model.forward_train(imgs, imus, mask, stage=1, schedule=sched, q_v=q, q_i=q, blank=torch.zeros_like(q))
    assert out1['s0'].shape == (B, T, 6)
    terms1 = L.stage1_loss(out1, gt, q, opt, blank=torch.zeros_like(q), frozen=torch.zeros_like(q), q_i=q)
    assert 'nll_s0' in terms1
    terms1['total'].backward()
    assert grad_norm(model.U_pose0.parameters()) > 0
    # Stage 2 forward/backward trains Policy_net using 6-dim s0
    model.zero_grad()
    out2 = model.forward_train(imgs, imus, mask, stage=2, temp=1.0, q_v=q, q_i=q, blank=torch.zeros_like(q))
    terms2 = L.stage2_loss(out2, gt, q, opt, blank=torch.zeros_like(q), frozen=torch.zeros_like(q), q_i=q)
    terms2['total'].backward()
    assert grad_norm(model.Policy_net.parameters()) > 0 and grad_norm(model.U_pose0.parameters()) > 0
    # Causality: changing current images cannot alter pose0 or s0 during inference
    model.eval()
    imgs_alt = torch.randn_like(imgs)
    res_a, _ = model.forward_infer(imgs, imus, mask, schedule=torch.zeros(B, T, device=DEVICE))
    res_b, _ = model.forward_infer(imgs_alt, imus, mask, schedule=torch.zeros(B, T, device=DEVICE))
    # Step 0 is forced visual (so step 1+ depends on step 0 state), check step 0 pose0 & s0 directly
    assert torch.allclose(res_a['pose0'][:, 0], res_b['pose0'][:, 0], atol=1e-6)
    assert torch.allclose(res_a['s0'][:, 0], res_b['s0'][:, 0], atol=1e-6)


def test_pcm4_qi_mask_blocks_corrupted_imu_aux_losses():
    model, opt = _make_v4()
    model.train()
    imgs, imus, mask, gt, q = make_batch()
    sched = torch.ones(B, T, device=DEVICE)
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched, q_v=q, q_i=torch.zeros_like(q))
    terms = L.stage1_loss(out, gt, q, opt, q_i=torch.zeros_like(q))
    assert float(terms['ground_p']) == 0.0 and float(terms['xpred']) == 0.0
    assert float(terms['pose']) > 0.0  # main fusion loss still supervises pose1


def test_pcm4_clean_ema_ignores_blank_frames():
    model, opt = _make_v4()
    model.train()
    imgs, imus, mask, _, q = make_batch()
    n_var_before = float(model.PCM_net.zv_var_n)
    n_eps_before = float(model.PCM_net.eps_mean_n)
    model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE),
                        q_v=torch.zeros_like(q), q_i=q, blank=torch.ones_like(q))
    assert float(model.PCM_net.zv_var_n) == n_var_before and float(model.PCM_net.eps_mean_n) == n_eps_before


def moving_frozen_fuse_loss(model):
    """Isolate gate_c's gradient to one moving-frozen interval to compare bucket weights."""
    net, opt = model.PCM_net, model.opt
    steps = 10
    imgs, imus, mask, gt, q = make_batch(b=1, t=steps)
    with torch.no_grad():
        net.H_trans.weight.zero_()
        net.H_trans.weight[0, 0] = 1.0
        net.H_trans.bias.zero_()
        out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones_like(q))
    z_hat = out['z_hat'].new_zeros(steps, net.z_dim)
    z_v = torch.zeros_like(z_hat)
    z_v[1, net.H_rot.in_features] = 3.0
    x = z_hat.new_zeros(steps, opt.x_dim)
    lv = x.new_zeros(steps, 2)
    _, info = net.fuse(x, z_hat, lv, z_v, lv, x)
    out['ro_mu'] = tuple(value.unsqueeze(0) for value in net.readout(info['mu_loss'], detach_params=True))
    gt.zero_()
    gt[0, 1, 3] = -opt.b_d  # moving opposite to the visual readout, so gate closing lowers the loss
    frozen = torch.zeros_like(q)
    frozen[0, 1] = 1.0

    def fuse_loss():
        return L.stage1_loss(out, gt, q, opt, blank=frozen, frozen=frozen)['fuse']

    return fuse_loss


def test_pcm4_balanced_fuse_boosts_rare_frozen_gradient():
    model = make_model('PCM4').eval()
    fuse_loss = moving_frozen_fuse_loss(model)
    gate_c = model.PCM_net.gate_c
    balanced = torch.autograd.grad(fuse_loss(), gate_c, retain_graph=True)[0][1]
    model.opt.fuse_balanced = False
    unbalanced = torch.autograd.grad(fuse_loss(), gate_c)[0][1]
    assert unbalanced < 0 and balanced < 2.0 * unbalanced


def test_pcm4_xpred_max_steps_masks_long_skips():
    model, opt = _make_v4('--xpred_max_steps', '1.5')
    model.train()
    imgs, imus, mask, gt, q = make_batch(b=2, t=6)
    sched = torch.zeros(2, 6, device=DEVICE)
    sched[:, 0] = 1.0   # steps = [1, 1, 2, 3, 4, 5]; step 0 excluded by t0_from_step=1, only step 1 has steps==1 <= 1.5
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=sched, q_v=q, q_i=q)
    # Set xpred_max_steps = 0.5 -> no step >= 1 qualifies, xpred must be exact 0.0
    opt.xpred_max_steps = 0.5
    terms = L.stage1_loss(out, gt, q, opt, q_i=q)
    assert float(terms['xpred']) == 0.0


# ------------------------------------------------------------------ PCM v5 improvements
def test_pcm5_risk_bucket_resets_on_call_and_grows_monotonically_on_skip():
    model = make_model('PCM5', '--policy_input_mode', 's0_only').eval()
    assert model.opt.pcm_version == 5 and model.opt.policy_rel_drift
    assert isinstance(model.Policy_net, RiskBucketPolicy) and model.Policy_net.net[0].normalized_shape == (7,)
    with torch.no_grad():
        model.Policy_net.net[-1].weight.zero_()
        model.Policy_net.net[-1].bias.fill_(-1000.0)  # isolate the risk floor
    imgs, imus, mask, _, _ = make_batch(b=1, t=1)
    window = model.imu_windows(imus, mask, 1)[:, 0]
    initial = VIOState(*model.init_state(1, DEVICE)[:3])
    _, state, info = model.inference_step(imgs[:, 0], imgs[:, 1], window, initial,
                                         force_visual=torch.ones(1, 1, device=DEVICE))
    assert info['a'].item() == 1.0 and state.risk.item() == 0.0

    for gap in range(1, 42):
        prior = state
        _, state, info = model.inference_step(imgs[:, 0], imgs[:, 1], window, state,
                                             rule={'kind': 'threshold', 'value': 0.5})
        if info['a'].item() == 1.0:
            assert gap in (40, 41) and state.risk.item() == 0.0
            break
        assert state.risk.item() > prior.risk.item()
        assert state.risk.item() == pytest.approx(gap * model.opt.risk_r_min)
    else:
        pytest.fail('the risk floor did not trigger the threshold policy')


def test_pcm5_risk_bucket_is_causal_and_ignores_htop():
    model = make_model('PCM5').eval()
    assert model.Policy_net.net[0].normalized_shape == (9,)
    assert model.opt.s0_use_xi is False and model.opt.fuse_frozen_weight == 1.0
    assert model.U_pose0[0].normalized_shape == (model.opt.rnn_hidden_size,)
    assert make_model('PCM5', '--s0_use_xi', 'true').U_pose0[0].normalized_shape == (
        model.opt.rnn_hidden_size + model.opt.x_dim,)
    imgs, imus, mask, _, _ = make_batch(t=1)
    window = model.imu_windows(imus, mask, 1)[:, 0]
    state = model.init_state(B, DEVICE)
    rule = {'kind': 'threshold', 'value': 0.5}
    inputs = []
    with torch.no_grad(), model.Policy_net.net[0].register_forward_pre_hook(
            lambda module, args: inputs.append(args[0].clone())):
        _, _, a = model.inference_step(imgs[:, 0], imgs[:, 1], window, state, rule=rule)
        _, _, b = model.inference_step(imgs[:, 0], torch.randn_like(imgs[:, 1]), window, state, rule=rule)
        for key in ('a', 'p', 's0'):
            assert torch.equal(a[key], b[key])

        # Hold the causal readouts fixed while changing the previous LSTM state. Only the readouts reach the policy.
        fi = model.encode_imu(window.unsqueeze(1))[:, 0]
        ib = model._inertial_branch(fi, state.h[-1], state.tau + model.opt.dt)
        _, inertial = model._fuse(ib)
        logits, _ = model._risk_step(ib, a['s0'], inertial['p_still'], state.risk)
        altered = dict(ib, h_proj=torch.randn_like(ib['h_proj']))
        other, _ = model._risk_step(altered, a['s0'], inertial['p_still'], state.risk)
        assert torch.equal(logits, other)
        motion = [v.norm(dim=-1, keepdim=True) for v in model.PCM_net.readout(ib['z_hat'])[:2]]
        assert torch.equal(inputs[-1], torch.cat([a['s0'], *motion, inertial['p_still']], dim=-1))
        model.opt.policy_signal = 'zero'
        model._risk_step(ib, a['s0'] + 7, inertial['p_still'], state.risk)
        assert torch.count_nonzero(inputs[-1][..., :6]) == 0
        assert torch.equal(inputs[-1][..., 6:], inputs[-2][..., 6:])


def test_pcm5_window_drift_loss_trains_policy_only_and_handles_zero_dist():
    model = make_model('PCM5')
    imgs, imus, mask, gt, q = make_batch()
    gt.zero_()
    logits = []
    with model.Policy_net.register_forward_hook(lambda module, args, out: logits.append(out[0])):
        out = model.forward_train(imgs, imus, mask, stage=2)
    assert torch.equal(out['a'][:, 0], torch.ones_like(out['a'][:, 0]))
    # Future probabilities retain the gradient of earlier straight-through bucket resets.
    temporal_grad, = torch.autograd.grad(out['p'][:, -1].sum(), logits[0], retain_graph=True)
    assert torch.isfinite(temporal_grad).all() and temporal_grad.abs().sum() > 0

    terms = L.stage2_loss(out, gt, q, model.opt)
    assert all(torch.isfinite(terms[key]) for key in ('pose', 'select', 'win_drift', 'cost', 'total'))
    k = model.opt.t0_from_step
    expected_pose = L.pose_loss_per_step(out['pose1'], gt).mean() + model.opt.lambda_0 * L.pose_loss_per_step(
        out['pose0'][:, k:], gt[:, k:]).mean()
    torch.testing.assert_close(terms['pose'], expected_pose)
    terms['win_drift'].backward()
    assert grad_norm(model.Policy_net.parameters()) > 0.0
    for name, param in model.named_parameters():
        if name.startswith('Policy_net.'):
            assert param.grad is not None and torch.isfinite(param.grad).all()
        else:
            assert param.grad is None


def test_pcm5_pretrain_from_pcm4_stage1_reinitializes_policy_cleanly(tmp_path):
    source = make_model('PCM4')
    path = tmp_path / 'stage1_last.pth'
    torch.save({'model': source.state_dict(), 'opt': vars(source.opt), 'stage': 1}, path)
    del source
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    target = make_model('PCM5', '--stage', '2')
    initial_policy = {key: value.clone() for key, value in target.Policy_net.state_dict().items()}
    assert load_pretrained_model(target, checkpoint['model']) == ['Policy_net']
    for key, value in target.state_dict().items():
        expected = (initial_policy[key.removeprefix('Policy_net.')] if key.startswith('Policy_net.')
                    else checkpoint['model'][key])
        assert torch.equal(value, expected), key


def test_pcm5_fuse_frozen_weight_amplifies_gate_closing_grad():
    model = make_model('PCM5', '--fuse_frozen_weight', '4.0').eval()
    net, opt = model.PCM_net, model.opt
    assert opt.fuse_frozen_weight == 4.0
    fuse_loss = moving_frozen_fuse_loss(model)
    grad4, = torch.autograd.grad(fuse_loss(), net.gate_c, retain_graph=True)
    opt.fuse_frozen_weight = 1.0
    grad1, = torch.autograd.grad(fuse_loss(), net.gate_c)
    assert grad4[1] < grad1[1] < 0
    assert float(grad4[1] / grad1[1]) == pytest.approx(1.6)  # 4/5 vs 1/2 with two non-empty buckets


def test_pcm5_frozen_estimator_keeps_weights_and_buffers_unchanged():
    model = make_model('PCM5', '--stage', '2', '--s0_use_xi', 'false', '--lr_est', '0', '--freeze_est_epochs', '1')
    optm = RC.make_optimizer(RC.param_groups(model, 2, model.opt), model.opt)
    for g in optm.param_groups:
        if g['name'].startswith('est'):
            for p in g['params']:
                p.requires_grad = False
    model.train()
    for mod in RC.visual_encoder_modules(model):
        mod.eval()
    model.Feature_net.inertial_encoder.eval()
    model.rnn_drop_out.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith('Policy_net.')}
    imgs, imus, mask, gt, q = make_batch()
    optm.zero_grad()
    out = model.forward_train(imgs, imus, mask, stage=2, temp=2.0, q_v=q)
    terms = L.stage2_loss(out, gt, q, model.opt)
    terms['total'].backward()
    assert grad_norm(model.Policy_net.parameters()) > 0.0
    optm.step()
    after = model.state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k


# ------------------------------------------------------------------ PCM v6 improvements
def test_pcm6_decoupled_fuse_separates_gain_and_gate_and_closes_sparse_frozen_gate():
    model = make_model('PCM6').train()
    net, opt = model.PCM_net, model.opt
    assert opt.pcm_version == 6 and opt.fuse_decoupled and opt.est_lr_after_freeze
    # 1. On real PCM6 forward_train, L_fuse still touches ONLY {gain_alpha, gain_beta, gate_a, gate_c}
    imgs, imus, mask, gt, q = make_batch()
    blank = torch.zeros(B, T, device=DEVICE); blank[0, 1:4] = 1.0
    frozen = torch.zeros(B, T, device=DEVICE); frozen[1, 2:4] = 1.0
    gt[1, 2:4, 3] = opt.b_d
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE),
                              q_v=q, q_i=q, blank=blank)
    terms = L.stage1_loss(out, gt, q, opt, blank=blank, frozen=frozen, q_i=q)
    (opt.lambda_fuse * terms['fuse']).backward()
    touched = {n for n, p in model.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert touched == {'PCM_net.' + n for n in FUSE_SCALARS}, sorted(touched)

    # 2. Moving-frozen error NEVER sends gradient to gain_alpha / gain_beta (blocks the beta_trans shortcut!)
    model.zero_grad()
    steps = 6
    z_hat = torch.zeros(steps, net.z_dim, device=DEVICE)
    z_v = torch.zeros_like(z_hat); z_v[1, net.H_rot.in_features] = 3.0
    x, lv = torch.zeros(steps, opt.x_dim, device=DEVICE), torch.zeros(steps, 2, device=DEVICE)
    with torch.no_grad():
        net.H_trans.weight.zero_(); net.H_trans.weight[0, 0] = 1.0; net.H_trans.bias.zero_()
    _, info = net.fuse(x, z_hat, lv, z_v, lv, x)
    out_syn = dict(
        vb={'z': z_v.unsqueeze(0), 'lv_v': lv.unsqueeze(0)},
        z_hat=z_hat.unsqueeze(0), lv_p=lv.unsqueeze(0),
        tau=torch.ones(1, steps, 1, device=DEVICE) * opt.dt, zv_var=torch.ones(net.z_dim, device=DEVICE),
        ro_v=tuple(v.unsqueeze(0) for v in net.readout(z_v)),
        ro_p=tuple(v.unsqueeze(0) for v in net.readout(z_hat)),
        ro_mu=tuple(v.unsqueeze(0) for v in net.readout(info['mu_loss'], detach_params=True)),
        ro_mu_gain=tuple(v.unsqueeze(0) for v in net.readout(info['mu_gain'], detach_params=True)),
        ro_mu_gate=tuple(v.unsqueeze(0) for v in net.readout(info['mu_gate'], detach_params=True)),
        k=info['k'].unsqueeze(0), pi=info['pi'].unsqueeze(0), nis=info['nis'].unsqueeze(0),
    )
    gt_syn = torch.zeros(1, steps, 6, device=DEVICE); gt_syn[0, 1, 3] = -opt.b_d
    frz = torch.zeros(1, steps, device=DEVICE); frz[0, 1] = 1.0
    q1 = torch.ones(1, steps, device=DEVICE)
    f_loss1 = PL.pcm_terms(out_syn, gt_syn, q1, frz, opt, frozen=frz)['fuse']
    g_alpha1, g_beta1, _, g_c1 = torch.autograd.grad(
        f_loss1, (net.gain_alpha, net.gain_beta, net.gate_a, net.gate_c), retain_graph=True)
    gt_syn2 = gt_syn.clone(); gt_syn2[0, 1, 3] = -5.0 * opt.b_d
    f_loss2 = PL.pcm_terms(out_syn, gt_syn2, q1, frz, opt, frozen=frz)['fuse']
    g_alpha2, g_beta2, _, g_c2 = torch.autograd.grad(
        f_loss2, (net.gain_alpha, net.gain_beta, net.gate_a, net.gate_c))
    assert torch.equal(g_alpha1, g_alpha2) and torch.equal(g_beta1, g_beta2)
    assert float(g_c2[1]) < float(g_c1[1]) < 0.0  # frozen error pushes gate_c UP and leaves alpha/beta untouched

    # 3. Realistic sparse-frozen simulation (frozen present in only 35% of batches): gate closes < 0.25 while k stays high
    s_net = small_pcm(gate=True)
    optim = torch.optim.Adam([s_net.gain_alpha, s_net.gain_beta, s_net.gate_a, s_net.gate_c], lr=3e-3)
    gen = torch.Generator().manual_seed(7)
    n, z = 128, s_net.z_dim
    lp, lv0 = torch.zeros(2 * n, 2), torch.zeros(2 * n, 2)
    for step in range(1200):
        has_frz = (step % 3 == 0)  # ~33% of batches have frozen frames
        z_true = torch.randn(2 * n, z, generator=gen)
        zh = z_true + torch.randn(2 * n, z, generator=gen)
        ev = 0.5 * torch.randn(2 * n, z, generator=gen)
        if has_frz:
            ev[n:] = 3.0 * torch.randn(n, z, generator=gen)
        _, inf = s_net.fuse(torch.zeros(2 * n, 8), zh, lp, z_true + ev, lv0, torch.zeros(2 * n, 8))
        rg, tg, _ = s_net.readout(inf['mu_gain'], detach_params=True)
        rpg, tpg, _ = s_net.readout(inf['mu_gate'], detach_params=True)
        r0, t0, _ = s_net.readout(z_true)
        m_clean = torch.ones(2 * n)
        m_shut = torch.zeros(2 * n)
        if has_frz:
            m_clean[n:] = 0.0
            m_shut[n:] = 1.0
        eg = ((tg - t0) ** 2).mean(-1)
        ep = ((tpg - t0) ** 2).mean(-1)
        loss = (eg * m_clean).sum() / m_clean.sum() + PL._decoupled_gate_mean(ep, m_clean, m_shut, 2.0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    # Evaluate on a batch with half clean, half frozen (same overlapping NIS distribution as test_fusion_loss_teaches_the_gate)
    z_true = torch.randn(2 * n, z, generator=gen)
    zh = z_true + torch.randn(2 * n, z, generator=gen)
    ev = torch.cat([0.5 * torch.randn(n, z, generator=gen), 3.0 * torch.randn(n, z, generator=gen)])
    _, inf = s_net.fuse(torch.zeros(2 * n, 8), zh, lp, z_true + ev, lv0, torch.zeros(2 * n, 8))
    k_clean = float(inf['k'][:n, 1].mean())
    g_clean = float((inf['k'][:n, 1] * inf['pi'][:n, 1]).mean())
    pi_frozen = float(inf['pi'][n:, 1].mean())
    assert 0.72 < k_clean < 0.88 and g_clean > 0.55 and pi_frozen < 0.25, (k_clean, g_clean, pi_frozen)


def test_pcm6_est_lr_after_freeze_starts_peak_cosine_at_unfreeze():
    from train_crvio import cosine_lr
    epochs, freeze, iters, peak, min_r = 40, 10, 100, 1e-5, 0.01
    warmup = iters
    etot = (epochs - freeze) * iters
    # Frozen epochs: 0.0; first unfrozen epoch (ep=10): ramps from >0 up to peak at end of warmup
    lr_start = cosine_lr(0 + 1, etot, warmup, peak, min_r)
    lr_peak = cosine_lr(warmup, etot, warmup, peak, min_r)
    lr_end = cosine_lr(etot - 1, etot, warmup, peak, min_r)
    assert 0.0 < lr_start < peak
    assert lr_peak == pytest.approx(peak)
    assert lr_end == pytest.approx(peak * min_r, rel=1e-2)


def test_pcm6v2_gate_floor_keeps_clean_gate_high_and_closes_frozen_gate():
    model = make_model('PCM6v2').eval()
    opt = model.opt
    assert opt.pcm_version == 6 and opt.fuse_decoupled and opt.est_lr_after_freeze
    assert opt.gate_a_min == pytest.approx(2.5) and opt.gate_clean_only_weight == pytest.approx(0.25)

    # 1. Inference/diag all_rejected (gate_a = -1e4) must still produce exact pi = 0 (floor is training-step only)
    with torch.no_grad():
        model.PCM_net.gate_a.fill_(-1e4)
    imgs, imus, mask, _, _ = make_batch()
    out = model.forward_train(imgs, imus, mask, stage=1, schedule=torch.ones(B, T, device=DEVICE))
    assert float(out['pi'].abs().max()) == 0.0

    # 2. Sparse-frozen training with gate_a_min=2.5 and clean_only_weight=0.25 keeps clean pi high (>0.85) & frozen <0.25
    s_net = small_pcm(gate=True)
    optim = torch.optim.Adam([s_net.gain_alpha, s_net.gain_beta, s_net.gate_a, s_net.gate_c], lr=3e-3)
    gen = torch.Generator().manual_seed(7)
    n, z = 128, s_net.z_dim
    lp, lv0 = torch.zeros(2 * n, 2), torch.zeros(2 * n, 2)
    for step in range(1200):
        has_frz = (step % 3 == 0)
        z_true = torch.randn(2 * n, z, generator=gen)
        zh = z_true + torch.randn(2 * n, z, generator=gen)
        ev = 0.5 * torch.randn(2 * n, z, generator=gen)
        if has_frz:
            ev[n:] = 3.0 * torch.randn(n, z, generator=gen)
        _, inf = s_net.fuse(torch.zeros(2 * n, 8), zh, lp, z_true + ev, lv0, torch.zeros(2 * n, 8))
        _, tg, _ = s_net.readout(inf['mu_gain'], detach_params=True)
        _, tpg, _ = s_net.readout(inf['mu_gate'], detach_params=True)
        _, t0, _ = s_net.readout(z_true)
        m_clean = torch.ones(2 * n)
        m_shut = torch.zeros(2 * n)
        if has_frz:
            m_clean[n:] = 0.0
            m_shut[n:] = 1.0
        eg = ((tg - t0) ** 2).mean(-1)
        ep = ((tpg - t0) ** 2).mean(-1)
        loss = (eg * m_clean).sum() / m_clean.sum() + PL._decoupled_gate_mean(ep, m_clean, m_shut, 2.0, 0.25)
        optim.zero_grad()
        loss.backward()
        optim.step()
        with torch.no_grad():
            s_net.gate_a.clamp_(min=2.5 / s_net.PARAM_SCALE)
    z_true = torch.randn(2 * n, z, generator=gen)
    zh = z_true + torch.randn(2 * n, z, generator=gen)
    ev = torch.cat([0.5 * torch.randn(n, z, generator=gen), 3.0 * torch.randn(n, z, generator=gen)])
    _, inf = s_net.fuse(torch.zeros(2 * n, 8), zh, lp, z_true + ev, lv0, torch.zeros(2 * n, 8))
    a_val, _ = s_net.gate_params()
    k_clean = float(inf['k'][:n, 1].mean())
    pi_clean = float(inf['pi'][:n, 1].mean())
    pi_frozen = float(inf['pi'][n:, 1].mean())
    assert float(a_val[1]) >= 2.5 - 1e-6
    assert 0.72 < k_clean < 0.88 and pi_clean > 0.80 and pi_frozen < 0.30, (k_clean, pi_clean, pi_frozen)


# ------------------------------------------------------------------ PCM v6v3 causal s0 normalization
def test_pcm6v3_causal_s0_norm_invariants(exact, tmp_path):
    model = make_model('PCM6v3', '--stage', '2').eval()
    opt = model.opt
    assert opt.policy_s0_norm == 'causal_ema' and opt.gate_a_min == pytest.approx(2.5)
    assert isinstance(model.Policy_net.net[0], torch.nn.Linear)

    # 1. PCM6v2 stage-1 checkpoint loads cleanly into PCM6v3 stage 2 (reinitializes Policy_net only).
    s1_model = make_model('PCM6v2')
    s1_path = tmp_path / 'pcm6v2_stage1.pth'
    torch.save({'model': s1_model.state_dict(), 'opt': vars(s1_model.opt), 'stage': 1}, s1_path)
    ck = torch.load(s1_path, map_location=DEVICE, weights_only=True)
    assert load_pretrained_model(model, ck['model']) == ['Policy_net']

    # 2. Constant platform offset invariance & strict causality (< t only).
    torch.manual_seed(11)
    seq_len = 12
    s0_seq = torch.randn(B, seq_len, 6) - 4.0
    offset = torch.tensor([2.0, 2.0, 2.0, -1.5, -1.5, -1.5])
    def run_norm(seq):
        m, v, n = None, None, None
        outs = []
        for t in range(seq.shape[1]):
            z, m, v, n = model._causal_s0_norm(seq[:, t], m, v, n, update=True)
            outs.append(z)
        return torch.stack(outs, dim=1)

    z_base = run_norm(s0_seq)
    z_shift = run_norm(s0_seq + offset)
    assert float(z_base[:, 0].abs().max()) == 0.0
    assert float(z_shift[:, 0].abs().max()) == 0.0
    assert torch.allclose(z_base[:, 1:], z_shift[:, 1:], atol=1e-10)

    s0_future = s0_seq.clone()
    s0_future[:, 5] += 10.0
    z_future = run_norm(s0_future)
    assert torch.equal(z_base[:, :5], z_future[:, :5])

    # 3. Clean policy_signal='zero' ablation: zero s0 slots leave motion & p_still slots bit-identical.
    imgs, imus, mask, _, _ = make_batch(t=1)
    win = model.imu_windows(imus, mask, 1)[:, 0]
    st = model.init_state(B, DEVICE)
    fi = model.encode_imu(win.unsqueeze(1))[:, 0]
    ib = model._inertial_branch(fi, st.h[-1], st.tau + opt.dt)
    _, inertial = model._fuse(ib)
    s0_val = torch.randn(B, 6)
    captured = []
    with torch.no_grad(), model.Policy_net.net[0].register_forward_pre_hook(
            lambda m, args: captured.append(args[0].clone())):
        model._risk_step(ib, s0_val, inertial['p_still'], st.risk)
        opt.policy_signal = 'zero'
        model._risk_step(ib, s0_val, inertial['p_still'], st.risk)
        opt.policy_signal = 'full'
    assert torch.count_nonzero(captured[1][..., :6]) == 0
    assert torch.equal(captured[0][..., 6:], captured[1][..., 6:])

    # 4. Exact train-vs-inference replay agreement AND chunked inference state carry.
    imgs, imus, mask, _, _ = make_batch(b=2, t=T)
    torch.manual_seed(7)
    out2 = model.forward_train(imgs, imus, mask, stage=2, temp=1.0)
    a = out2['a'][..., 0]
    train_infer_agreement(model, imgs, imus, mask, out2, a)

    rule = {'kind': 'threshold', 'value': 0.5}
    whole, st_whole = model.forward_infer(imgs, imus, mask, rule=rule)
    first, st1 = model.forward_infer(imgs[:, :4], imus[:, :31], mask[:, :31], rule=rule)
    second, st2 = model.forward_infer(imgs[:, 3:], imus[:, 30:], mask[:, 30:], state=st1, is_first=False, rule=rule)
    assert torch.allclose(whole['pose'], torch.cat([first['pose'], second['pose']], 1), atol=1e-10)
    assert torch.allclose(whole['a'], torch.cat([first['a'], second['a']], 1), atol=1e-10)
    assert torch.allclose(whole['p'], torch.cat([first['p'], second['p']], 1), atol=1e-10)
    assert torch.allclose(st_whole.s0_mean, st2.s0_mean, atol=1e-10)
    assert torch.allclose(st_whole.s0_var, st2.s0_var, atol=1e-10)
    assert torch.equal(st_whole.s0_n, st2.s0_n)
    assert int(st2.s0_n[0].item()) == T - 1


# ------------------------------------------------------------------ PCM v6v4 unilateral residual s0
def test_pcm6v4_residual_unilateral_s0_invariants(exact, tmp_path):
    model = make_model('PCM6v4', '--stage', '2').eval()
    opt = model.opt
    assert opt.policy_s0_norm == 'causal_ema' and opt.policy_s0_residual
    assert isinstance(model.Policy_net.net[0], torch.nn.Linear) and model.Policy_net.net[0].in_features == 3

    # 1. PCM6v3 checkpoint loads cleanly into PCM6v4 (reinitializes Policy_net only).
    s3_model = make_model('PCM6v3', '--stage', '2')
    s3_path = tmp_path / 'pcm6v3_stage2.pth'
    torch.save({'model': s3_model.state_dict(), 'opt': vars(s3_model.opt), 'stage': 2}, s3_path)
    ck = torch.load(s3_path, map_location=DEVICE, weights_only=True)
    assert load_pretrained_model(model, ck['model']) == ['Policy_net']

    # 2. Unilateral non-negativity: s0 <= 0 is bit-identical to s0 = 0; s0 > 0 never decreases risk.
    torch.manual_seed(23)
    with torch.no_grad():
        model.Policy_net.s0_net[-1].weight.normal_(std=0.5)
        model.Policy_net.s0_net[-1].bias.fill_(0.3)
    feat_zero = torch.cat([torch.zeros(4, 6), torch.rand(4, 3)], dim=-1)
    feat_neg = torch.cat([-torch.rand(4, 6) - 0.1, feat_zero[:, 6:]], dim=-1)
    feat_pos = torch.cat([torch.rand(4, 6) + 0.2, feat_zero[:, 6:]], dim=-1)
    p_still = torch.full((4, 1), 0.1)
    risk = torch.full((4, 1), 0.3)

    l0, r0 = model.Policy_net(feat_zero, p_still, risk)
    ln, rn = model.Policy_net(feat_neg, p_still, risk)
    lp, rp = model.Policy_net(feat_pos, p_still, risk)
    assert torch.equal(l0, ln) and torch.equal(r0, rn)
    assert (rp >= r0).all()

    # 3. Frozen estimator backward updates Policy_net (incl. s0_net) while leaving non-Policy untouched.
    opt.lr_est = 0.0
    optm = RC.make_optimizer(RC.param_groups(model, 2, opt, freeze_est=True), opt)
    model.train()
    for mod in RC.visual_encoder_modules(model):
        mod.eval()
    model.Feature_net.inertial_encoder.eval()
    model.rnn_drop_out.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith('Policy_net.')}
    imgs, imus, mask, gt, q = make_batch()
    optm.zero_grad()
    out = model.forward_train(imgs, imus, mask, stage=2, temp=1.5, q_v=q)
    terms = L.stage2_loss(out, gt, q, opt)
    terms['total'].backward()
    assert grad_norm(model.Policy_net.parameters()) > 0.0
    optm.step()
    after = model.state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k


# ------------------------------------------------------------------ PCM v7 motion-only policy (no U_pose0 / s0)
def test_pcm7v2_no_dist_weight_invariants(exact, monkeypatch):
    opt = make_opt('PCM7v2')
    assert opt.pcm_version == 7 and opt.policy_input_mode == 'motion_only'
    assert opt.policy_rel_drift is True and opt.policy_dist_weight is False
    assert make_opt('PCM7v2', '--policy_dist_weight', 'true').policy_dist_weight is True
    assert load_opt(vars(opt)).policy_dist_weight is False

    pcm7 = make_opt('PCM7')
    assert pcm7.policy_dist_weight is True
    old_ckpt_opt = {key: value for key, value in vars(pcm7).items() if key != 'policy_dist_weight'}
    assert load_opt(old_ckpt_opt).policy_dist_weight is True

    monkeypatch.setattr(L, 'pcm_terms', lambda out, gt, *args, **kwargs: {'pcm': gt.new_zeros(())})
    policy = RiskBucketPolicy(opt.policy_input_mode, opt.risk_r_min, opt.risk_alpha_init)
    features = torch.zeros(1, T, 3)
    still = torch.zeros(1, T, 1)
    error = torch.tensor([0.01, 0.0, 0.0, 0.03, 0.0, 0.0])

    def loss_and_policy_gradients(settings, distance_per_step):
        gt = torch.zeros(1, T, 6)
        gt[..., 3] = distance_per_step
        logits, _ = policy(features, still, torch.full_like(still, 0.8))
        p = logits.softmax(dim=-1)[..., :1]
        a = (p > 0.5).to(p.dtype) + (p - p.detach())
        out = {'a': a, 'p': p, 'pose0': gt + 2 * error, 'pose1': gt + error}
        terms = L.stage2_loss(out, gt, torch.ones(1, T), settings)
        keys = ('select', 'win_drift')
        losses = torch.stack([terms[key].detach() for key in keys])
        grads = torch.stack([torch.autograd.grad(terms[key], policy.theta_raw, retain_graph=True)[0]
                             for key in keys])
        return losses, grads

    slow_loss, slow_grad = loss_and_policy_gradients(opt, 0.05)
    fast_loss, fast_grad = loss_and_policy_gradients(opt, 0.5)
    torch.testing.assert_close(slow_loss, fast_loss)
    torch.testing.assert_close(slow_grad, fast_grad)
    assert torch.all(slow_loss > 0) and torch.all(slow_grad.abs() > 0)

    old_slow_loss, old_slow_grad = loss_and_policy_gradients(pcm7, 0.05)
    old_fast_loss, old_fast_grad = loss_and_policy_gradients(pcm7, 0.5)
    torch.testing.assert_close(old_slow_loss, 25 * slow_loss)
    torch.testing.assert_close(old_slow_grad, 25 * slow_grad)
    torch.testing.assert_close(old_fast_loss, fast_loss)
    torch.testing.assert_close(old_fast_grad, fast_grad)


def test_pcm7_motion_only_policy_invariants(exact, tmp_path):
    model = make_model('PCM7', '--stage', '2').eval()
    opt = model.opt
    assert opt.pcm_version == 7 and not opt.pose0_uncertainty
    assert opt.policy_input_mode == 'motion_only' and opt.policy_s0_norm == 'none' and not opt.policy_s0_residual
    assert model.U_pose0 is None
    assert model.Policy_net.motion_only and model.Policy_net.use_motion and not model.Policy_net.s0_residual
    assert isinstance(model.Policy_net.net[0], torch.nn.Linear) and model.Policy_net.net[0].in_features == 3

    s1_6v2 = make_model('PCM6v2')
    s1_6v2_path = tmp_path / 'pcm6v2_stage1.pth'
    torch.save({'model': s1_6v2.state_dict(), 'opt': vars(s1_6v2.opt), 'stage': 1}, s1_6v2_path)
    ck_6v2 = torch.load(s1_6v2_path, map_location=DEVICE, weights_only=True)
    assert any(k.startswith('U_pose0.') for k in ck_6v2['model'])
    assert load_pretrained_model(model, ck_6v2['model']) == ['Policy_net']

    imgs, imus, mask, gt, q = make_batch()
    sched = torch.ones(B, T)
    sched[:, 2:5] = 0
    out1 = model.forward_train(imgs, imus, mask, stage=1, schedule=sched)
    assert 's0' not in out1
    t1 = L.stage1_loss(out1, gt, q, opt)
    assert 'nll_s0' not in t1
    train_infer_agreement(model, imgs, imus, mask, out1, sched)

    torch.manual_seed(17)
    out2 = model.forward_train(imgs, imus, mask, stage=2, temp=1.0)
    assert 's0' not in out2
    t2 = L.stage2_loss(out2, gt, q, opt)
    assert 'nll_s0' not in t2 and 'win_drift' in t2
    train_infer_agreement(model, imgs, imus, mask, out2, out2['a'][..., 0])

    imgs_fut = imgs.clone()
    imgs_fut[:, 4:] += 1.0
    rule = {'kind': 'threshold', 'value': 0.5}
    r_base, _ = model.forward_infer(imgs, imus, mask, rule=rule)
    r_fut, _ = model.forward_infer(imgs_fut, imus, mask, rule=rule)
    assert torch.equal(r_base['p'][:, :3], r_fut['p'][:, :3])
    assert torch.equal(r_base['pose'][:, :3], r_fut['pose'][:, :3])

    opt.lr_est = 0.0
    optm = RC.make_optimizer(RC.param_groups(model, 2, opt, freeze_est=True), opt)
    model.train()
    for mod in RC.visual_encoder_modules(model):
        mod.eval()
    model.Feature_net.inertial_encoder.eval()
    model.rnn_drop_out.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith('Policy_net.')}
    optm.zero_grad()
    out_tr = model.forward_train(imgs, imus, mask, stage=2, temp=1.5, q_v=q)
    terms = L.stage2_loss(out_tr, gt, q, opt)
    terms['total'].backward()
    assert grad_norm(model.Policy_net.parameters()) > 0.0
    optm.step()
    after = model.state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k


def test_pcm7v2_fast_inference_equivalence(exact):
    for preset, bs in (('PCM7v2', 1), ('PCM7v2', 3), ('PCM6v2', 1), ('PCM6v2', 3)):
        model = make_model(preset, '--stage', '2').eval()
        imgs, imus, mask, _, _ = make_batch(b=bs)
        tol = 0.0 if bs == 1 else 1e-12
        rule = {'kind': 'threshold', 'value': 0.5}
        r_diag, s_diag = model.forward_infer(imgs, imus, mask, rule=rule, collect_diag=True)
        r_fast, s_fast = model.forward_infer(imgs, imus, mask, rule=rule, collect_diag=False)
        for key in ('pose', 'a', 'p', 'elapsed'):
            torch.testing.assert_close(r_fast[key], r_diag[key], atol=tol, rtol=tol)
        assert 'pose0' not in r_fast and not any(k.startswith('pcm_') for k in r_fast)
        for sd, sf in zip(s_diag, s_fast):
            if sd is not None or sf is not None:
                torch.testing.assert_close(sf, sd, atol=tol, rtol=tol)

        sched = torch.zeros(bs, T)
        sched[:, 0] = 1.0
        sched[:, 2] = 1.0
        if bs > 1:
            sched[0, 1] = 1.0
        r_sd, s_sd = model.forward_infer(imgs, imus, mask, schedule=sched, collect_diag=True)
        r_sf, s_sf = model.forward_infer(imgs, imus, mask, schedule=sched, collect_diag=False)
        for key in ('pose', 'a', 'elapsed'):
            torch.testing.assert_close(r_sf[key], r_sd[key], atol=tol, rtol=tol)
        for sd, sf in zip(s_sd, s_sf):
            if sd is not None or sf is not None:
                torch.testing.assert_close(sf, sd, atol=tol, rtol=tol)

    # Verify PCM7v2 with collect_diag=False calls LSTM exactly once per step (both skip and visual call).
    model = make_model('PCM7v2', '--stage', '2').eval()
    imgs, imus, mask, _, _ = make_batch(b=1)
    imu_w = model.imu_windows(imus, mask, 1)[:, 0]
    state = model.init_state(1, imgs.device)
    calls = {'rnn': 0}
    handle = model.rnn.register_forward_hook(lambda *_: calls.__setitem__('rnn', calls['rnn'] + 1))
    try:
        for val in (0.0, 1.0):
            calls['rnn'] = 0
            model.inference_step(imgs[:, 0], imgs[:, 1], imu_w, state,
                                 force_visual=torch.full((1, 1), val, device=imgs.device),
                                 collect_diag=False)
            assert calls['rnn'] == 1, f'expected 1 LSTM call for force={val}, got {calls["rnn"]}'
    finally:
        handle.remove()
