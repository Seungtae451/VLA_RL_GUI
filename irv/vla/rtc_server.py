"""openpi policy server with real-time chunking (RTC). Runs in openpi's own environment (uv, JAX or PyTorch):

    cd <openpi> && .venv/bin/python <VLA_RL_GUI>/irv/vla/rtc_server.py \
        --config <train config | path/to/file.py:VAR> --checkpoint <ckpt step dir> --port 8000

openpi code and checkpoint are loaded like Seungtae451/pi0.5_analyzer does (irv/vla/openpi_load.py): the person's own
train config (registered name or file.py:VAR), norm stats from the checkpoint's assets/, offline tokenizer.

Same websocket + msgpack protocol as openpi's scripts/serve_policy.py, so any openpi client works. A request may carry
an extra "rtc" entry; without it the request is answered exactly like serve_policy.py does:

    obs["rtc"] = {"prev_actions": float32 [L, D]   the not-yet-executed tail of the previous chunk, robot space
                                                   (what the client executes), prev[i] <-> new chunk[i]
                  "inference_delay": d,            actions of prev that will run before the new chunk arrives
                  "start_index": s}                how far into the previous chunk the observation was taken

The previous actions are put through the checkpoint's own input transforms (the training pipeline: repack, robot
inputs, delta actions, normalisation, padding) as if they were training labels, so the guidance happens in the model's
action space whatever the robot's 60-D layout is. If those transforms drop "actions" the server falls back to the raw
model output it produced last time, shifted by start_index.

Sampling is Algorithm 1 of Black et al. 2025 (guided inpainting with PiGDM, soft prefix mask, guidance clip beta),
written for openpi's time convention (t=1 noise -> t=0 actions, v = noise - actions):
    x0_hat = x_t - t v(x_t);  err = W * (Y - x0_hat);  g = J^T err (vector-Jacobian product)
    v' = v - min(beta, c(t)) g;  x_{t+dt} = x_t + dt v'
"""
import argparse
import logging
import pathlib
import sys
import time
import types

import numpy as np

if sys.path and sys.path[0] and pathlib.Path(sys.path[0]).resolve() == pathlib.Path(__file__).resolve().parent:
    sys.path.pop(0)     # run as a script: do not let this folder's modules shadow openpi's imports
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
# cwd = the openpi folder chosen in the GUI. Its own code comes first, so a python whose venv was made for another
# openpi checkout (e.g. plain openpi on this server, wuji-modified code copied from the training server) runs this code.
_cwd = pathlib.Path.cwd()
for _p in (_cwd / "packages" / "openpi-client" / "src", _cwd / "src"):
    if (_p / "openpi").is_dir() or (_p / "openpi_client").is_dir():
        if str(_p) in sys.path:
            sys.path.remove(str(_p))
        sys.path.insert(0, str(_p))
if _cwd.is_dir() and str(_cwd) not in sys.path:
    sys.path.append(str(_cwd))
from irv.vla.rtc import guidance_weight, prefix_weights  # noqa: E402  (numpy only)

log = logging.getLogger("rtc_server")


# ---------------------------------------------------------------------------------------------------- JAX (pi0 / pi05)
def jax_sampler(model, num_steps, beta):
    import einops
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask
    from openpi.shared import nnx_utils

    def rtc_sample(self, rng, observation, prev, weights):
        """prev [b, H, A] (model space), weights [b, H, A] -> actions [b, H, A]."""
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        b = observation.state.shape[0]
        noise = jax.random.normal(rng, (b, self.action_horizon, self.action_dim))
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=make_attn_mask(prefix_mask, prefix_ar_mask),
                                         positions=positions)

        def velocity(x_t, time):
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, b))
            suffix_attn = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
            pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm([None, suffix_tokens], mask=full, positions=pos, kv_cache=kv_cache,
                                                    adarms_cond=[None, adarms_cond])
            return self.action_out_proj(suffix_out[:, -self.action_horizon:])

        def step(carry, _):
            x_t, time = carry

            def denoise(x):
                v = velocity(x, time)
                return x - time * v, v
            x0_hat, vjp_fn, v_t = jax.vjp(denoise, x_t, has_aux=True)
            g = vjp_fn((prev - x0_hat) * weights)[0]
            tau = 1.0 - time
            inv_r2 = (tau ** 2 + (1 - tau) ** 2) / ((1 - tau) ** 2)
            c = jnp.nan_to_num((1 - tau) / tau, posinf=beta)
            w = jnp.minimum(c * inv_r2, beta)
            return (x_t + dt * (v_t - w * g), time + dt), None

        (x0, _), _ = jax.lax.scan(step, (noise, jnp.float32(1.0)), None, length=num_steps)
        return x0

    return nnx_utils.module_jit(types.MethodType(rtc_sample, model))


# ---------------------------------------------------------------------------------------------------- PyTorch
def torch_sampler(model, num_steps, beta):
    import torch
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    def rtc_sample(device, observation, prev, weights):
        self = model
        bsize = observation.state.shape[0]
        x_t = self.sample_noise((bsize, self.config.action_horizon, self.config.action_dim), device)
        with torch.no_grad():
            images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)
            prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            att4 = self._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad, prefix_att))
            self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
            _, kv = self.paligemma_with_expert.forward(attention_mask=att4, position_ids=torch.cumsum(prefix_pad, 1) - 1,
                                                       past_key_values=None, inputs_embeds=[prefix_embs, None],
                                                       use_cache=True)
        dt = -1.0 / num_steps
        t = 1.0
        for _ in range(num_steps):
            x = x_t.detach().requires_grad_(True)
            with torch.enable_grad():
                v = self.denoise_step(state, prefix_pad, kv, x, torch.full((bsize,), t, device=device))
                x0_hat = x - t * v
                (g,) = torch.autograd.grad(x0_hat, x, grad_outputs=(prev - x0_hat.detach()) * weights)
            w = guidance_weight(t, beta)
            x_t = (x + dt * (v - w * g)).detach()
            t += dt
        return x_t

    return rtc_sample


# ---------------------------------------------------------------------------------------------------- policy
def flat_transforms(t):
    """openpi CompositeTransform -> the flat list of its transforms."""
    inner = getattr(t, "transforms", None)
    if inner is None or not isinstance(inner, (list, tuple)):
        return [t]
    return [x for sub in inner for x in flat_transforms(sub)]


ACTION_STEPS = ("DeltaActions", "Normalize", "PadStatesAndActions")


def action_steps(chain, obs, actions):
    """Model-space actions without the transforms that cannot take them: the observation goes through every input
    transform; the actions go only through the generic action-space ones (DeltaActions with the state as it is at
    that point, Normalize, padding). Other transforms are assumed to leave the action layout as it is."""
    data, y = obs, np.asarray(actions, np.float32)
    for t in chain:
        if type(t).__name__ in ACTION_STEPS:
            y = t({"state": np.array(data["state"], copy=True), "actions": np.array(y, copy=True)})["actions"]
        data = t(data)
    return np.asarray(y, np.float32)


def model_images(inputs):
    """{model image key: uint8 HxWx3} and {key: bool} from transformed (unbatched) inputs; float images in [-1, 1]
    (some transforms normalise early) are mapped back to 0..255."""
    imgs, masks = {}, {}
    for k, v in (inputs.get("image") or {}).items():
        a = np.asarray(v)
        if a.dtype != np.uint8:
            a = np.clip((a.astype(np.float32) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):   # CHW
            a = np.transpose(a, (1, 2, 0))
        imgs[k] = a
        m = (inputs.get("image_mask") or {}).get(k, True)
        masks[k] = bool(np.asarray(m).all())
    return imgs, masks


class RTCPolicy:
    """Wraps openpi's Policy: plain requests go to it unchanged, requests with "rtc" use guided sampling."""

    def __init__(self, policy, num_steps=10, beta=5.0, schedule="exp"):
        self.p = policy
        self.schedule = schedule
        self.beta = float(beta)
        self.num_steps = int(num_steps)
        self.torch = bool(policy._is_pytorch_model)
        m = policy._model
        self.H = int(m.config.action_horizon if self.torch else m.action_horizon)
        self.A = int(m.config.action_dim if self.torch else m.action_dim)
        self.sample = torch_sampler(m, self.num_steps, self.beta) if self.torch else jax_sampler(m, self.num_steps, self.beta)
        self.last_raw = None
        self.prefix_source = "?"
        self.chain = flat_transforms(policy._input_transform)
        self.delta_mask = next((list(t.mask) for t in self.chain if type(t).__name__ == "DeltaActions"
                                and getattr(t, "mask", None) is not None and any(t.mask)), None)

    def reset(self):
        self.last_raw = None

    def _batch(self, x):
        import jax
        if self.torch:
            import torch
            return jax.tree.map(lambda a: torch.from_numpy(np.array(a)).to(self.p._pytorch_device)[None, ...], x)
        import jax.numpy as jnp
        return jax.tree.map(lambda a: jnp.asarray(a)[np.newaxis, ...], x)

    def _run(self, inputs, y=None, w=None):
        """Model call on transformed inputs (plain openpi sampling when y is None), then the output transforms."""
        import jax
        from openpi.models import model as _model

        self._last_inputs = inputs
        batch = self._batch(inputs)
        observation = _model.Observation.from_dict(batch)
        t0 = time.monotonic()
        if self.torch:
            import torch
            dev = self.p._pytorch_device
            if y is None:
                raw = self.p._sample_actions(dev, observation, num_steps=self.num_steps)
            else:
                raw = self.sample(dev, observation, torch.from_numpy(y)[None].to(dev), torch.from_numpy(w)[None].to(dev))
            raw_np = raw[0].detach().float().cpu().numpy()
            state = np.asarray(batch["state"][0].detach().float().cpu())
        else:
            import jax.numpy as jnp
            self.p._rng, rng = jax.random.split(self.p._rng)
            if y is None:
                raw = self.p._sample_actions(rng, observation, num_steps=self.num_steps)
            else:
                raw = self.sample(rng, observation, jnp.asarray(y)[None], jnp.asarray(w)[None])
            raw_np = np.asarray(raw[0], np.float32)
            state = np.asarray(batch["state"][0])
        model_ms = (time.monotonic() - t0) * 1000
        self.last_raw = raw_np
        out = self.p._output_transform({"state": state, "actions": raw_np})
        out["policy_timing"] = {"infer_ms": model_ms}
        return out

    def infer(self, obs):
        """openpi request; "return_model_images": True adds the images exactly as the model got them (after the
        training input transforms: camera mapping, resize / padding, masks) for the GUI's vision view."""
        want = bool(obs.pop("return_model_images", False))
        self._last_inputs = None
        out = self._infer(obs)
        if want and self._last_inputs is not None:
            out["model_images"], out["model_image_mask"] = model_images(self._last_inputs)
        return out

    def _infer(self, obs):
        import jax

        rtc = obs.pop("rtc", None)
        prev = None if not rtc else rtc.get("prev_actions")
        if prev is None or len(prev) == 0:
            out = self._run(self.p._input_transform(jax.tree.map(lambda x: x, obs)))
            out["rtc"] = {"used": False}
            return out
        prev = np.asarray(prev, np.float32)
        L = min(len(prev), self.H)
        d = int(rtc.get("inference_delay", 0))
        s = int(rtc.get("start_index", 0))
        D = prev.shape[1]
        prev_full = np.concatenate([prev[:L], np.repeat(prev[L - 1:L], self.H - L, axis=0)], axis=0)

        # the previous actions through the training transforms = the model's own action space. Some training
        # transforms (e.g. a fork whose dataset actions are not the policy's output layout) cannot take the
        # output-space actions back: then the model's own previous raw chunk, shifted by what was executed, is used.
        y, why, src = None, "", "transforms"
        try:
            inputs = self.p._input_transform(jax.tree.map(lambda x: x, {**obs, "actions": prev_full}))
            y = inputs.pop("actions", None)
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
            inputs = self.p._input_transform(jax.tree.map(lambda x: x, obs))
            if self.delta_mask is not None:
                # delta actions: the previous raw chunk is relative to the OLD state. Redo only the action-space
                # steps (DeltaActions against the state at that point, Normalize, padding) with the current state.
                try:
                    y, src = action_steps(self.chain, jax.tree.map(lambda x: x, obs), prev_full), "delta-manual"
                except Exception as e2:  # noqa: BLE001
                    why += f" / delta-manual: {type(e2).__name__}: {e2}"
            if why != getattr(self, "_prefix_warned", ""):
                self._prefix_warned = why
                print(f"[rtc] previous actions do not go through the input transforms ({why}); prefix from "
                      f"{src if y is not None else 'the previous raw chunk'}", flush=True)
        if y is None and self.last_raw is not None:
            # absolute actions: the model's own previous raw chunk, shifted by what was executed, is exact
            src = "last_raw"
            y = np.concatenate([self.last_raw[s:], np.repeat(self.last_raw[-1:], s, axis=0)], axis=0)
        if y is None:
            out = self._run(inputs)
            out["rtc"] = {"used": False, "why": why or "no prefix: the input transforms drop actions"}
            return out
        self.prefix_source = src
        y = np.asarray(y, np.float32)[: self.H]
        A = y.shape[-1]
        w = prefix_weights(d, L, self.H, self.schedule)[:, None] * (np.arange(A) < min(D, A))[None, :].astype(np.float32)
        out = self._run(inputs, y, w)
        out["rtc"] = {"used": True, "delay": d, "overlap": L, "prefix_source": self.prefix_source}
        if why:
            out["rtc"]["transform_error"] = why
        return out

    @property
    def metadata(self):
        return self.p.metadata


def cuda_check(where):
    """A PyTorch checkpoint runs on cuda: a CPU-only torch fails deep inside openpi with
    "Torch not compiled with CUDA enabled". Say which python and how to check, up front."""
    import sys
    import torch
    if torch.cuda.is_available():
        return
    built = torch.version.cuda
    why = ("CPU 전용 torch입니다" if not built else f"CUDA {built}용 torch인데 GPU를 못 씁니다 (드라이버/CUDA_VISIBLE_DEVICES)")
    raise SystemExit(f"[{where}] {why}: torch {torch.__version__}, python {sys.executable}\n"
                     f"→ 확인: {sys.executable} -c \"import torch; print(torch.__version__, torch.version.cuda, "
                     f"torch.cuda.is_available())\"")


def main():
    ap = argparse.ArgumentParser(description="openpi policy server with real-time chunking (RTC)")
    ap.add_argument("--config", required=True, help="openpi train config: registered name, or path/to/file.py:VAR")
    ap.add_argument("--checkpoint", required=True, help="checkpoint step folder (params/ or model.safetensors)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--num-steps", type=int, default=10, help="flow-matching steps (openpi default 10)")
    ap.add_argument("--beta", type=float, default=5.0, help="guidance weight clip (paper: 5)")
    ap.add_argument("--schedule", default="exp", choices=["exp", "linear", "ones", "zeros"])
    ap.add_argument("--default-prompt", default=None)
    ap.add_argument("--tokenizer", default="", help="paligemma_tokenizer.model (empty: openpi cache / pi0.5_analyzer copy)")
    ap.add_argument("--online", action="store_true", help="let openpi download missing files")
    ap.add_argument("--dataset", default="", help="LeRobot dataset folder: norm stats are computed from it when missing")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    from irv.vla.openpi_load import create_policy
    from openpi.serving import websocket_policy_server

    if (pathlib.Path(a.checkpoint).expanduser() / "model.safetensors").is_file():
        cuda_check("Pi0.5 정책 서버 (PyTorch 체크포인트)")

    policy, _cfg, facts = create_policy(a.config, a.checkpoint, tokenizer=a.tokenizer, online=a.online,
                                        num_steps=a.num_steps, default_prompt=a.default_prompt,
                                        dataset=a.dataset)
    rp = RTCPolicy(policy, a.num_steps, a.beta, a.schedule)
    meta = dict(policy.metadata or {})
    meta.update(facts)
    meta.update(rtc=True, num_steps=a.num_steps, rtc_beta=a.beta, rtc_schedule=a.schedule)
    print(f"RTC server: H={rp.H} A={rp.A} steps={a.num_steps} beta={a.beta} schedule={a.schedule} "
          f"norm={facts['norm_dims']}", flush=True)
    names = [type(t).__name__ for t in rp.chain]
    dm = rp.delta_mask
    print(f"input transforms: {' -> '.join(names)}; delta actions: "
          f"{f'{sum(map(bool, dm))} of {len(dm)} dims' if dm else 'no (absolute)'}", flush=True)
    meta.update(input_transforms=names, delta_action_dims=int(sum(map(bool, dm))) if dm else 0)
    srv = websocket_policy_server.WebsocketPolicyServer(policy=rp, host=a.host, port=a.port, metadata=meta)
    print(f"RTC SERVER READY on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
