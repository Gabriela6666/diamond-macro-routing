import math

import torch

from diamond_env import MAX_REWINDS, NUM_NOISE_LEVELS, STEP_BUDGET


def build_noise_levels(pipeline, latent_sample, num_levels=NUM_NOISE_LEVELS, device="cuda"):
    from utils.scheduling import make_scheduler_and_timesteps

    scheduler, _ = make_scheduler_and_timesteps(pipeline, latent_sample, num_levels, device)
    return [float(s) for s in scheduler.sigmas.tolist()]


def rewind(x, s, s_higher, generator=None):
    if s_higher <= s:
        raise ValueError(f"target noise level s_higher ({s_higher}) must be > s ({s})")

    # preserve target noise variance when stepping back to s_higher
    a = (1.0 - s_higher) / (1.0 - s)
    c = math.sqrt(max(0.0, s_higher ** 2 - (a * s) ** 2))

    x_f32 = x.to(torch.float32)
    noise = torch.randn(x_f32.shape, generator=generator, device=x.device, dtype=torch.float32)
    x_rewound = a * x_f32 + c * noise
    return x_rewound.to(x.dtype)


def validate_route(route, max_idx, max_evals=STEP_BUDGET, max_rewinds=MAX_REWINDS):
    if len(route) == 0:
        raise ValueError("route cannot be empty")
    if any(m == 0 for m in route):
        raise ValueError(f"route cannot contain zero moves: {route}")

    num_evals = sum(1 for m in route if m > 0)
    num_rewinds = sum(1 for m in route if m < 0)
    if num_evals > max_evals:
        raise ValueError(f"model calls ({num_evals}) exceed budget ({max_evals})")
    if num_rewinds > max_rewinds:
        raise ValueError(f"rewinds ({num_rewinds}) exceed limit ({max_rewinds})")

    for prev_m, curr_m in zip(route[:-1], route[1:]):
        if prev_m < 0 and curr_m < 0:
            raise ValueError(f"consecutive rewinds are forbidden: {route}")

    idx = 0
    for step_num, move in enumerate(route):
        next_idx = idx + move
        if move > 0 and next_idx > max_idx:
            raise ValueError(f"forward move {move} at step {step_num} exceeds max_idx={max_idx}: {route}")
        if move < 0 and next_idx < 0:
            raise ValueError(f"rewind move {move} at step {step_num} goes below 0: {route}")
        idx = next_idx

    if idx != max_idx:
        raise ValueError(f"route did not reach clean image (ended at index {idx}/{max_idx})")


@torch.no_grad()
def generate_along_route(
    pipeline,
    prompt_embeds,
    pooled_prompt_embeds,
    text_ids,
    latent_init,
    latent_ids,
    levels,
    route,
    device="cuda",
    dtype=torch.bfloat16,
    guidance_scale=0.0,
    rewind_seed=12345,
    max_evals=STEP_BUDGET,
    max_rewinds=MAX_REWINDS,
):
    from utils.flux_helpers import predict_transformer

    max_idx = len(levels) - 1
    validate_route(route, max_idx=max_idx, max_evals=max_evals, max_rewinds=max_rewinds)

    idx = 0
    x = latent_init.clone()
    dev = torch.device(device)
    rewind_gen = torch.Generator(device=dev).manual_seed(rewind_seed)

    for move in route:
        if move > 0:
            next_idx = min(max_idx, idx + move)
            s = levels[idx]
            s_next = levels[next_idx]

            t_vec = torch.full((x.shape[0],), s, device=dev, dtype=dtype)
            v = predict_transformer(
                pipeline, x, t_vec, pooled_prompt_embeds, prompt_embeds,
                text_ids, latent_ids, dev, dtype, guidance_scale,
            )
            # update latent from noise level s to s_next
            x = (x.to(torch.float32) + (s_next - s) * v.to(torch.float32)).to(dtype)
            idx = next_idx
        elif move < 0:
            prev_idx = max(0, idx + move)
            x = rewind(x, levels[idx], levels[prev_idx], generator=rewind_gen)
            idx = prev_idx

    return x
