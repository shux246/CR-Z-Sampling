"""Unit tests verifying mathematical alignment of DDIM forward and inverse steps
used in Z-Sampling (Eq. 2, Eq. 4, and Tweedie x0_hat estimation).
"""

import torch
from diffusers import DDIMInverseScheduler, DDIMScheduler


def _make_sdxl_like_scheduler():
    return DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
        prediction_type="epsilon",
        timestep_spacing="leading",
    )


def test_ddim_step_and_inverse_exact_invertibility():
    """When noise prediction is identical (epsilon(x_t) == epsilon(x_{t-1})),
    DDIMInverseScheduler.step(eps, timesteps[i], x_{t-1}) in diffusers >= 0.25
    MUST invert DDIMScheduler.step(eps, timesteps[i], x_t) back to x_t up to fp32 precision.
    """
    for spacing in ["leading", "trailing"]:
        scheduler = _make_sdxl_like_scheduler()
        scheduler.config["timestep_spacing"] = spacing
        inv_scheduler = DDIMInverseScheduler.from_config(scheduler.config)

        num_steps = 50
        scheduler.set_timesteps(num_steps)
        inv_scheduler.set_timesteps(num_steps)
        timesteps = scheduler.timesteps

        torch.manual_seed(0)
        x_t = torch.randn(1, 4, 16, 16, dtype=torch.float32)
        eps = torch.randn_like(x_t)

        max_err = 0.0
        for i in range(len(timesteps) - 1):
            t = timesteps[i]

            out_fwd = scheduler.step(eps, t, x_t, return_dict=True)
            x_t_minus_1 = out_fwd.prev_sample

            out_inv = inv_scheduler.step(eps, t, x_t_minus_1, return_dict=True)
            x_t_rec = out_inv.prev_sample

            err = (x_t - x_t_rec).abs().max().item()
            max_err = max(max_err, err)

        assert max_err < 1e-4, f"DDIM forward/inverse mismatch ({spacing})! max_err={max_err}"


def test_tweedie_x0_hat_matches_scheduler_pred_original_sample():
    """Verify scheduler.step(...).pred_original_sample matches Tweedie's formula."""
    scheduler = _make_sdxl_like_scheduler()
    scheduler.set_timesteps(50)

    torch.manual_seed(1)
    x_t = torch.randn(1, 4, 16, 16, dtype=torch.float32)
    eps = torch.randn_like(x_t)

    for t in [scheduler.timesteps[0], scheduler.timesteps[25], scheduler.timesteps[-1]]:
        out = scheduler.step(eps, t, x_t, return_dict=True)
        alpha_t = scheduler.alphas_cumprod[int(t.item())]
        tweedie_x0 = (x_t - torch.sqrt(1.0 - alpha_t) * eps) / torch.sqrt(alpha_t)
        diff = (out.pred_original_sample - tweedie_x0).abs().max().item()
        assert diff < 1e-5, f"Tweedie mismatch at t={t}: diff={diff}"
