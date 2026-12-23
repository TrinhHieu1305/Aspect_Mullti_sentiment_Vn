"""Optimizer update rules shared by the training loop and CPU-only unit tests."""


def optimizer_steps_per_epoch(num_batches, accumulation_steps):
    if num_batches < 1 or accumulation_steps < 1:
        raise ValueError("Batch count and accumulation steps must be positive")
    return (num_batches + accumulation_steps - 1) // accumulation_steps


def accumulation_window(step, num_batches, accumulation_steps):
    """Return the current group's divisor and whether this batch ends it."""
    optimizer_steps_per_epoch(num_batches, accumulation_steps)
    if not 0 <= step < num_batches:
        raise ValueError("Batch index is outside the epoch")
    start = (step // accumulation_steps) * accumulation_steps
    size = min(accumulation_steps, num_batches - start)
    return size, step + 1 == start + size


def step_optimizer(optimizer, scheduler, parameters, clip_grad_norm, scaler=None):
    """Clip unscaled gradients; advance the schedule only on a real update."""
    if scaler is not None:
        scaler.unscale_(optimizer)
    clip_grad_norm(parameters, 1.0)
    if scaler is None:
        optimizer.step()
        updated = True
    else:
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # Overflow skips the optimizer update and reduces the loss scale.
        updated = scaler.get_scale() >= previous_scale
    if updated:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return updated


def accumulation_sample_weight(step, num_batches, accumulation_steps, dataset_size, batch_size):
    """Weight a microbatch mean by its review count in the update window.

    Assumes a sequential or shuffled DataLoader without drop_last or replacement.
    """
    size, update = accumulation_window(step, num_batches, accumulation_steps)
    start = (step // accumulation_steps) * accumulation_steps
    window_samples = min(size * batch_size, dataset_size - start * batch_size)
    samples = min(batch_size, dataset_size - step * batch_size)
    if samples <= 0 or window_samples <= 0:
        raise ValueError("Batch layout does not match dataset size")
    return samples / window_samples, update
