"""TorchTPU device selection for the HF 4.17 Trainer used by CoFiPruning."""
import torch


def use_tpu_device(training_args):
    """Make `training_args.device` the TorchTPU device and match the original float32 matmul precision.

    transformers 4.17 only knows CUDA, CPU and torch_xla. With no CUDA it resolves to the CPU (and sets
    `_n_gpu = 0`); we then overwrite its cached device so that the Trainer moves the model, teacher and every
    batch to `tpu`. The original GPU run (torch 1.10 on an L4) multiplies float32 matrices in TF32, which torch
    calls "high" precision; TorchTPU defaults to "medium" (one bfloat16 pass), so we request "high".
    """
    import torch_tpu  # noqa: F401  registers the 'tpu' device (torch also autoloads it)

    _ = training_args.device  # resolve once: CPU, _n_gpu = 0
    setattr(training_args, "__cached__setup_devices", torch.device("tpu"))
    torch.set_float32_matmul_precision("high")
    return training_args.device
