"""CUDA compatibility probe shared by the PyTorch segmentation adapters."""


def cuda_unavailability_reason(torch) -> str | None:
    """Check that CUDA can execute a convolution, as required by MODNet."""
    try:
        if not torch.cuda.is_available():
            return "CUDA is unavailable in PyTorch (check the build, driver and device visibility)"
        with torch.inference_mode():
            image = torch.ones((1, 3, 16, 16), device="cuda")
            kernel = torch.ones((8, 3, 3, 3), device="cuda")
            torch.nn.functional.conv2d(image, kernel)
            torch.cuda.synchronize()
    except (RuntimeError, OSError, AssertionError) as exc:
        return f"PyTorch CUDA convolution failed: {exc}"
    return None


def select_device(torch, requested, model, probe=cuda_unavailability_reason):
    """Fallback only during device preflight, before loading any model tensors."""
    if requested == "cpu":
        return torch.device("cpu"), None
    issue = probe(torch)
    if issue is not None and requested == "cuda":
        raise RuntimeError(f"CUDA was requested for {model}. {issue}")
    return torch.device("cpu" if issue is not None else "cuda"), issue


class ModelTransferError(RuntimeError):
    failure_stage = "model_transfer"


def place_model(model, device, torch, **options):
    try:
        model = model.eval().to(device, **options)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return model
    except RuntimeError as exc:
        raise ModelTransferError(f"Model transfer to {device} failed: {exc}") from exc
