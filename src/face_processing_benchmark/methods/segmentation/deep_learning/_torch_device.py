"""CUDA compatibility probe shared by the PyTorch segmentation adapters."""


def cuda_unavailability_reason(torch) -> str | None:
    """Check that CUDA can execute a convolution, as required by MODNet."""
    if not torch.cuda.is_available():
        return "CUDA is unavailable in PyTorch"
    try:
        with torch.inference_mode():
            image = torch.ones((1, 3, 16, 16), device="cuda")
            kernel = torch.ones((8, 3, 3, 3), device="cuda")
            torch.nn.functional.conv2d(image, kernel)
            torch.cuda.synchronize()
    except RuntimeError as exc:
        return f"PyTorch CUDA convolution failed: {exc}"
    return None
