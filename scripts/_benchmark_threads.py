"""Initialize native CPU libraries with the final benchmark thread limit."""

import os

THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def configure_native_cpu() -> None:
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["MKL_DYNAMIC"] = "FALSE"
    for key in THREAD_VARIABLES:
        os.environ[key] = "1"


def configure_torch_cpu(torch, threads, logger):
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            logger.warning("Unable to change PyTorch inter-op threads after initialization: %s", exc)
    logger.info("PyTorch CPU threads | intra-op=%d | inter-op=%d",
                torch.get_num_threads(), torch.get_num_interop_threads())
