# coding: utf-8
"""Settings for the tests of the Python package."""
import pytest

import gpboost as gpb
from gpboost.basic import _suppress_num_threads_message

# The message about the automatically selected number of threads is written once per process, when a
# model uses that number of threads for the first time. It would land in the output of whichever test
# happens to run first, so it is switched off for the whole test suite
_suppress_num_threads_message()


def pytest_addoption(parser):
    parser.addoption("--gpu-use", action="store_true",
                     help="make GPU_use = True the default of GPModel, so that the tests also check the GPU code paths")


def pytest_configure(config):
    if not config.getoption("--gpu-use"):
        return
    if not gpb.cuda_available():
        raise pytest.UsageError("--gpu-use needs a CUDA build of GPBoost and a CUDA device")
    gp_model_init = gpb.GPModel.__init__

    def gp_model_init_with_gpu(self, *args, **kwargs):
        kwargs.setdefault("GPU_use", True)
        gp_model_init(self, *args, **kwargs)

    gpb.GPModel.__init__ = gp_model_init_with_gpu


@pytest.fixture(autouse=True)
def no_gpu_fallback(request):
    """With --gpu-use, a test fails if an operation that has been attempted on the GPU has been computed on the CPU."""
    if not request.config.getoption("--gpu-use"):
        yield
        return
    gpb.gpu_operation_counts(reset=True)
    yield
    fallbacks = {operation: count["attempted"] - count["completed"]
                 for operation, count in gpb.gpu_operation_counts().items() if count["attempted"] > count["completed"]}
    assert not fallbacks, f"operations computed on the CPU after an attempt on the GPU: {fallbacks}"


def pytest_terminal_summary(terminalreporter):
    """Show at the end of every test run, also with -q, whether OpenBLAS or GPBoost's own code was tested."""
    terminalreporter.write_line(f"GPBoost BLAS: {gpb.get_blas()}")
