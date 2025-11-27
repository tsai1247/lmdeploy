from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul as old_func
from lmdeploy.pytorch.kernels.cuda.activation_optimize import silu_and_mul as new_func

import torch
import triton

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 先確認是否一樣
x = torch.randn(8, 4, device=DEVICE)
# old_result = old_func(x)
new_result = new_func(x)
print(new_result)
exit(0)
# assert torch.allclose(old_result, new_result), (old_result, new_result)

# 再 benchmark
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],  # argument names to use as an x-axis for the plot
        x_vals=[2**i for i in range(2, 20, 2)],  # different possible values for `x_name`
        line_arg='provider',  # argument name whose value corresponds to a different line in the plot
        line_vals=['old', 'new'],  # possible values for `line_arg``
        line_names=["Old", "New"],  # label name for the lines
        styles=[('blue', '-'), ('green', '-')],  # line styles
        ylabel="ms",  # label name for the y-axis
        plot_name="activation",  # name for the plot. Used also as a file name for saving the plot.
        args={'M': 4096},  # values for function arguments not in `x_names` and `y_name`
    ))
def benchmark(M, N, provider):
    x = torch.randn(M, N, device=DEVICE, dtype=torch.float32)
    stream = getattr(torch, DEVICE.type).Stream()
    getattr(torch, DEVICE.type).set_stream(stream)
    ms = -1
    if provider == 'old':
        ms = triton.testing.do_bench(lambda: old_func(x))
    if provider == 'new':
        ms = triton.testing.do_bench(lambda: new_func(x))
        pass
    return ms

benchmark.run(show_plots=True, print_data=True, save_path="test_plots")