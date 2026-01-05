import os

import torch
from torch import nn
from torch.autograd import Function
from torch.utils.cpp_extension import load
from ._cuda_warning import show_cuda_kernel_warning

module_path = os.path.dirname(__file__)
try:
    fused = load(
        'fused',
        sources=[
            os.path.join(module_path, 'fused_bias_act.cpp'),
            os.path.join(module_path, 'fused_bias_act_kernel.cu'),
        ],
    )
except Exception as e:
    # Colab 환경에서 Ninja가 없을 때 네이티브 연산 사용
    fused = None
    show_cuda_kernel_warning(str(e))


class FusedLeakyReLUFunctionBackward(Function):
    @staticmethod
    def forward(ctx, grad_output, out, negative_slope, scale):
        ctx.save_for_backward(out)
        ctx.negative_slope = negative_slope
        ctx.scale = scale

        empty = grad_output.new_empty(0)

        if fused is not None:
            grad_input = fused.fused_bias_act(
                grad_output, empty, out, 3, 1, negative_slope, scale
            )
        else:
            # Native implementation fallback
            grad_input = torch.nn.functional.leaky_relu(grad_output, negative_slope) * scale

        dim = [0]

        if grad_input.ndim > 2:
            dim += list(range(2, grad_input.ndim))

        grad_bias = grad_input.sum(dim).detach()

        return grad_input, grad_bias

    @staticmethod
    def backward(ctx, gradgrad_input, gradgrad_bias):
        out, = ctx.saved_tensors
        if fused is not None:
            gradgrad_out = fused.fused_bias_act(
                gradgrad_input, gradgrad_bias, out, 3, 1, ctx.negative_slope, ctx.scale
            )
        else:
            # Native implementation fallback
            gradgrad_out = torch.nn.functional.leaky_relu(gradgrad_input, ctx.negative_slope) * ctx.scale

        return gradgrad_out, None, None, None


class FusedLeakyReLUFunction(Function):
    @staticmethod
    def forward(ctx, input, bias, negative_slope, scale):
        empty = input.new_empty(0)
        if fused is not None:
            out = fused.fused_bias_act(input, bias, empty, 3, 0, negative_slope, scale)
        else:
            # Native implementation fallback
            out = torch.nn.functional.leaky_relu(input + bias.view(1, -1, 1, 1), negative_slope) * scale
        ctx.save_for_backward(out)
        ctx.negative_slope = negative_slope
        ctx.scale = scale

        return out

    @staticmethod
    def backward(ctx, grad_output):
        out, = ctx.saved_tensors

        grad_input, grad_bias = FusedLeakyReLUFunctionBackward.apply(
            grad_output, out, ctx.negative_slope, ctx.scale
        )

        return grad_input, grad_bias, None, None


class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
        super().__init__()

        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
    return FusedLeakyReLUFunction.apply(input, bias, negative_slope, scale)
