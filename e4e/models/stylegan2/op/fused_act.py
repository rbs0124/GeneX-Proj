import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F


class FusedLeakyReLUFunctionBackward(Function):
    @staticmethod
    def forward(ctx, grad_output, out, negative_slope, scale):
        ctx.save_for_backward(out)
        ctx.negative_slope = negative_slope
        ctx.scale = scale

        # PyTorch Native: LeakyReLU backward
        grad_input = F.leaky_relu(grad_output, negative_slope=negative_slope) * scale

        dim = [0]
        if grad_input.ndim > 2:
            dim += list(range(2, grad_input.ndim))

        grad_bias = grad_input.sum(dim).detach()

        return grad_input, grad_bias

    @staticmethod
    def backward(ctx, gradgrad_input, gradgrad_bias):
        out, = ctx.saved_tensors
        # PyTorch Native: LeakyReLU second backward
        gradgrad_out = F.leaky_relu(gradgrad_input, negative_slope=ctx.negative_slope) * ctx.scale
        if gradgrad_bias is not None:
            # Add bias gradient
            bias_shape = [1] * gradgrad_out.ndim
            bias_shape[1] = gradgrad_bias.shape[0]
            gradgrad_out = gradgrad_out + gradgrad_bias.view(bias_shape)

        return gradgrad_out, None, None, None


class FusedLeakyReLUFunction(Function):
    @staticmethod
    def forward(ctx, input, bias, negative_slope, scale):
        # PyTorch Native: Add bias and apply LeakyReLU
        if bias is not None:
            # Reshape bias to match input dimensions
            bias_shape = [1] * input.ndim
            bias_shape[1] = bias.shape[0]
            input = input + bias.view(bias_shape)
        
        out = F.leaky_relu(input, negative_slope=negative_slope) * scale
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
