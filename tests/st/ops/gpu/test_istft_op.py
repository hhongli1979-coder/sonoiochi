import numpy as np
import torch
from mindspore import nn, context, Tensor, dtype
from mindspore.ops import operations as P
from mindspore import ops as ops
from mindspore.ops import function as F
context.set_context(device_target="GPU")
torch.set_printoptions(precision=8, sci_mode=True)


# class ISTFTNet(nn.Cell):

#     def __init__(self, n_fft, center=True, onesided=False):
#         super(ISTFTNet, self).__init__()
#         self.istft = P.ISTFT(n_fft, center=center, onesided=onesided)
#         self.window = Tensor(np.ones(n_fft).astype(np.float32))

#     def construct(self, x):
#         return self.istft(x, self.window)


x_np = np.random.rand(2, 10).astype(np.float32)
print("origin x : \n", x_np)

stft_x_torch = torch.stft(torch.Tensor(x_np),
                          4,
                          1,
                          3,
                          center=True,
                          onesided=False,
                          return_complex=True)
x_rec_torch = torch.istft(stft_x_torch, 4, 1, 3, center=True, onesided=False)

# istft_net = ISTFTNet(4)
stft_x_ms = ops.stft(Tensor(x_np),
                     4,
                     1,
                     3,
                     center=True,
                     onesided=False,
                     return_complex=True)

# x_rec_ms = istft_net(stft_x_ms)
x_rec_ms = ops.istft(stft_x_ms, 4, 1, 3, center=True, onesided=False)

print("stft_x_torch.shape -> ", stft_x_torch.shape)
print("stft_x_torch : \n", stft_x_torch)
print("stft_x_ms.shape -> ", stft_x_ms.shape)
print("stft_x_ms : \n", stft_x_ms)
print("x_rec_torch :\n", x_rec_torch)
print("x_rec_ms :\n", x_rec_ms)

x = Tensor(x_np)
x_stft_ms = x.stft(4, 1, 3, center=True, onesided=False)
x_rec_ms = stft_x_ms.istft(4, 1, 3, center=True, onesided=False)
print("x_rec_ms :\n", x_rec_ms)