import numpy as np
import torch
from mindspore import nn, context, Tensor, dtype
from mindspore.ops import operations as P

context.set_context(device_target="GPU")


class ISTFTNet(nn.Cell):

    def __init__(self, n_fft):
        super(ISTFTNet, self).__init__()
        self.istft = P.ISTFT(n_fft, center=False, onesided=False)
        self.window = Tensor(np.ones(n_fft).astype(np.float32))

    def construct(self, x):
        return self.istft(x, self.window)


net = ISTFTNet(4)

x_np = np.random.rand(10).astype(np.float32)
stft_x_torch = torch.stft(torch.Tensor(x_np),
                          4,
                          center=False,
                          onesided=False,
                          return_complex=True)
print("stft_x.shape -> ", stft_x_torch.shape)
x_rec_torch = torch.istft(stft_x_torch, 4, center=False, onesided=False)
stft_x_ms = Tensor(stft_x_torch.numpy())
x_rec_ms = net(stft_x_ms)

print("x_rec_torch :\n", x_rec_torch)

print("x_rec_ms :\n", x_rec_ms)
