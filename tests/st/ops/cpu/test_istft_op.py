# Copyright 2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import numpy as np
import mindspore as ms
import torch
from mindspore import Tensor, nn, context
from mindspore.ops import functional as F


class Net(nn.Cell):

    def __init__(self,
                 n_fft,
                 hop_length=None,
                 win_length=None,
                 window=None,
                 center=True,
                 normalized=False,
                 onesided=None,
                 length=None,
                 return_complex=False):
        super(Net, self).__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.window = window
        self.center = center
        self.normalized = normalized
        self.onesided = onesided
        self.length = length
        self.return_complex = return_complex

    def construct(self, input):
        return F.istft(input,
                       self.n_fft,
                       hop_length=self.hop_length,
                       win_length=self.win_length,
                       window=self.window,
                       center=self.center,
                       normalized=self.normalized,
                       onesided=self.onesided,
                       length=self.length,
                       return_complex=self.return_complex)


def dyn_case():
    net = Net(4, 1, 3, center=True, onesided=False)

    x_np = np.random.rand(2, 10).astype(np.complex128)
    print("x_np:\n", x_np)
    window_np = np.random.rand(3).astype(np.float32)
    stft_x_ms = F.stft(Tensor(x_np),
                       4,
                       1,
                       3,
                       window=Tensor(window_np),
                       center=True,
                       onesided=False,
                       return_complex=True)
    stft_x_dyn = Tensor(shape=[None for _ in range(len(stft_x_ms.shape))],
                        dtype=ms.complex128)
    net.set_inputs(stft_x_dyn)

    x_rec_ms = F.istft(stft_x_ms, 4, 1, 3, center=True, onesided=False)
    print("x_rec_ms in F.istft\n", x_rec_ms)

    x_rec_torch = torch.istft(torch.from_numpy(stft_x_ms.asnumpy()),
                              4,
                              1,
                              3,
                              center=True,
                              onesided=False)
    print("x_rec_torch:\n", x_rec_torch)

    x_rec_ms = net(stft_x_ms)
    print("x_rec_ms in Net:\n", x_rec_ms)


if __name__ == "__main__":
    context.set_context(mode=context.PYNATIVE_MODE, device_target='CPU')
    dyn_case()
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    dyn_case()
