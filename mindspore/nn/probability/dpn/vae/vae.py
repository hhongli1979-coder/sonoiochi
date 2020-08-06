# Copyright 2020 Huawei Technologies Co., Ltd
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
"""Variational auto-encoder (VAE)"""
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore._checkparam import check_int_positive
from ...distribution.normal import Normal
from ....cell import Cell
from ....layer.basic import Dense


class VAE(Cell):
    r"""
    Variational auto-encoder (VAE).

    The VAE defines a generative model, `Z` is sampled from the prior, then used to reconstruct `X` by a decoder.
    see more details in `Auto-Encoding Variational Bayes<https://arxiv.org/abs/1312.6114>`_.

    Note:
        When define the encoder and decoder, the shape of the output tensor by encoder and the input tensor
        to decoder should be (N, hidden_size).
        The latent_size should be less than or equal to the hidden_size.

    Args:
        encoder(Cell): The DNN model defined as encoder.
        decoder(Cell): The DNN model defined as decoder.
        hidden_size(int): The size of output tensor by encoder.
        latent_size(int): The size of the latent space.
    """

    def __init__(self, encoder, decoder, hidden_size, latent_size):
        super(VAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.hidden_size = check_int_positive(hidden_size)
        self.latent_size = check_int_positive(latent_size)
        self.n = C.normal
        self.exp = P.Exp()
        self.reshape = P.Reshape()
        self.to_tensor = P.ScalarToArray()
        self.normal = Normal()
        self.dense1 = Dense(self.hidden_size, self.latent_size)
        self.dense2 = Dense(self.hidden_size, self.latent_size)
        self.dense3 = Dense(self.latent_size, self.hidden_size)

    def _encode(self, x):
        en_x = self.encoder(x)
        mu = self.dense1(en_x)
        log_var = self.dense2(en_x)
        return mu, log_var

    def _decode(self, z):
        z = self.dense3(z)
        recon_x = self.decoder(z)
        return recon_x

    def construct(self, x):
        mu, log_var = self._encode(x)
        std = self.exp(0.5 * log_var)
        z = self.normal('sample', (), mu, std)
        recon_x = self._decode(z)
        return recon_x, x, mu, std, z

    def sample(self, sample_num=64, image_shape=None):
        """
        Randomly sample from latent space to generate images.
        """
        sample_z = self.n((sample_num, self.latent_size), self.to_tensor(0.0), self.to_tensor(1.0), seed=0)
        sample = self._decode(sample_z)
        image = self.reshape(sample, image_shape)
        return image

    def generate_from_image(self, x):
        """
        Generate images from original images.
        """
        mu, log_var = self._encode(x)
        std = self.exp(0.5 * log_var)
        z = self.n(mu.shape, mu, std, seed=0)
        recon_x = self._decode(z)
        return recon_x
