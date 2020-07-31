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
"""Conditional Variational auto-encoder (CVAE)."""
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from ...distribution.normal import Normal
from ....cell import Cell
from ....layer.basic import Dense, OneHot


class ConditionalVAE(Cell):
    """
    Conditional Variational auto-encoder (CVAE).
    The difference with VAE is that CVAE uses labels information.
    see more details in `Learning Structured Output Representation using Deep Conditional Generative Models`.

    Args:
        encoder(Cell): The DNN model defined as encoder.
        decoder(Cell): The DNN model defined as decoder.
        hidden_size(int): The size of output tensor by encoder.
        latent_size(int): The size of the latent space.
        num_classes(int): The number of classes.
    """

    def __init__(self, encoder, decoder, hidden_size=None, latent_size=None, num_classes=None):
        super(ConditionalVAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.latent_size = latent_size
        self.n = C.normal
        self.exp = P.Exp()
        self.reshape = P.Reshape()
        self.concat = P.Concat(axis=1)
        self.to_tensor = P.ScalarToArray()
        self.normal = Normal()
        self.one_hot = OneHot(depth=num_classes)
        self.dense1 = Dense(hidden_size, latent_size)
        self.dense2 = Dense(hidden_size, latent_size)
        self.dense3 = Dense(latent_size + num_classes, hidden_size)

    def _encode(self, x, y):
        en_x = self.encoder(x, y)
        mu = self.dense1(en_x)
        log_var = self.dense2(en_x)
        return mu, log_var

    def _decode(self, z):
        z = self.dense3(z)
        recon_x = self.decoder(z)
        return recon_x

    def construct(self, x, y):
        mu, log_var = self._encode(x, y)
        std = self.exp(0.5 * log_var)
        z = self.normal('sample', (), mu, std)
        y = self.one_hot(y)
        z_c = self.concat((z, y))
        recon_x = self._decode(z_c)
        return recon_x, x, mu, std, z

    def sample(self, sample_y, sample_num=64, image_shape=None):
        """
        Randomly sample from latent space to generate images.
        """
        sample_z = self.n((sample_num, self.latent_size), self.to_tensor(0.0), self.to_tensor(1.0), seed=0)
        sample_y = self.one_hot(sample_y)
        sample_c = self.concat((sample_z, sample_y))
        sample = self._decode(sample_c)
        image = self.reshape(sample, image_shape)
        return image

    def generate_from_image(self, x, y):
        """
        Generate images from original images.
        """
        mu, log_var = self._encode(x, y)
        std = self.exp(0.5 * log_var)
        z = self.n(mu.shape, mu, std, seed=0)
        y = self.one_hot(y)
        z_c = self.concat((z, y))
        recon_x = self._decode(z_c)
        return recon_x
