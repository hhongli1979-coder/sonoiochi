from typing import List, Any
from abc import abstractmethod

from mindspore.common.initializer import initializer
from mindspore.ops import composite as C
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore import dtype as mstype
from mindspore import Parameter, Tensor
import mindspore.nn as nn
import mindspore.ops as ops


class BaseVAE(nn.Cell):

    def __init__(self) -> None:
        super(BaseVAE, self).__init__()

    @abstractmethod
    def encode(self, input_layer: Tensor) -> List[Tensor]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, input_layer: Tensor) -> Any:
        raise NotImplementedError

    @abstractmethod
    def construct(self, *inputs: Tensor) -> Tensor:
        pass


class Gaussian(nn.Cell):
    def __init__(self, num_classes, latent_dim):
        super(Gaussian, self).__init__()
        self.num_classes = num_classes

        """defined ops"""
        self.expand_dims = P.ExpandDims()

        init_one = initializer('ones', [self.num_classes, latent_dim],
                               mstype.float32)

        self.params = Parameter(init_one, name="mean_y",
                                requires_grad=True)

    def construct(self, input_layer):
        # latent variable is shape : z.shape=(batch_size, latent_dim)
        latent_layer = input_layer
        latent_layer = self.expand_dims(latent_layer, 1)

        return latent_layer - self.expand_dims(self.params, 0)


class VAE(BaseVAE):

    def __init__(self,
                 input_shape: int,
                 latent_dim: int,
                 num_classes: int,
                 hidden_dims: List = None,
                 **kwargs) -> None:
        super(VAE, self).__init__()

        if type(input_shape) != int:
            raise ValueError("input_shape type is not right")

        if type(latent_dim) != int:
            raise ValueError("latent_dim type is not right")

        if type(num_classes) != int:
            raise ValueError("num_classes type is not right")

        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes

        """defined some ops in here"""
        self.normal = C.normal
        self.std_normal = P.StandardNormal(seed=2)
        self.exp = P.Exp()
        self.shape = P.Shape()
        self.zeros = P.Zeros()
        self.ones = P.Ones()

        self.flatten = nn.Flatten()

        self.encoder = None
        self.decoder = None
        self.classifier = None
        self.final_layer = None
        self.fc_mu = None
        self.fc_var = None

        # Build encode net layer
        self.build_encoder()

        # Build decode net layer
        self.decoder_input = nn.Dense(latent_dim, hidden_dims[-1])
        self.build_decoder()

        # Build classifier
        self.build_classifier()

        # Build final layer
        self.build_final_layer()

        # build gaussian layer to calculate loss function
        self.gaussian_layer = Gaussian(self.num_classes, self.latent_dim)

    def build_encoder(self):
        modules = []
        if self.hidden_dims is None:
            self.hidden_dims = [32]

        # Build Encoder
        layer_number = self.input_shape
        for h_dim in self.hidden_dims:
            modules.append(nn.Dense(layer_number, h_dim))
            modules.append(nn.ReLU())
            layer_number = h_dim

        self.encoder = nn.SequentialCell(*modules)
        self.fc_mu = nn.Dense(self.hidden_dims[-1], self.latent_dim)
        self.fc_var = nn.Dense(self.hidden_dims[-1], self.latent_dim)

    def build_decoder(self):
        # Build Decoder
        modules = []

        self.hidden_dims.reverse()
        hidden_reverse = self.hidden_dims

        layer_number = hidden_reverse[0]
        for i in range(len(hidden_reverse) - 1):
            modules.append(nn.Dense(layer_number, hidden_reverse[i]))
            modules.append(nn.ReLU())

            layer_number = hidden_reverse[i]

        self.decoder = nn.SequentialCell(*modules)

    def build_classifier(self):
        self.classifier = nn.SequentialCell(
            nn.Dense(self.latent_dim, 512, activation="relu"),
            nn.Dense(512, self.num_classes),
            nn.Softmax()
        )

    def build_final_layer(self):
        # build
        self.final_layer = nn.SequentialCell(
            nn.Dense(self.hidden_dims[-1], 512, activation="relu"),
            nn.Dense(512, self.input_shape, activation="sigmoid")
        )

    def encode(self, input_layer: Tensor) -> List[Tensor]:
        """Handle Encode Network"""
        result = self.encoder(input_layer)
        result = self.flatten(result)

        mu = self.fc_mu(result)
        log_var = self.fc_var(result)

        return [mu, log_var]

    def decode(self, z_layer: Tensor) -> Tensor:
        """Handle Decode Network"""
        result = self.decoder_input(z_layer)
        result = self.decoder(result)
        result = self.final_layer(result)

        return result

    def classify(self, z: Tensor) -> Tensor:
        pred_hat = self.classifier(z)

        return pred_hat

    def re_parameterize(self, mu: Tensor, log_var: Tensor) -> Tensor:

        std = self.exp(0.5 * log_var)
        eps = self.std_normal(self.shape(mu))
        return eps * std + mu

    def construct(self, input_layer: Tensor, **kwargs) -> List[Tensor]:

        x = self.flatten(input_layer)
        mu, log_var = self.encode(x)

        z = self.re_parameterize(mu, log_var)

        y = self.classify(z)

        x_recon = self.decode(z)

        # NOTE: latent layer transform to gaussian after the re_parameterize
        z_prior_mean = self.gaussian_layer(z)

        return [x, x_recon, z_prior_mean, log_var, y]

    """
        Utils Function use in Model
    """

    @property
    def name(self):
        return 'VAE'


class VaeLoss(nn.Cell):
    def __init__(self):
        """init class"""
        super(VaeLoss, self).__init__()

        self.expand_dims = P.ExpandDims()
        self.reduce_mean = P.ReduceMean(keep_dims=True)
        self.bat_matmul = P.BatchMatMul()
        self.square = P.Square()
        self.add = P.Add()
        self.log = P.Log()
        self.reduce_sum = P.ReduceSum(keep_dims=False)
        self.eps = P.Eps()
        self.shape = P.Shape()
        self.zeros = P.Zeros()
        self.mse_loss = nn.MSELoss()
        pass

    def construct(self, base, recon, latent_prior_mean, log_var, y):
        recons_loss = self.mse_loss(base, recon)
        log_var = self.expand_dims(log_var, 1)

        kl_loss = - 0.5 * (log_var - self.square(latent_prior_mean))
        kld_loss = self.reduce_mean(self.bat_matmul(self.expand_dims(y, 1),
                                                    kl_loss), 0)

        zeros_y = self.zeros(self.shape(y), mstype.float32)

        log_y = self.log(y + self.eps(zeros_y))
        cat_loss = self.reduce_mean(y * log_y, 0)

        final_loss = recons_loss + self.reduce_sum(kld_loss) \
                     + self.reduce_sum(cat_loss)

        return final_loss


class VaeWithLossCell(nn.Cell):
    def __init__(self, backbone, loss_fn):
        super(VaeWithLossCell, self).__init__(auto_prefix=False)
        self._backbone = backbone
        self._loss_fn = loss_fn

    def construct(self, data):
        base = self._backbone(data)
        return self._loss_fn(base[0], base[1], base[2], base[3], base[4])


class VaeTrainOneStepCell(nn.Cell):
    def __init__(self, network, optimizer, sens=1.0):
        super(VaeTrainOneStepCell, self).__init__(auto_prefix=False)
        self.network = network
        self.network.set_grad()
        self.optimizer = optimizer
        self.weights = self.optimizer.parameters
        self.grad = ops.GradOperation(get_by_list=True, sens_param=True)
        self.sens = sens
        self.grad_reducer = ops.identity

    def construct(self, *inputs):
        loss = self.network(*inputs)
        sens = F.fill(loss.dtype, loss.shape, self.sens)
        grads = self.grad(self.network, self.weights)(*inputs, sens)
        grads = self.grad_reducer(grads)
        loss = F.depend(loss, self.optimizer(grads))
        return loss


class VaeWithPredictCell(nn.Cell):
    def __init__(self, network):
        super(VaeWithPredictCell, self).__init__(auto_prefix=False)
        self._network = network

    def construct(self, data):
        outputs = self._network(data)
        return outputs[-1]
