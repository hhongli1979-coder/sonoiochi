"IS"
from mindspore.nn.probability.zhusuan.variational import ELBO

all__ = [
    'is_loglikelihood',
]


def is_loglikelihood(bn, proposal, observed):
    """
    Marginal log likelihood (:math:`log p(x)`) estimates using self-normalized
    importance sampling. Currently, we use ELBO to relpace the importance sampling.
    """

    model = ELBO(bn, proposal)
    ret = model.construct(observed)

    return ret
