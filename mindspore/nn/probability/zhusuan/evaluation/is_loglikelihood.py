"IS"
from mindspore.nn.probability.zhusuan.variational import ELBO

all__ = [
    'is_loglikelihood',
]


def is_loglikelihood(bn, proposal, observed):
    """
    Marginal log likelihood (:math:`log p(x)`) estimates using self-normalized
    importance sampling. Currently, we use ELBO to relpace the importance sampling.
<<<<<<< HEAD
=======

    Args: 
        bn (BayesianNet): the network describing the generating process of the Bayesian net.
        proposal (BayesianNet): the proposal distribution (network).
        observed (Dict<str,Tensor>: the data sample and observations.

    Returns:
        (Tensor): the loglikelihood.
>>>>>>> 7a159aea044a82ebc23544ceac6f29918f54a7d5
    """

    model = ELBO(bn, proposal)
    ret = model.construct(observed)

    return ret
