"""Stress detect."""
from mindspore import _c_expression
from mindspore import log as logger
from mindspore.communication import init, create_group, get_rank
from mindspore.communication import get_local_rank_size

def stress_detect(detect_type="aic"):
    """
    Start Stress detection. It will perform AiCore stress test or hccs stress test.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> from mindspore.utils import stress_detect
        >>> stress_detect("aic")
    """
    if detect_type not in ["aic", "hccs"]:
        logger.error(f"For stress detect, detection type must be 'aic' or 'hccs'."
                     f"But got {detect_type}. Exiting stress detect.")
        return 1

    if detect_type == "aic":
        return _c_expression.stress_detect("aic")

    init()
    local_ranks = []
    local_rank_size = get_local_rank_size()
    logger.warning(f"On rank {get_rank()}, the local rank size is {local_rank_size}")
    node_num = get_rank() // local_rank_size
    for i in range(local_rank_size):
        local_ranks.append(local_rank_size * node_num + i)
    logger.warning(f"On rank {get_rank()}, the local_ranks list is {local_ranks}")
    if get_rank() in local_ranks:
        group = f"new_group_{node_num}"
        create_group(group, local_ranks)

    return _c_expression.stress_detect(group)
