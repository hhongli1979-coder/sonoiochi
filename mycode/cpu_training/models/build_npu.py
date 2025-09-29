from utils.registry_npu import MODELS

def build_model(cfg, default_args=None):
    """Build a model from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed model.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_encoder(cfg, default_args=None):
    """Build an encoder from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed encoder.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_decoder(cfg, default_args=None):
    """Build a decoder from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed decoder.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_head(cfg, default_args=None):
    """Build a head from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed head.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_loss(cfg, default_args=None):
    """Build a loss from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed loss.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_optimizer(cfg, default_args=None):
    """Build an optimizer from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed optimizer.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_scheduler(cfg, default_args=None):
    """Build a scheduler from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        nn.Cell: The constructed scheduler.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_dataset(cfg, default_args=None):
    """Build a dataset from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        Dataset: The constructed dataset.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_dataloader(cfg, default_args=None):
    """Build a dataloader from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        DataLoader: The constructed dataloader.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_hook(cfg, default_args=None):
    """Build a hook from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        Hook: The constructed hook.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_runner(cfg, default_args=None):
    """Build a runner from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        Runner: The constructed runner.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_visualizer(cfg, default_args=None):
    """Build a visualizer from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        Visualizer: The constructed visualizer.
    """
    return MODELS.build(cfg, default_args=default_args)

def build_visualization(cfg, default_args=None):
    """Build a visualization from config dict.
    Args:
        cfg (dict): Config dict. It should at least contain the key "type".
        default_args (dict, optional): Default initialization arguments.
    Returns:
        Visualization: The constructed visualization.
    """
    return MODELS.build(cfg, default_args=default_args)

