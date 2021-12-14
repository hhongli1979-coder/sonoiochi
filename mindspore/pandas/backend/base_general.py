import mindspore.pandas as mpd

class BaseGeneral:
    general_module_ : None
    if mpd.config.mode == 'eager':
        import mindspore.pandas.backend.eager.eager_general as general_module
        general_module_ = general_module
    else:
        print("general mode not implemented")

    @classmethod
    def concat(cls, objs, axis, **kwargs):
        return cls.general_module_.concat(objs, axis, **kwargs)

