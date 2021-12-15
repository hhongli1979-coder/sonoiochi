import mindspore.pandas as mpd

class BaseIO:
    io_module_ : None
    if mpd.config.mode == 'eager':
        import mindspore.pandas.backend.eager.eager_io as io_module
        io_module_ = io_module
    else:
        print("io mode not implemented")

    @classmethod
    def read_csv(cls, filepath, **kwargs):
        return cls.io_module_.read_csv(filepath, **kwargs)

    @classmethod
    def from_numpy(cls, input_array):
        return cls.io_module_.from_numpy(input_array)

    @classmethod
    def create_backend_frame(cls, data, index, columns):
        return cls.io_module_.create_backend_frame(data, index, columns)
