import numpy as np
from transformer.transformer import Transformer
from mindspore import Tensor, dtype

def test_encoder_only():
    model = Transformer(encoder_layers=2,
                        decoder_layers=0,
                        hidden_size=64,
                        ffn_hidden_size=64,
                        src_seq_length=16,
                        tgt_seq_length=32)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), dtype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), dtype.float16)

    res = model(encoder_input_value, encoder_input_mask)

    print("output is :", res.asnumpy())

def test_encoder_and_decoder():
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE)
    model = Transformer(encoder_layers=2,
                        decoder_layers=2,
                        hidden_size=64,
                        ffn_hidden_size=64,
                        src_seq_length=20,
                        tgt_seq_length=20)

    encoder_input_value = Tensor(np.ones((2, 20, 64)), dtype.float32)
    encoder_input_mask = Tensor(np.ones((2, 1, 20, 20)), dtype.float16)

    decoder_input_value = Tensor(np.ones((2, 10, 64)), dtype.float32)
    decoder_input_mask = Tensor(np.ones((2, 1, 10, 10)), dtype.float16)
    memory_mask = Tensor(np.ones((2, 1, 10, 20)), dtype.float16)

    res = model(encoder_input_value,
                encoder_input_mask,
                decoder_input_value,
                decoder_input_mask,
                memory_mask)

    print("output is :", res.asnumpy().shape)