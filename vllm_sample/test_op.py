import os
import numpy as np
import mindspore
from mindspore import ops

cur_path = os.getcwd()


class Net(mindspore.nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.npu_ops = ops.CustomOpBuilder("npu_ops", "npu_ops.cpp", backend="Ascend",
                                           ldflags=f"-L{cur_path}/out/lib64 -lascendc_kernels_npu").load()

    def construct(self, block_tables, input_positions, input_tokens, sampled_tokens_ids,
                  seq_lens_tensor, slot_mapping, num_seqs, block_size, block_tables_stride):
        self.npu_ops.adv_step_flash(
            sampledTokenIds=sampled_tokens_ids,
            blockTables=block_tables,
            seqLens=seq_lens_tensor,
            inputTokens=input_tokens,
            inputPositions=input_positions,
            slotMapping=slot_mapping,
            num_seqs=num_seqs,
            block_size=block_size,
            block_tables_stride=block_tables_stride)
        return


def testcase():
    mindspore.context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
    net = Net()

    in_block_tables = np.load("data/block_tables.npy").astype(np.int32)
    in_input_positions = np.load("data/input_positions.npy").astype(np.int32)
    in_input_tokens = np.load("data/input_tokens.npy").astype(np.int32)
    in_sampled_tokens_ids = np.load("data/sampled_tokens_ids.npy").astype(np.int32)
    in_seq_lens_tensor = np.load("data/seq_lens_tensor.npy").astype(np.int32)
    in_slot_mapping = np.load("data/slot_mapping.npy").astype(np.int32)
    num_seqs = 256
    # num_queries = 256
    block_size = 32
    block_tables_stride = 4
    net(in_block_tables, in_input_positions, in_input_tokens, in_sampled_tokens_ids,
        in_seq_lens_tensor, in_slot_mapping, num_seqs, block_size, block_tables_stride)

    out_block_tables = np.load("data/o_block_tables.npy").astype(np.int32)
    out_input_positions = np.load("data/o_input_positions.npy").astype(np.int32)
    out_input_tokens = np.load("data/o_input_tokens.npy").astype(np.int32)
    out_sampled_tokens_ids = np.load("data/o_sampled_tokens_ids.npy").astype(np.int32)
    out_seq_lens_tensor = np.load("data/o_seq_lens_tensor.npy").astype(np.int32)
    out_slot_mapping = np.load("data/o_slot_mapping.npy").astype(np.int32)
    assert np.allclose(in_block_tables, out_block_tables, 1e-3, 1e-3)
    assert np.allclose(in_input_positions, out_input_positions, 1e-3, 1e-3)
    assert np.allclose(in_input_tokens, out_input_tokens, 1e-3, 1e-3)
    assert np.allclose(in_sampled_tokens_ids, out_sampled_tokens_ids, 1e-3, 1e-3)
    assert np.allclose(in_seq_lens_tensor, out_seq_lens_tensor, 1e-3, 1e-3)
    assert np.allclose(in_slot_mapping, out_slot_mapping, 1e-3, 1e-3)


if __name__ == "__main__":
    testcase()
