import csv
import os
import glob
from unittest.mock import patch
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.tlv_decoder import TLVDecoder
from mindspore.profiler.analysis.parser.timeline_event.mindspore_op_event import MindSporeOpEvent, MindSporeOpEnum

class OpRangeToCsv:
    @staticmethod
    def patched_ts(self):
        if not self._ts_cache:
            self._ts_cache = self.fix_size_data[MindSporeOpEnum.START_NS.value]
        return self._ts_cache
    
    def patched_te(self):
        if not self._te_cache:
            self._te_cache = self.fix_size_data[MindSporeOpEnum.END_NS.value]
        return self._te_cache
    
    @classmethod
    def to_csv(cls, op_range_path: str) -> None:
        _OP_RANGE_STRUCT_SIZE = 74
        op_range_bytes = FileManager.read_file_content(op_range_path, "rb")
        
        with patch.object(MindSporeOpEvent, 'ts', property(cls.patched_ts)):
            with patch.object(MindSporeOpEvent, 'te', property(cls.patched_te)):
                op_range_list = TLVDecoder.decode(op_range_bytes, MindSporeOpEvent, _OP_RANGE_STRUCT_SIZE)

                # 获取CSV表头
                csv_headers = ['name', 'pid', 'tid', 'flow_id', 'ts', 'te', 'dur', 'step', 'level', 'custom_info', 'args']
                
                output_file = os.path.splitext(op_range_path)[0] + '_output.csv'
                with open(output_file, 'w', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=csv_headers)
                    writer.writeheader()
                    for op in op_range_list:
                        row_data = {}
                        for field in csv_headers:
                            value = getattr(op, field)
                            if isinstance(value, (int, float)):
                                row_data[field] = f'{value}\t'  # 将数值型字段用引号括起来
                            else:
                                row_data[field] = value
                        writer.writerow(row_data)

                print(f"csv file is saved to {os.path.abspath(output_file)}")