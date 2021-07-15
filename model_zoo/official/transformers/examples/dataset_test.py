from transformer.dataset import ToyDataset
from transformer.tokenizer import Tokenzier

tokenizer = Tokenzier()
task = ToyDataset(file_path='/home/mark/下载/dev-v2.0.json',
                  tokenizer=tokenizer,
                  seq_length=128)
dataset = task.get_dataset()
