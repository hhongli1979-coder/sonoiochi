from src.utils import get_parse, cal_reranker_metrics, select_reader_dev_data
from src.run_reranker import rerank
from src.run_reader import reader
from src.hotpot_evaluate_v1 import eval
from mindspore import context
from src.prepare_path_data import get_rerank_data


def run():
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    parser = get_parse()
    args = parser.parse_args()

    if args.get_reranker_data:
        get_rerank_data(args)

    if args.run_reranker:
        rerank(args)

    if args.cal_reranker_metrics:
        total_top1_pem, _, _ = \
            cal_reranker_metrics(dev_gold_file=args.dev_gold_file, rerank_result_file=args.rerank_result_file)
        print(f"total top1 pem: {total_top1_pem}")

    if args.select_reader_data:
        select_reader_dev_data(args)

    if args.run_reader:
        reader(args)

    if args.cal_reader_metrics:
        metrics = eval(args.reader_result_file, args.dev_gold_file)
        print(metrics)


if __name__ == "__main__":
    run()

