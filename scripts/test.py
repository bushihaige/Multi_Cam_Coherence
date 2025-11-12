
from pipeline.segmentation import SegmentationModel
from pipeline.config import ConfigInfo
from pipeline.core import load_img_from_dir,evaluate_case
from datetime import datetime
import pandas as pd
import time


def test():

    main_start = time.perf_counter()

    config = ConfigInfo()
    model = SegmentationModel(config.classes)
    dataset_dir = config.root

    # 生成时间戳
    timestamp = datetime.now().strftime("%Y_%m%d_%H%M_%S")

    output_csv = config.out_dir / f"delta_results_{timestamp}.csv"
    all_results = []

    for case_path in dataset_dir.glob("case*"):
        if not case_path.is_dir():
            continue

        case_name = case_path.name
        print(f"处理案例: {case_name}")

        try:
            # 调用evaluate_case函数处理当前case
            result = evaluate_case(case_path, model, config)

            # 将结果转换为DataFrame可用的格式
            for scale in ["delta_0_5x", "delta_1_2x"]:
                row_data = {"case": case_name, "scale": scale}

                # 添加每个类别的色差值
                if scale in result:
                    for cls, delta_value in result[scale].items():
                        row_data[cls] = delta_value

                all_results.append(row_data)

        except Exception as e:
            print(f"处理 {case_name} 时出错: {e}")
            continue

    # 创建DataFrame并保存为CSV
    if all_results:
        df = pd.DataFrame(all_results)

        # 确保列的顺序：case, scale, 然后是各个类别
        columns_order = ["case", "scale"]
        # 添加所有出现的类别列（除了case和scale之外的所有列）
        other_columns = [col for col in df.columns if col not in ["case", "scale"]]
        columns_order.extend(sorted(other_columns))

        df = df[columns_order]

        # 保存到CSV文件


        df.to_csv(output_csv, index=False, float_format="%.6f")

        print(f"结果已保存到: {output_csv}")
        print(f"共处理 {len(set(r['case'] for r in all_results))} 个case")
        print(f"数据形状: {df.shape}")
    else:
        print("没有找到任何可处理的数据")


    main_time = time.perf_counter() - main_start
    print("处理所有case用时： ", main_time)

if __name__ == "__main__":
    test()