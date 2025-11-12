import numpy as np
import cv2
import time
from typing import Dict
from pathlib import Path

def load_img_from_dir(case_dir)-> Dict[str, np.ndarray]:
    imgs = {}
    focals = ("0.5x","1x","1.2x")

    for f in focals:
        p = case_dir / f"{f}.jpg"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        imgs[f] = img
    return imgs


def count_rgb_distance(rgb1, rgb2):
    """
    使用欧几里得距离计算色差
    """
    rgb1 = np.array(rgb1)
    rgb2 = np.array(rgb2)
    diff = (rgb1 - rgb2)
    return np.sqrt(np.sum(diff ** 2))
def evaluate_case(case_dir, model,config) -> dict:
    """
    - 读入三焦段，取 1x -> resize 到 400x300 做分割
    - 对每个类生成 masked 图（非该类像素置黑）
    - 计算并打印该类的 RGB 均值 [R,G,B]
    - 返回 {class: [mean_R, mean_G, mean_B]}
    """
    total_start = time.perf_counter()
    ref = "1x"
    flag_save_musk = True
    case_dir = Path(case_dir)

    imgs = load_img_from_dir(case_dir)
    focal_tuple = config.focal_tuple



    mean_dict= {}
    for f in focal_tuple:
        resized_img_by_f = cv2.resize(imgs[f], (1200, 1600))
        # 计时节点2 模型计算掩码
        predict_start = time.perf_counter()
        masks_by_f = model.predict_masks(resized_img_by_f)
        predict_time = time.perf_counter() - predict_start

        # 计时节点 保存掩码
        if flag_save_musk:

            save_musk_start = time.perf_counter()
            out_dir = case_dir / f"{f}_masked"
            out_dir.mkdir(parents=True, exist_ok=True)

            # 只保存彩色掩膜（推荐，最直观）
            for cls, mask in masks_by_f.items():
                # 创建彩色掩膜：非掩膜区域变暗，掩膜区域保持原样
                colored_mask = resized_img_by_f.copy()

                # 创建暗化版本
                darkened = cv2.addWeighted(colored_mask, 0.4, colored_mask, 0, 0)

                # 应用暗化到非掩膜区域
                mask_indices = mask.astype(bool)
                colored_mask[~mask_indices] = darkened[~mask_indices]

                # 保存
                cv2.imwrite(str(out_dir / f"{cls}_mask.png"), colored_mask)

            save_musk_time = time.perf_counter() - save_musk_start

        mean_dict_by_f={}
        mask_processing_start = time.perf_counter()
        for cls, m in masks_by_f.items():

            mask_bool = m.astype(bool)
            # 创建一张全黑的图，形状和类型与 resized_img 完全相同（(H, W, 3)、uint8）。
            masked = np.zeros_like(resized_img_by_f)
            # 布尔索引：mask_bool 是二维 (H, W)，用于选择这些位置上的所有通道
            # 效果：掩膜为 True 的位置保留原图像素；其它位置保持黑色（0）
            masked[mask_bool] = resized_img_by_f[mask_bool]

            # 计算均值（注意 OpenCV 是 BGR，这里按你要求输出 [R,G,B]）
            if mask_bool.any():
                # 从原图中取出该掩膜下的像素，形状 [N,3]，先算 BGR，再转 RGB 顺序
                mu_bgr = resized_img_by_f[mask_bool].reshape(-1, 3).mean(axis=0)  # [B,G,R]
                mean_rgb = [float(mu_bgr[2]), float(mu_bgr[1]), float(mu_bgr[0])]
            else:
                mean_rgb = [0.0, 0.0, 0.0]

            mean_dict_by_f[cls] = mean_rgb
        mask_processing_time = time.perf_counter() - mask_processing_start

        mean_dict[f] = mean_dict_by_f
        print(f"焦距 {f} - save_musk_time: {save_musk_time:.4f}s, predict_time: {predict_time:.4f}s, mask_processing_time: {mask_processing_time:.4f}s")

    mean_0_5x = mean_dict["0.5x"]
    mean_1x = mean_dict["1x"]
    mean_1_2x = mean_dict["1.2x"]

    result = {}

    delta_0_5x_results = {}
    for cls,mean in mean_0_5x.items():
        delta_0_5x_results[f"{cls}"] =count_rgb_distance(mean,mean_1x[cls])
    result["delta_0_5x"] = delta_0_5x_results

    delta_1_2x_results = {}
    for cls,mean in mean_1_2x.items():
        delta_1_2x_results[f"{cls}"] =count_rgb_distance(mean,mean_1x[cls])
    result["delta_1_2x"] = delta_1_2x_results

    # if True:
    #     print("stop")

    total_time = time.perf_counter() - total_start
    print(f"案例 {case_dir} 总耗时: {total_time:.4f}s")

    return result

    '''test space below === === ==='''
    # # 你的测试：把 1x 统一缩放到 300x400（W,H 注意 OpenCV 是 (W,H)）
    # resized_img = cv2.resize(imgs["1x"], (300, 400))
    # cv2.imshow("resized_img", resized_img)
    #
    # # 分割 -> 掩膜字典 {cls: uint8 0/1}
    # masks = model.predict_masks(resized_img)
    #
    # # 输出目录
    # out_dir = case_dir / "_masked"
    # out_dir.mkdir(parents=True, exist_ok=True)
    #
    # # 逐类显示掩膜 & 生成 masked 图 & 计算 RGB 均值
    # mean_dict = {}
    # for cls, m in masks.items():
    #     # 显示二值掩膜
    #     cv2.imshow(f"mask_{cls}", (m * 255).astype(np.uint8))
    #
    #     # 生成二值掩膜
    #     mask_bool = m.astype(bool)
    #     # 创建一张全黑的图，形状和类型与 resized_img 完全相同（(H, W, 3)、uint8）。
    #     masked = np.zeros_like(resized_img)
    #     # 布尔索引：mask_bool 是二维 (H, W)，用于选择这些位置上的所有通道
    #     # 效果：掩膜为 True 的位置保留原图像素；其它位置保持黑色（0）
    #     masked[mask_bool] = resized_img[mask_bool]
    #
    #     # 计算均值（注意 OpenCV 是 BGR，这里按你要求输出 [R,G,B]）
    #     if mask_bool.any():
    #         # 从原图中取出该掩膜下的像素，形状 [N,3]，先算 BGR，再转 RGB 顺序
    #         mu_bgr = resized_img[mask_bool].reshape(-1, 3).mean(axis=0)  # [B,G,R]
    #         mean_rgb = [float(mu_bgr[2]), float(mu_bgr[1]), float(mu_bgr[0])]
    #     else:
    #         mean_rgb = [0.0, 0.0, 0.0]
    #
    #     mean_dict[cls] = mean_rgb
    #
    #     # 保存 masked 图片
    #     cv2.imwrite(str(out_dir / f"{cls}.png"), masked)
    #
    #     # 打印：类别名：rgb均值
    #     print(f"{cls}: {mean_rgb}")
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()


