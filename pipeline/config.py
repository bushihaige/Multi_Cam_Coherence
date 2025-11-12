'''
这个文件写了一个类用于存放配置信息，后续用到配置信息都从这里取
'''
from pathlib import Path

class ConfigInfo:
    PROJECT_ROOT = Path(__file__).parent.parent

    root = PROJECT_ROOT / "dataset"
    out_dir = PROJECT_ROOT / "outputs"
    classes = ("sky","ground","vegetation","building","person","vehicle","object","highlight")


    # 模型与输入（保持与导出 ONNX 一致：H=512, W=1024）
    onnx_path = Path("weights/bisenetv2_cityscapes_1024x512.onnx")
    input_size = (512, 1024)  # (H, W)，静态ONNX必须匹配

    # 你的三张焦段
    focal_tuple = ("0.5x", "1x", "1.2x")

    # 非语义高光的亮度阈值（若不需要可把 "highlight" 从 classes 中去掉）
    highlight_thresh = 240

    # 是否在评估时把掩膜落盘（建议先开，便于肉眼验收）
    dump_masks = True

    def __init__(self):
        print("init class ConfigInfo")
        print(f"ConfigInfo.root = {self.root}")
        print(f"config.out_dir = {self.out_dir}")

