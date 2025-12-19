import os
import torch


class Config:
    # ========= 1. 文件路径配置 =========
    # 注意：为了保护隐私及适应不同环境，此处已改为通用占位符。
    # 请在运行前将此处修改为您本地实际存放 CSV 文件的绝对路径。

    # 示例：r"C:\Users\YourName\Data\train.csv"
    TRAIN_FILE_PATH = "./data/train.csv"  # 这是一个相对路径示例
    TEST_FILE_PATH = "./data/test.csv"  # 这是一个相对路径示例

    # 获取当前项目根目录
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # 模型和日志输出路径 (自动生成在代码目录下，无需修改)
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # ========= 2. 模型参数 =========
    # (下面的代码保持不变)
    MODEL_NAME = "bert-base-chinese"
    NUM_LABELS = 5
    MAX_LEN = 128
    BATCH_SIZE = 8
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"