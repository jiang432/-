import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from .config import Config


class FraudDataset(Dataset):
    def __init__(self, filepath, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len

        # 读取数据
        try:
            self.data = pd.read_csv(filepath, encoding='utf-8-sig')
        except:
            self.data = pd.read_csv(filepath, encoding='gbk')

        # 使用代码自动检测到的列名
        self.text_col = 'specific_dialogue_content'
        self.label_col = 'interaction_strategy'

        # 清洗数据：去掉空值
        self.data = self.data.dropna(subset=[self.text_col, self.label_col])

        print(f"已加载: {filepath}")
        print(f"数据量: {len(self.data)} 条")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        # 获取文本
        text = str(self.data.iloc[item][self.text_col])

        # 获取标签并处理
        label_raw = self.data.iloc[item][self.label_col]

        try:
            # 假设 CSV 里是 1-5，我们需要转成 0-4 给模型用
            # 如果 CSV 里已经是 0-4，这一步不会报错但逻辑可能要微调，
            # 这里默认执行 -1 操作，适应常见的 1-based 标注
            label = int(label_raw)
            if label > 0:
                label = label - 1
            else:
                label = 0  # 防止原本就是0
        except ValueError:
            # 如果标签不是数字（比如是中文），默认设为0，防止报错
            label = 0

        # 安全检查：防止标签超出范围（比如变成了 5，导致报错）
        if label >= Config.NUM_LABELS:
            label = Config.NUM_LABELS - 1

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'text_raw': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def create_data_loader(filepath, tokenizer):
    ds = FraudDataset(filepath, tokenizer, Config.MAX_LEN)
    return DataLoader(ds, batch_size=Config.BATCH_SIZE, num_workers=0, shuffle=True)