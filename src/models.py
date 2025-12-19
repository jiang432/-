import torch.nn as nn
from transformers import BertModel, BertForSequenceClassification
from .config import Config

class FraudClassifier(nn.Module):
    def __init__(self, n_classes):
        super(FraudClassifier, self).__init__()
        # 直接加载HuggingFace预训练好的分类头模型
        self.bert = BertForSequenceClassification.from_pretrained(
            Config.MODEL_NAME,
            num_labels=n_classes
        )

    def forward(self, input_ids, attention_mask, labels=None):
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return output