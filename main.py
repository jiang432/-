import torch
from transformers import BertTokenizer
from torch.optim import AdamW
from src.config import Config
from src.data_loader import create_data_loader
from src.models import FraudClassifier
from src.train import train_epoch, eval_model
from src.attack import adversarial_rewrite


def main():
    print("=== 实验开始: 对抗性数据改写在欺诈对话检测中的应用 ===")

    # 1. 初始化
    tokenizer = BertTokenizer.from_pretrained(Config.MODEL_NAME)
    device = Config.DEVICE
    print(f"使用设备: {device}")

    # 2. 加载数据
    print("正在加载数据...")
    train_loader = create_data_loader(Config.TRAIN_FILE_PATH, tokenizer)
    test_loader = create_data_loader(Config.TEST_FILE_PATH, tokenizer)

    # 3. 初始化模型
    model = FraudClassifier(Config.NUM_LABELS)
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)

    # 4. 训练过程 (如果你想跳过训练直接测试，可以注释掉这部分)
    print("\n=== 阶段一：在原始训练集上训练分类器 ===")
    for epoch in range(Config.EPOCHS):
        print(f"Epoch {epoch + 1}/{Config.EPOCHS}")
        acc, loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Train Loss: {loss:.4f}, Accuracy: {acc:.4f}")

    # 5. 原始测试集评估
    print("\n=== 阶段二：原始测试集基准评估 ===")
    original_acc = eval_model(model, test_loader, device)
    print(f"原始测试集准确率: {original_acc:.4f}")

    # 6. 生成对抗样本并测试 (实验的核心)
    print("\n=== 阶段三：对抗样本生成与鲁棒性检测 ===")
    print("正在对测试集进行对抗性改写 (同义词替换)...")

    # 这里我们模拟一个过程：读取测试集 -> 改写 -> 重新预测
    # 为了简化代码，直接在内存中处理，不保存到新CSV
    model.eval()
    success_count = 0
    total_count = 0

    for d in test_loader:
        texts_raw = d['text_raw']  # 获取原始文本
        labels = d['labels'].to(device)

        # 对该batch中的每个文本进行改写
        attacked_texts = [adversarial_rewrite(t) for t in texts_raw]

        # 重新编码改写后的文本
        encodings = tokenizer(
            attacked_texts,
            add_special_tokens=True,
            max_length=Config.MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encodings['input_ids'].to(device)
        attention_mask = encodings['attention_mask'].to(device)

        # 预测改写后的文本
        with torch.no_grad():
            outputs = model(input_ids, attention_mask)
            _, preds = torch.max(outputs.logits, dim=1)

            # 计算准确率
            success_count += torch.sum(preds == labels).item()
            total_count += labels.size(0)

    attacked_acc = success_count / total_count
    print(f"对抗改写后的测试集准确率: {attacked_acc:.4f}")

    # 7. 结果分析
    print("\n=== 实验结论 ===")
    print(f"准确率变化: {original_acc:.4f} -> {attacked_acc:.4f}")
    drop = original_acc - attacked_acc
    print(f"模型性能下降: {drop:.4f}")
    if drop > 0:
        print("结论: 对抗性改写成功降低了模型的判别能力，揭示了模型的脆弱性。")
    else:
        print("结论: 模型表现稳健，或改写强度不足。")


if __name__ == "__main__":
    main()