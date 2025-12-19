import jieba
import random

# 定义一个基础的同义词库（实际科研中可以使用 WordNet 或 词向量）
# 这里为了演示，手动定义一些欺诈对话中常见的词
SYNONYM_DICT = {
    "真实": ["确凿", "属实", "可靠"],
    "准确": ["精确", "精准"],
    "提供": ["给予", "出示"],
    "相关": ["有关", "涉及"],
    "必须": ["一定", "务必"],
    "现在": ["目前", "此刻"],
    "转账": ["汇款", "支付"],
    "安全": ["保险", "稳妥"],
    "账户": ["户头", "账号"],
    "先生": ["男士", "用户"],
    "女士": ["小姐", "用户"],
}


def adversarial_rewrite(text, perturbation_rate=0.3):
    """
    对抗改写函数：模拟 TextFooler 的简化版本
    通过同义词替换，在保持语义不变的情况下，改变文本表述，试图欺骗模型。

    Args:
        text (str): 原始文本
        perturbation_rate (float): 改写比例 (0.3 表示尝试替换 30% 的词)
    """
    # 1. 使用jieba分词
    words = list(jieba.cut(text))
    new_words = words.copy()

    # 2. 随机选择要替换的词
    num_to_replace = max(1, int(len(words) * perturbation_rate))
    indices = list(range(len(words)))
    random.shuffle(indices)

    replaced_count = 0
    for idx in indices:
        if replaced_count >= num_to_replace:
            break

        word = words[idx]
        # 3. 如果词在同义词库中，则进行替换
        if word in SYNONYM_DICT:
            new_words[idx] = random.choice(SYNONYM_DICT[word])
            replaced_count += 1

    return "".join(new_words)


if __name__ == "__main__":
    # 测试一下
    sample = "先生，您必须现在转账到安全账户。"
    print(f"原句: {sample}")
    print(f"对抗样本: {adversarial_rewrite(sample)}")