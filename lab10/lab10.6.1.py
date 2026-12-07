"""《动手学深度学习》10.6.1：自注意力。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html
复用 10.5.2 的多头注意力：attention(X, X, X, valid_lens)。
自注意力的 Q、K、V 来自同一序列，每个位置输出一份汇聚后的表示。
运行：python lab10.6.1.py；本节只演示计算，不进行训练。
"""

import runpy
from pathlib import Path

import torch
from d2l import torch as d2l


# 文件名含点号，通过 run_path 复用上一节定义；不会执行上一节的 main。
MultiHeadAttention = runpy.run_path(
    str(Path(__file__).with_name('lab10.5.2.py'))
)['MultiHeadAttention']


@torch.no_grad()
def demo_weighted_sum():
    """先用三个二维向量，直接观察每个位置怎样汇聚同一序列的信息。"""
    # 每一行代表一个位置的输入向量；仅用于算数，不对应具体词义。
    X = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    attention = d2l.DotProductAttention(dropout=0)
    attention.eval()
    # 为方便手算，本例直接以 X 作为 Q、K、V，不加线性投影。
    # 分数：(1, 3, 2) @ (1, 2, 3) / sqrt(2) → (1, 3, 3)。
    # 权重乘值：(1, 3, 3) @ (1, 3, 2) → (1, 3, 2)。
    output = attention(X, X, X)
    weights = attention.attention_weights
    print('先看一个单头自注意力的加权求和：')
    print('输入：每行是一个位置的二维向量\n', X[0])
    print('注意力权重：行是查询位置，列是被关注的位置\n', weights[0])
    print('每行权重之和：', weights[0].sum(dim=-1))
    print('输出：每个位置都有自己的汇聚结果\n', output[0])
    print('位置0的权重：', weights[0, 0])
    print('位置0的输出 = 各输入向量乘对应权重后相加：',
          (weights[0, 0, :, None] * X[0]).sum(dim=0))
    print('每个位置都能关注本序列中的其他位置，也能关注自己。')


@torch.no_grad()
def demo_multihead_self_attention():
    """复现教材示例，额外展示投影形状和有效长度掩码。"""
    num_hiddens, num_heads = 100, 5
    attention = MultiHeadAttention(
        key_size=num_hiddens, query_size=num_hiddens,
        value_size=num_hiddens, num_hiddens=num_hiddens,
        num_heads=num_heads, dropout=0.5)
    attention.eval()
    batch_size, num_steps = 2, 4
    valid_lens = torch.tensor([3, 2])
    X = torch.ones((batch_size, num_steps, num_hiddens))

    # 核心：三个参数都是同一个 X，查询和键值来自同一组词元。
    # 每个位置都作为查询，因此查询数和键值对数都等于 num_steps。
    output = attention(X, X, X, valid_lens)
    print('\n教材的多头自注意力示例：')
    print('输入 X 的形状 (B, T, H)：', tuple(X.shape))
    print('输出形状 (B, T, H)：', tuple(output.shape))
    print('每个位置仍有一个输出向量，序列长度没有被汇聚成1。')

    # Q、K、V 的来源相同，但经过不同的可学习投影后通常数值不同。
    Q, K, V = attention.W_q(X), attention.W_k(X), attention.W_v(X)
    print('投影后 Q、K、V 的形状：',
          tuple(Q.shape), tuple(K.shape), tuple(V.shape))
    print('Q 与 K 的数值是否相同：', torch.allclose(Q, K))

    # 内部权重形状 (B*h, T, T)，还原为 (B, h, 查询位置, 键位置)。
    weights = attention.attention.attention_weights.reshape(
        batch_size, num_heads, num_steps, num_steps)
    print('权重形状 (B, h, T, T)：', tuple(weights.shape))
    print('源序列有效长度：', valid_lens.tolist())
    print('样本0、头0的权重矩阵：\n', weights[0, 0])
    print('样本1、头0的权重矩阵：\n', weights[1, 0])
    print('输入各位置均为全1，所以权重在有效键位置上均匀分配。')
    print('valid_lens 屏蔽的是键所在的列；填充查询所在的行仍会计算输出。')
    print('后续计算损失或使用输出时，还需要按任务处理这些填充位置。')


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_printoptions(precision=4, sci_mode=False)
    demo_weighted_sum()
    demo_multihead_self_attention()
    print('\n自注意力：Q、K、V 来自同一序列；多头：使用多组投影并行汇聚。')
    print('本节模型未经训练，示例只用于观察计算过程和张量形状。')


if __name__ == '__main__':
    main()
