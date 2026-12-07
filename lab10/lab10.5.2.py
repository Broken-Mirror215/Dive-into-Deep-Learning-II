"""《动手学深度学习》10.5.2：多头注意力的实现。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/multihead-attention.html
流程：Q/K/V 线性投影 → 拆成多个头 → 各头注意力汇聚 → 拼接 → 输出投影。
运行：python lab10.5.2.py；本节只演示实现与张量形状，不进行训练。
"""

import torch
from torch import nn
from d2l import torch as d2l


def transpose_qkv(X, num_heads):
    """把投影后的特征拆为多个头，再把头并入批量维以便并行计算。"""
    # B：批量大小，N：查询数或键值对数，H：总特征数，h：头数。
    # (B, N, H) → (B, N, h, H/h)：每个头处理 H/h 个投影特征。
    batch_size, num_steps, num_hiddens = X.shape
    X = X.reshape(batch_size, num_steps, num_heads, num_hiddens // num_heads)
    # (B, N, h, H/h) → (B, h, N, H/h)。
    X = X.permute(0, 2, 1, 3)
    # (B, h, N, H/h) → (B*h, N, H/h)。
    # 第一维依次为：样本0的所有头、样本1的所有头……
    return X.reshape(batch_size * num_heads, num_steps, -1)


def transpose_output(X, num_heads):
    """逆转 transpose_qkv 的形状操作，把所有头的输出沿特征维拼接。"""
    batch_heads, num_steps, head_size = X.shape
    # (B*h, N, H/h) → (B, h, N, H/h) → (B, N, h, H/h)。
    X = X.reshape(batch_heads // num_heads, num_heads, num_steps, head_size)
    X = X.permute(0, 2, 1, 3)
    # (B, N, h, H/h) → (B, N, H)，这里是拼接各头，不是求平均。
    return X.reshape(batch_heads // num_heads, num_steps, num_heads * head_size)


class MultiHeadAttention(nn.Module):
    """沿用教材接口，每个头使用缩放点积注意力。"""

    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 num_heads, dropout, bias=False, **kwargs):
        super().__init__(**kwargs)
        if num_heads <= 0 or num_hiddens <= 0 or num_hiddens % num_heads != 0:
            raise ValueError('num_hiddens 和 num_heads 必须为正，且前者能被后者整除')
        self.num_heads = num_heads
        self.attention = d2l.DotProductAttention(dropout)
        # 原始 Q、K、V 的特征维数可以不同，先统一投影到 H 维。
        # 一个大线性层的输出按头分组，等价于各头使用各自的投影参数。
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, valid_lens=None):
        # 输入：queries (B, Q, query_size)，keys (B, K, key_size)，
        # values (B, K, value_size)；键和值的个数 K 必须相同。
        # 各自投影、拆头后：(B*h, Q或K, H/h)。
        queries = transpose_qkv(self.W_q(queries), self.num_heads)
        keys = transpose_qkv(self.W_k(keys), self.num_heads)
        values = transpose_qkv(self.W_v(values), self.num_heads)

        if valid_lens is not None:
            # valid_lens 可为 (B,) 或 (B, Q)，表示允许关注的键的前缀长度。
            # 每个样本的所有头共享掩码；例：[3, 2]、h=2 → [3, 3, 2, 2]。
            # 顺序要与拆头后的批量维一致，因此使用 repeat_interleave。
            valid_lens = valid_lens.repeat_interleave(self.num_heads, dim=0)

        # 每个头：softmax(Q K^T / sqrt(H/h)) V。
        # 先得权重 (B*h, Q, K)，再对 V 加权求和，输出 (B*h, Q, H/h)。
        output = self.attention(queries, keys, values, valid_lens)
        # 合并各头得到 (B, Q, H)，再通过可学习的 W_o 融合各头信息。
        output_concat = transpose_output(output, self.num_heads)
        return self.W_o(output_concat)


def demo_head_reshape():
    """用连续编号直观看到：拆分的是特征维，每个头仍保留全部位置。"""
    X = torch.arange(24).reshape(1, 3, 8)
    split = transpose_qkv(X, num_heads=2)
    print('拆头示例：1 个样本、3 个位置、每个位置 8 个特征')
    print('原始张量 (1, 3, 8)：\n', X)
    print('拆为 2 个头 (2, 3, 4)：\n', split)
    print('合并各头后与原张量一致：',
          torch.equal(transpose_output(split, num_heads=2), X))


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    demo_head_reshape()

    # 教材示例：总特征数 100，5 个头，每个头的特征数为 20。
    num_hiddens, num_heads = 100, 5
    attention = MultiHeadAttention(
        key_size=100, query_size=100, value_size=100,
        num_hiddens=num_hiddens, num_heads=num_heads, dropout=0.5)
    attention.eval()  # 演示时关闭 dropout，方便观察加权汇聚。
    batch_size, num_queries, num_kvpairs = 2, 4, 6
    X = torch.ones((batch_size, num_queries, num_hiddens))
    Y = torch.ones((batch_size, num_kvpairs, num_hiddens))
    valid_lens = torch.tensor([3, 2])
    output = attention(X, Y, Y, valid_lens)

    print('\n教材的多头注意力示例：')
    print('查询形状：', tuple(X.shape))
    print('键、值形状：', tuple(Y.shape))
    print('投影并拆头后的查询形状：',
          tuple(transpose_qkv(attention.W_q(X), num_heads).shape))
    print('每个头的特征数：', num_hiddens // num_heads)
    print('各头的有效长度：', valid_lens.repeat_interleave(num_heads).tolist())
    print('最终输出形状 (B, Q, H)：', tuple(output.shape))

    # 内部把头并入了批量维；还原为 (B, h, Q, K) 便于查看。
    weights = attention.attention.attention_weights.reshape(
        batch_size, num_heads, num_queries, num_kvpairs)
    print('注意力权重形状 (B, h, Q, K)：', tuple(weights.shape))
    print('样本0、头0、查询0的权重：', weights[0, 0, 0])
    print('样本1、头0、查询0的权重：', weights[1, 0, 0])
    print('每个头、每个查询在键上的权重之和：\n', weights.sum(dim=-1))
    print('本例各个位置的键都相同，所以各头对有效位置均匀分配权重。')

    # 换成随机输入，观察不同投影参数带来的不同注意力分布。
    # 未经训练，各头的差异只来自随机初始化，不代表已学到语义分工。
    attention(torch.randn_like(X), torch.randn_like(Y), torch.randn_like(Y),
              valid_lens)
    weights = attention.attention.attention_weights.reshape(
        batch_size, num_heads, num_queries, num_kvpairs)
    print('\n随机输入下，样本0、查询0在5个头中的权重：\n', weights[0, :, 0])


if __name__ == '__main__':
    main()
