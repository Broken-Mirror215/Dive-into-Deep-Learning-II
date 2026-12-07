"""10.7.2：基于位置的前馈网络。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
同一个两层 MLP 独立作用于每个位置，在特征维上做变换。
"""

import torch
from torch import nn


class PositionWiseFFN(nn.Module):
    def __init__(self, ffn_num_input, ffn_num_hiddens, ffn_num_outputs,
                 **kwargs):
        super().__init__(**kwargs)
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    def forward(self, X):
        # (B, T, input) → (B, T, hidden) → (B, T, output)。
        # Linear 只改变最后一维，所有位置共享同一组参数。
        return self.dense2(self.relu(self.dense1(X)))


@torch.no_grad()
def main():
    torch.manual_seed(42)
    ffn = PositionWiseFFN(4, 4, 8)
    X = torch.ones((2, 3, 4))
    Y = ffn(X)
    print('输入 (B, T, input)：', tuple(X.shape))
    print('输出 (B, T, output)：', tuple(Y.shape))
    print('第一个样本的3个位置：\n', Y[0])
    print('各位置输入相同时，输出也相同：', torch.allclose(Y[0, 0], Y[0, 1]))
    changed = X.clone()
    changed[0, 0] += 1
    print('只改变位置0，位置1的输出保持不变：',
          torch.allclose(ffn(changed)[0, 1], Y[0, 1]))
    print('注意力负责位置之间的信息交流；FFN 对每个位置的特征作非线性变换。')


if __name__ == '__main__':
    main()
