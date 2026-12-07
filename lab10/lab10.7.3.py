"""10.7.3：残差连接和层规范化。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/transformer.html
本章使用 Post-LN：LayerNorm(X + Dropout(Sublayer(X)))。
"""

import torch
from torch import nn


class AddNorm(nn.Module):
    def __init__(self, normalized_shape, dropout, **kwargs):
        super().__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X, Y):
        # X 为子层输入，Y 为子层输出；残差相加要求两者形状相同。
        return self.ln(X + self.dropout(Y))


@torch.no_grad()
def main():
    X = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    print('教材的二维例子：\n', X)
    print('LayerNorm：每行沿特征维规范化\n', nn.LayerNorm(2)(X))
    print('BatchNorm：训练模式下，每列沿批量维规范化\n', nn.BatchNorm1d(2)(X))

    # 教材先用 [3, 4] 检查 AddNorm 的输出形状。
    add_norm = AddNorm([3, 4], 0.5).eval()
    output = add_norm(torch.ones(2, 3, 4), torch.ones(2, 3, 4))
    print('教材 AddNorm 示例的输出形状：', tuple(output.shape))
    # 真正组装 Transformer 时用 [H]，使每个位置独立规范化，支持变长。
    torch.manual_seed(42)
    X, Y = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    output = AddNorm([4], 0).eval()(X, Y)
    print('按每个位置的4个特征规范化，均值接近0：\n', output.mean(dim=-1))
    print('残差连接保留输入信息；LayerNorm 调整每个位置的特征尺度。')


if __name__ == '__main__':
    main()
