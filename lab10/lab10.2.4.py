

import argparse
from pathlib import Path

import torch
from torch import nn
from d2l import torch as d2l


def f(x):
    return 2 * torch.sin(x) + x**0.8


def generate_dataset(n_train=50, seed=42):
    """沿用前面各节的相同数据，真实曲线不参与训练。"""
    generator = torch.Generator().manual_seed(seed)
    x_train, _ = torch.sort(torch.rand(n_train, generator=generator) * 5)
    noise = torch.normal(0.0, 0.5, (n_train,), generator=generator)
    y_train = f(x_train) + noise
    x_test = torch.arange(0, 5, 0.1)
    return x_train, y_train, x_test, f(x_test)


def demo_batch_matmul():
    """教材的两个 torch.bmm 示例：每批矩阵分别相乘。"""
    X = torch.ones((2, 1, 4))
    Y = torch.ones((2, 4, 6))
    print('批量矩阵乘法：(2, 1, 4) × (2, 4, 6) →',
          tuple(torch.bmm(X, Y).shape))
    weights = torch.ones((2, 10)) * 0.1
    values = torch.arange(20.0).reshape((2, 10))
    # (2, 1, 10) × (2, 10, 1) → (2, 1, 1)。
    result = torch.bmm(weights.unsqueeze(1), values.unsqueeze(-1))
    print('两组均匀加权平均（0～9、10～19）：', result.reshape(-1))


class NWKernelRegression(nn.Module):
    """教材的 Nadaraya-Watson 核回归，只有一个可学习参数 w。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.w = nn.Parameter(torch.rand((1,)))

    def forward(self, queries, keys, values):
        # queries 初始形状：(查询数,)。
        # keys、values：(查询数, 每个查询可参考的键值对数)。
        queries = queries.repeat_interleave(keys.shape[1]).reshape(
            (-1, keys.shape[1]))
        # 和 10.2.3 相比，在距离上乘一个可学习的 w。
        # |w| 越大，注意力越集中；公式中有平方，w 的符号不影响输出。
        self.attention_weights = nn.functional.softmax(
            -((queries - keys) * self.w)**2 / 2, dim=1)
        # 每个查询对应一批矩阵：(1, 键数) × (键数, 1)。
        return torch.bmm(self.attention_weights.unsqueeze(1),
                         values.unsqueeze(-1)).reshape(-1)


def build_training_pairs(x_train, y_train):
    """每个训练查询使用其余样本，避免直接参考自己的答案。"""
    n_train = len(x_train)
    X_tile = x_train.repeat((n_train, 1))
    Y_tile = y_train.repeat((n_train, 1))
    # 去掉对角线，第 i 行删除第 i 个样本，键和值用同一掩码。
    mask = ~torch.eye(n_train, dtype=torch.bool, device=x_train.device)
    keys = X_tile[mask].reshape((n_train, n_train - 1))
    values = Y_tile[mask].reshape((n_train, n_train - 1))
    return keys, values


def train(net, x_train, y_train, num_epochs=5, lr=0.5):
    """按照教材使用平方误差之和及 SGD 更新 w，返回损失历史。"""
    keys, values = build_training_pairs(x_train, y_train)
    print('训练键、值形状：', tuple(keys.shape), tuple(values.shape))
    loss = nn.MSELoss(reduction='none')
    trainer = torch.optim.SGD(net.parameters(), lr=lr)
    history = []
    net.train()
    for epoch in range(num_epochs):
        trainer.zero_grad()
        l = loss(net(x_train, keys, values), y_train)
        total_loss = l.sum()  # 与教材一致，使用 sum，保留对应的梯度尺度。
        history.append(total_loss.item())
        previous_w = net.w.item()
        total_loss.backward()
        trainer.step()
        print(f'第 {epoch + 1} 轮：更新前 loss={total_loss.item():.6f}；'
              f'w={previous_w:.6f} → {net.w.item():.6f}')
    # 教材各轮打印更新前的损失；额外记录最后一次更新后的损失。
    with torch.no_grad():
        final_loss = loss(net(x_train, keys, values), y_train).sum().item()
    history.append(final_loss)
    print(f'最后一次更新后的训练损失：{final_loss:.6f}')
    return history


def plot_results(x_train, y_train, x_test, y_truth, y_hat, fixed_pred,
                 attention_weights, fixed_weights, history):
    """比较预测和注意力；两张热图使用相同的颜色刻度。"""
    fig, axes = d2l.plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(range(len(history)), history, 'o-')
    ax.set(xlabel='Completed SGD updates', ylabel='Sum of squared errors',
           title='Training loss', xticks=range(len(history)))

    ax = axes[0, 1]
    ax.plot(x_test, y_truth, label='Truth')
    ax.plot(x_test, fixed_pred, ':', label='Fixed w=1: 10.2.3')
    ax.plot(x_test, y_hat, '--', label='Pred: learned w')
    ax.plot(x_train, y_train, 'o', alpha=0.4, label='Training samples')
    ax.set(xlabel='x', ylabel='y', xlim=(0, 5), ylim=(-1, 5), title='Prediction')
    ax.legend(fontsize=8)

    vmax = max(fixed_weights.max().item(), attention_weights.max().item())
    for ax, weights, title in zip(
            axes[1], (fixed_weights, attention_weights),
            ('Fixed w=1: 10.2.3', 'Learned w: 10.2.4')):
        pcm = ax.imshow(weights.detach().cpu().numpy(), cmap='Reds',
                        aspect='auto', vmin=0, vmax=vmax)
        ax.set(xlabel='Sorted training sample index (key)',
               ylabel='Sorted testing sample index (query)', title=title)
        fig.colorbar(pcm, ax=ax, label='Weight')
    fig.tight_layout()
    return fig, axes


def main(show_plot=True, save_path=None):
    torch.set_num_threads(1)
    torch.manual_seed(42)  # 固定 w 的初始化，方便复现实验。
    demo_batch_matmul()
    x_train, y_train, x_test, y_truth = generate_dataset()
    net = NWKernelRegression()
    print(f'\n初始 w：{net.w.item():.6f}；学习率：0.5；训练轮数：5')
    history = train(net, x_train, y_train)

    net.eval()
    with torch.no_grad():
        # 测试时，每个查询使用全部 50 个训练样本，形状为 (50, 50)。
        keys = x_train.repeat((len(x_test), 1))
        values = y_train.repeat((len(x_test), 1))
        y_hat = net(x_test, keys, values)
        attention_weights = net.attention_weights.detach().clone()
        # 上一节相当于固定 w=1，用同样数据比较两种预测。
        fixed_weights = nn.functional.softmax(
            -(x_test[:, None] - x_train)**2 / 2, dim=1)
        fixed_pred = fixed_weights @ y_train
    print('\n预测形状：', tuple(y_hat.shape))
    print('测试注意力权重形状：', tuple(attention_weights.shape))
    print(f'固定 w=1 对真实曲线的均方误差：{((fixed_pred - y_truth)**2).mean():.6f}')
    print(f'学习 w 后对真实曲线的均方误差：{((y_hat - y_truth)**2).mean():.6f}')
    print('训练只使用 x_train 和带噪声的 y_train；y_truth 只用于评价和画图。')
    print('w 是模型学到的参数；学习率 0.5、训练轮数 5 是我们设置的超参数。')

    fig, _ = plot_results(
        x_train, y_train, x_test, y_truth, y_hat, fixed_pred,
        attention_weights, fixed_weights, history)
    if save_path is not None:
        save_path = Path(save_path).expanduser().resolve()
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'图片已保存：{save_path}')
    if show_plot:
        if d2l.plt.get_backend().lower() == 'agg':
            print('当前绘图后端无法弹出图窗，可用 --save 路径.png 保存图片。')
        else:
            d2l.plt.show()
    d2l.plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='10.2.4：带参数注意力汇聚')
    parser.add_argument('--no-show', action='store_true', help='不弹出图窗')
    parser.add_argument('--save', type=Path, help='可选的图片保存路径，默认不保存')
    args = parser.parse_args()
    main(show_plot=not args.no_show, save_path=args.save)
