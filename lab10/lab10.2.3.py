

import argparse
from pathlib import Path

import torch
from torch import nn
from d2l import torch as d2l


def f(x):
    """不带噪声的真实函数，只用于生成数据和评价预测。"""
    return 2 * torch.sin(x) + x**0.8


def generate_dataset(n_train=50, seed=42):
    """与 10.2.1、10.2.2 保持相同的数据及随机数种子。"""
    generator = torch.Generator().manual_seed(seed)
    x_train, _ = torch.sort(torch.rand(n_train, generator=generator) * 5)
    noise = torch.normal(0.0, 0.5, (n_train,), generator=generator)
    y_train = f(x_train) + noise
    x_test = torch.arange(0, 5, 0.1)
    y_truth = f(x_test)
    return x_train, y_train, x_test, y_truth


def attention_pooling(x_test, x_train, y_train):
    """返回测试点的预测值 (n_test,) 和注意力权重 (n_test, n_train)。"""
    n_train = len(x_train)
    # 查询 query：待预测的 x_test；键 key：训练输入 x_train。
    # 每行重复一个查询，例如 [2.5, 2.5, ...]，便于与全部键比较。
    X_repeat = x_test.repeat_interleave(n_train).reshape((-1, n_train))
    # 距离越近，负平方距离越大，softmax 分配的权重也越大。
    # dim=1 表示在所有训练样本之间分配权重，每一行之和为 1。
    attention_weights = nn.functional.softmax(
        -(X_repeat - x_train)**2 / 2, dim=1)
    # 值 value：带噪声的训练输出 y_train。
    # (n_test, n_train) @ (n_train,) → (n_test,)。
    # 每个预测值都是所有 y_train 的加权和；这里没有使用 y_truth。
    y_hat = torch.matmul(attention_weights, y_train)
    return y_hat, attention_weights


def plot_results(x_train, y_train, x_test, y_truth, y_hat, attention_weights):
    """左图比较预测，右图显示每个查询分配给各训练样本的权重。"""
    fig, axes = d2l.plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(x_test, y_truth, label='Truth')
    ax.plot(x_test, y_hat, '--', label='Pred: attention')
    # 额外画出上一节的平均汇聚水平线，便于直接比较。
    ax.axhline(y_train.mean().item(), color='gray', linestyle=':',
               label='Mean: 10.2.2')
    ax.plot(x_train, y_train, 'o', alpha=0.5, label='Training samples')
    ax.set(xlabel='x', ylabel='y', xlim=(0, 5), ylim=(-1, 5),
           title='Prediction')
    ax.legend(fontsize=8)

    # 与教材热图一样：第 i 行是第 i 个查询，第 j 列是第 j 个键。
    # 两组输入都已排序，但训练输入并不等间距，所以红带不一定是直线。
    ax = axes[1]
    pcm = ax.imshow(attention_weights.detach().cpu().numpy(), cmap='Reds',
                    aspect='auto', vmin=0)
    ax.set(xlabel='Sorted training sample index (key)',
           ylabel='Sorted testing sample index (query)',
           title='Attention weights')
    fig.colorbar(pcm, ax=ax, label='Weight')
    fig.tight_layout()
    return fig, axes


def main(show_plot=True, save_path=None):
    x_train, y_train, x_test, y_truth = generate_dataset()
    y_hat, attention_weights = attention_pooling(x_test, x_train, y_train)
    mean_pred = y_train.mean().expand_as(x_test)
    print('预测形状：', tuple(y_hat.shape))
    print('注意力权重形状（查询数，键数）：', tuple(attention_weights.shape))
    print(f'平均汇聚对真实曲线的均方误差：{((mean_pred - y_truth)**2).mean():.4f}')
    print(f'注意力汇聚对真实曲线的均方误差：{((y_hat - y_truth)**2).mean():.4f}')

    # 选第 25 个查询（下标从 0 开始，即 x=2.5），观察具体分配。
    query_index = 25
    weights = attention_weights[query_index]
    print(f'\n例：热图第 {query_index} 行，查询 x={x_test[query_index]:.1f}')
    print(f'这一行全部 {len(x_train)} 个权重之和：{weights.sum():.6f}')
    print('权重最大的 3 个训练样本（最终预测仍使用全部样本）：')
    for index in weights.topk(3).indices.tolist():
        print(f'  列 {index:2d}：键 x={x_train[index]:.3f}，'
              f'值 y={y_train[index]:.3f}，权重={weights[index]:.4f}')
    print(f'所有训练输出按这一行权重加权求和，预测 y={y_hat[query_index]:.4f}')
    print('这使用固定的高斯核，没有需要反向传播学习的模型参数。')

    fig, _ = plot_results(
        x_train, y_train, x_test, y_truth, y_hat, attention_weights)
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
    parser = argparse.ArgumentParser(description='10.2.3：非参数注意力汇聚')
    parser.add_argument('--no-show', action='store_true', help='不弹出图窗')
    parser.add_argument('--save', type=Path, help='可选的图片保存路径，默认不保存')
    args = parser.parse_args()
    main(show_plot=not args.no_show, save_path=args.save)
