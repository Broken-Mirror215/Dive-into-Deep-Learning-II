

import argparse
from pathlib import Path

import torch
from d2l import torch as d2l


def f(x):
    """教材中的真实函数。"""
    return 2 * torch.sin(x) + x**0.8


def generate_dataset(n_train=50, seed=42):
    """沿用 10.2.1 的数据生成方式和种子，便于比较实验结果。"""
    generator = torch.Generator().manual_seed(seed)
    x_train, _ = torch.sort(torch.rand(n_train, generator=generator) * 5)
    noise = torch.normal(0.0, 0.5, (n_train,), generator=generator)
    y_train = f(x_train) + noise
    x_test = torch.arange(0, 5, 0.1)
    y_truth = f(x_test)
    return x_train, y_train, x_test, y_truth


def average_pooling(y_train, n_test):
    """每个测试点都预测为训练输出的平均值，返回形状为 (n_test,) 的张量。"""
    # 等价于给每个训练输出分配相同权重 1/n_train，再加权求和。
    # 这里没有使用输入 x 的位置，因此不同测试点得到的预测完全相同。
    return torch.repeat_interleave(y_train.mean(), n_test)


def plot_kernel_reg(x_train, y_train, x_test, y_truth, y_hat):
    """绘制真实曲线 Truth、预测曲线 Pred 和带噪声的训练样本。"""
    fig, ax = d2l.plt.subplots(figsize=(4.5, 3.5))
    ax.plot(x_test, y_truth, label='Truth')
    ax.plot(x_test, y_hat, '--', label='Pred')
    ax.plot(x_train, y_train, 'o', alpha=0.5, label='Training samples')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_xlim(0, 5)
    ax.set_ylim(-1, 5)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def main(show_plot=True, save_path=None):
    x_train, y_train, x_test, y_truth = generate_dataset()
    n_test = len(x_test)
    # 本节的核心代码：教材直接对 y_train.mean() 重复 n_test 次。
    y_hat = average_pooling(y_train, n_test)
    print(f'训练样本数：{len(x_train)}；测试样本数：{n_test}')
    print(f'训练输出的平均值：{y_train.mean().item():.4f}')
    print('预测形状：', tuple(y_hat.shape))
    print('前 5 个测试输入：', x_test[:5])
    print('对应预测值：', y_hat[:5])
    print('对应真实值：', y_truth[:5])
    print('Pred 是一条水平线：平均汇聚忽略了输入位置，无法跟随真实曲线变化。')
    print('本节直接由数据计算均值，无需反向传播或迭代训练。')

    fig, _ = plot_kernel_reg(x_train, y_train, x_test, y_truth, y_hat)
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
    parser = argparse.ArgumentParser(description='10.2.2：平均汇聚')
    parser.add_argument('--no-show', action='store_true', help='不弹出图窗')
    parser.add_argument('--save', type=Path, help='可选的图片保存路径，默认不保存')
    args = parser.parse_args()
    main(show_plot=not args.no_show, save_path=args.save)
