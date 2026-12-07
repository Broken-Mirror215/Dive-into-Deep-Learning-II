

import argparse
from pathlib import Path

import torch
from d2l import torch as d2l


def f(x):
    """教材中的真实函数，不包含噪声。"""
    return 2 * torch.sin(x) + x**0.8


def generate_dataset(n_train=50, seed=42):
    """返回训练输入、带噪声的训练输出、测试输入和真实测试输出。"""
    # 固定局部随机数种子，使重复运行得到相同的数据，便于观察后续实验。
    generator = torch.Generator().manual_seed(seed)
    # 从 [0, 5) 均匀采样，并将输入从小到大排列。
    # 后面画注意力热图时，排序有助于观察查询与键的位置关系。
    x_train, _ = torch.sort(torch.rand(n_train, generator=generator) * 5)
    # 每个训练输出都加入独立高斯噪声：均值 0，标准差 0.5。
    noise = torch.normal(0.0, 0.5, (n_train,), generator=generator)
    y_train = f(x_train) + noise

    # 测试输入为 0、0.1、……、4.9，共 50 个点；真实输出不加噪声。
    x_test = torch.arange(0, 5, 0.1)
    y_truth = f(x_test)
    return x_train, y_train, x_test, y_truth


def plot_kernel_reg(x_train, y_train, x_test, y_truth, y_hat=None):
    """绘制训练样本、真实曲线，以及后续章节可传入的预测曲线。"""
    # 将教材 Notebook 中依赖的变量改成显式参数，便于独立运行和复用。
    fig, ax = d2l.plt.subplots(figsize=(4.5, 3.5))
    ax.plot(x_test, y_truth, label='Truth')
    if y_hat is not None:
        ax.plot(x_test, y_hat, '--', label='Pred')
    ax.plot(x_train, y_train, 'o', alpha=0.5, label='Training samples')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_xlim(0, 5)
    ax.set_ylim(-1, 5)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def main(show_plot=True):
    x_train, y_train, x_test, y_truth = generate_dataset()
    print(f'训练样本数：{len(x_train)}；测试样本数：{len(x_test)}')
    print('x_train、y_train、x_test、y_truth 的形状：')
    print([tuple(x.shape) for x in (x_train, y_train, x_test, y_truth)])
    print('前 5 个训练输入：', x_train[:5])
    print('对应的带噪声训练输出：', y_train[:5])
    print('对应的真实函数值：', f(x_train[:5]))

    fig, _ = plot_kernel_reg(x_train, y_train, x_test, y_truth)
    figure_path = Path(__file__).resolve().with_name('lab10.2.1-dataset.png')
    fig.savefig(figure_path, dpi=150, bbox_inches='tight')
    print(f'数据集图片已保存：{figure_path}')
    print('圆点是带噪声的训练样本，Truth 是不加噪声的真实曲线。')
    print('本节尚未建立或训练模型，因此图中没有 Pred 预测曲线。')
    if show_plot and d2l.plt.get_backend().lower() != 'agg':
        d2l.plt.show()
    d2l.plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='10.2.1：生成回归数据集')
    parser.add_argument('--no-show', action='store_true', help='仅保存图片，不弹出图窗')
    args = parser.parse_args()
    main(show_plot=not args.no_show)
