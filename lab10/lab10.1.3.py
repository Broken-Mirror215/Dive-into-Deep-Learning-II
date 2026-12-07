"""《动手学深度学习》PyTorch 版 10.1.3：注意力的可视化。

教材：https://zh.d2l.ai/chapter_attention-mechanisms/attention-cues.html
运行本文件，显示教材的注意力热图，并将图片保存到脚本所在目录。
"""

import argparse
from pathlib import Path

import torch
from d2l import torch as d2l


def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(2.5, 2.5),
                  cmap='Reds'):
    """绘制注意力矩阵，返回 Figure 和二维 Axes 数组。

    matrices 的形状为（子图行数，子图列数，查询数，键数）。
    后两维构成一张热图：行表示查询，列表示键，颜色表示注意力权重。
    """
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]
    # squeeze=False 使只有一张子图时，axes 仍保持二维，便于统一遍历。
    fig, axes = d2l.plt.subplots(
        num_rows, num_cols, figsize=figsize,
        sharex=True, sharey=True, squeeze=False)
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            # Matplotlib 使用 CPU 上的 NumPy 数组；绘图无需保留梯度。
            pcm = ax.imshow(matrix.detach().cpu().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    # 所有子图共用一个颜色条，教材示例中权重范围为 0～1。
    fig.colorbar(pcm, ax=axes, shrink=0.6)
    return fig, axes


def main(show_plot=True):
    # eye(10) 创建 10×10 单位矩阵：对角线为 1，其余为 0。
    # 这是手工构造的演示权重，并非模型训练或计算出的注意力。
    # 第 i 个查询只关注第 i 个键，因此热图会出现一条红色对角线。
    attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
    print('注意力权重形状：', tuple(attention_weights.shape))
    print('四个维度依次为：子图行数、子图列数、查询数、键数。')
    print('每个查询对应的权重之和：', attention_weights.sum(dim=-1))

    fig, _ = show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')
    figure_path = Path(__file__).resolve().with_name(
        'lab10.1.3-attention-weights.png')
    fig.savefig(figure_path, dpi=150, bbox_inches='tight')
    print(f'热图已保存：{figure_path}')
    print('横轴是键，纵轴是查询；颜色越红，注意力权重越大。')
    if show_plot and d2l.plt.get_backend().lower() != 'agg':
        d2l.plt.show()
    d2l.plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='10.1.3：注意力的可视化')
    parser.add_argument('--no-show', action='store_true', help='仅保存图片，不弹出图窗')
    args = parser.parse_args()
    main(show_plot=not args.no_show)
