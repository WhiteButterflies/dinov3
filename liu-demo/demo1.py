import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

from transformers import pipeline
from transformers.image_utils import load_image

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm


def compute_patch_similarity_heatmap(patch_features, H, W, target_patch_coord):
    """
    计算指定patch与其他所有patch的余弦相似性，并生成热力图

    Args:
        patch_features: patch特征张量, shape (1, num_patches, feature_dim)
        H: patch网格高度
        W: patch网格宽度
        target_patch_coord: 目标patch坐标 (h_idx, w_idx)

    Returns:
        heatmap: 相似性热力图, shape (H, W)
    """

    assert patch_features.shape[1] == H * W, f"特征数量{H * W}与网格大小{H}x{W}不匹配"

    # 提取目标patch的特征
    target_idx = target_patch_coord[0] * W + target_patch_coord[1]
    target_feature = patch_features[0, target_idx]  # shape (feature_dim,)

    # 计算余弦相似性
    similarities = F.cosine_similarity(
        target_feature.unsqueeze(0),  # shape (1, feature_dim)
        patch_features[0],  # shape (num_patches, feature_dim)
        dim=1
    )

    # 重塑为2D热力图
    heatmap = similarities.reshape(H, W).cpu().numpy()

    return heatmap


def plot_similarity_heatmap(heatmap, target_patch_coord):
    """
    绘制相似性热力图，并在目标patch位置显示红点

    Args:
        heatmap: 相似性热力图, shape (H, W)
        target_patch_coord: 目标patch坐标 (h_idx, w_idx)
        original_img_size: 原始图像尺寸 (可选，用于调整显示比例)
        patch_size: 每个patch的像素大小
    """
    H, W = heatmap.shape

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # 显示热力图
    im = ax.imshow(heatmap, cmap='viridis', aspect='equal')

    # 在目标patch位置添加红点
    target_h, target_w = target_patch_coord
    ax.plot(target_w, target_h, 'ro', markersize=10, markeredgecolor='white', markeredgewidth=2)

    # 添加颜色条
    plt.colorbar(im, ax=ax, label='Cosine Similarity')

    # 设置坐标轴标签
    ax.set_xlabel('Width (patch index)')
    ax.set_ylabel('Height (patch index)')
    ax.set_title(f'Cosine Similarity to Patch at ({target_h}, {target_w})')

    # 设置网格线
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=0.5)
    ax.tick_params(which="minor", size=0)

    # 设置主刻度
    ax.set_xticks(np.arange(0, W, max(1, W // 10)))
    ax.set_yticks(np.arange(0, H, max(1, H // 10)))

    plt.tight_layout()
    plt.show()

    return fig, ax


# 你的图像的位置
# url = "/home/lqh/Desktop/image_liu.jpeg"
# url = "/data2/lqh/data/lasot/airplane/airplane-1/img/00000001.jpg"
url = "/data2/lqh/data/OTB2015_TTT/Basketball/img/0316.jpg"
# url = "/data2/lqh/data/OTB2015_TTT/Basketball/img/0284.jpg"
image = load_image(url)
print(image)

transform = transforms.Compose([
    transforms.ToTensor(),  # 将PIL图像转换为Tensor (0-1范围)
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 可选：标准化
])
tensor_image = transform(image).unsqueeze(0)
image = tensor_image.cuda()

pretrained_model_name = "/data2/lqh/workspace_pycharm/dinov3/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
# pretrained_model_name = "/data2/lqh/workspace_pycharm/dinov3/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
model = torch.hub.load("./", 'dinov3_vitl16', source='local', weights=pretrained_model_name)
model.cuda()
print(model)

all_attributes = dir(model)
print("所有属性和方法:")
for attr in all_attributes:
    print(attr)
print("\n只显示方法（函数）:")
methods = [attr for attr in all_attributes if callable(getattr(model, attr))]
for method in methods:
    print(method)

with torch.inference_mode():
    # for i in tqdm(range(1000)):

    tokens, (H, W) = model.prepare_tokens_with_masks(image)#1200*801:1994FPS,patch embedding only.
    print(f"Patch 分辨率: 高度 {H} patches, 宽度 {W} patches")
    print(f"总共 {H * W} 个 patches")

    features_dict = model.forward_features(image)

    patch_features = features_dict["x_norm_patchtokens"]
    print("patch_features.shape: ", patch_features.shape)

    # 你选中的目标patch的坐标，注意要在[0,H-1]和[0,W-1]范围内。
    target_patch_coord = (19,21 )
    heatmap = compute_patch_similarity_heatmap(patch_features, H, W, target_patch_coord)

    plot_similarity_heatmap(heatmap, target_patch_coord)