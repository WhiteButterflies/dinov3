import torch
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

# 方法1: 使用预训练模型的类别
model = models.resnet50(pretrained=True)


# 通常 PyTorch 会自带 imagenet_classes

# 方法2: 从数据集目录生成
def generate_labels_from_dataset(data_dir, output_file):
    dataset = ImageFolder(data_dir)
    class_names = dataset.classes

    with open(output_file, 'w') as f:
        for class_name in class_names:
            f.write(f"{class_name},{dataset.class_to_idx[class_name]}\n")

    print(f"从数据集生成 {len(class_names)} 个标签")


# 使用
generate_labels_from_dataset(
    "/data2/datasets/ILSVRC2012/train/",
    "/data2/datasets/ILSVRC2012/labels.txt"
)
# generate_labels_from_dataset(
#     "/data2/datasets/ILSVRC2012/val/",
#     "/data2/datasets/ILSVRC2012/labels_val.txt"
# )