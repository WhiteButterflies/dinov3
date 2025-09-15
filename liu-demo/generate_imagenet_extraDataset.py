from dinov3.data.datasets import ImageNet

for split in ImageNet.Split:
    # if split in ['train','val']:
    dataset = ImageNet(split=split, root="/data2/datasets/ILSVRC2012/", extra="/data2/datasets/ILSVRC2012_extra")
    dataset.dump_extra()