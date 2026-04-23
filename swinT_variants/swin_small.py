import torch
import timm


def create_model(num_classes=1000, pretrained=False):
    return timm.create_model(
        "swin_small_patch4_window7_224",
        pretrained=pretrained,
        num_classes=num_classes,
    )


if __name__ == "__main__":
    model = create_model(num_classes=1000, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print("swin_small output shape:", tuple(y.shape))
