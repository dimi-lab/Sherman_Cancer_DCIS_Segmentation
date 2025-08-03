import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision.transforms import Resize


import torch
import torchvision.models.segmentation as models
from torchvision.models.mobilenetv2 import mobilenet_v2

def get_high_res_model():
    model = models.deeplabv3_mobilenet_v3_large(pretrained=True)

    backbone = model.backbone
    first_conv = backbone['0'][0]
    
    original_weights = first_conv.weight.data
    original_bias = first_conv.bias

    new_first_conv = torch.nn.Conv2d(
        in_channels=first_conv.in_channels + 1,  
        out_channels=first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=(first_conv.bias is not None)
    )

    with torch.no_grad():
        new_first_conv.weight[:, :3, :, :] = original_weights
        new_first_conv.weight[:, 3:, :, :] = torch.zeros_like(original_weights[:, :1, :, :])
        if first_conv.bias is not None:
            new_first_conv.bias = original_bias

    backbone['0'][0] = new_first_conv
    
    model.backbone = backbone
    
    model.classifier[4] = nn.Conv2d(
        in_channels=256, out_channels=1, kernel_size=1
    )

    return model





class TwoStageSegmentation(nn.Module):
    def __init__(self, high_res_model):
        super(TwoStageSegmentation, self).__init__()

        # Low-res segmentation model (DeepLabV3 with MobileNetV3 backbone)
        self.low_res_model = deeplabv3_mobilenet_v3_large(pretrained=True)
        self.low_res_model.classifier[4] = nn.Conv2d(
            in_channels=256, out_channels=1, kernel_size=1
        )  # Single-channel output

        # High-res segmentation model (custom 4-channel input)
        self.high_res_model = high_res_model

    def forward(self, low_res_image, high_res_image):
        # Step 1: Low-resolution image segmentation
        low_res_output = self.low_res_model(low_res_image)["out"]  # Output shape: [B, 1, H, W]

        # Step 2: Extract the center region of the low-resolution output
        _, _, low_h, low_w = low_res_output.shape
        center_y, center_x = low_h // 2, low_w // 2
        crop_size = min(low_h, low_w) // 2  # Choose a quarter size crop
        cropped_low_res = low_res_output[
            :, :, center_y - crop_size : center_y + crop_size, center_x - crop_size : center_x + crop_size
        ]

        # Step 3: Resize the cropped output to match the high-resolution image size
        high_h, high_w = high_res_image.shape[2], high_res_image.shape[3]
        resized_low_res = F.interpolate(cropped_low_res, size=(high_h, high_w), mode="bilinear", align_corners=False)

        # Step 4: Concatenate the resized low-res output with the high-res image
        combined_input = torch.cat([high_res_image, resized_low_res], dim=1)  # Shape: [B, 4, H, W]

        # Step 5: High-resolution segmentation
        high_res_output = self.high_res_model(combined_input)

        return high_res_output
