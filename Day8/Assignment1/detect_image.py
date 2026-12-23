# ==============================================================================
# Step 1: Packages to Install (run in terminal before executing this script)
#   pip install torch torchvision pillow
#   # Optional uv equivalent:
#   # pip install torch torchvision pillow
# ==============================================================================

# Step 2: Imports
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)

'''
Convolutional Neural Network (CNN) : is a class of deep neural networks commonly used for analyzing visual data, such as images and videos. It automatically learns hierarchical feature representations from raw pixel data, making it highly effective for tasks like image classification, object detection, and segmentation.

* R-CNN — Regions with Convolutional Neural Networks: The two-stage object detection family that proposes candidate regions and classifies/refines boxes within them.
* ResNet50 — Residual Network (50 layers): The 50-layer convolutional backbone that uses skip/residual connections to prevent vanishing gradients during training.
* FPN — Feature Pyramid Network: Extracts multi-scale feature maps across layers so the detector can spot both small and large objects effectively.
* V2 — Version 2: Indicates the updated model architecture and improved training recipe compared to the original V1 release.
'''

# Step 3: Local checkpoint path & CUDA availability check
CKPT_PATH = Path("detector_weights.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Step 4: Load Faster R-CNN and cache/restore local weights
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT  # COCO_V1 pretrained weights
model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device)


if CKPT_PATH.exists():
    # Restore previously saved local weights without re-downloading
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
else:
    # Persist a local checkpoint on the first run for offline reuse
    torch.save(model.state_dict(), CKPT_PATH)

# Step 5: Evaluation mode, transform pipeline, and COCO class names
model.eval()
preprocess = weights.transforms()
categories = weights.meta["categories"]



# Step 6: Run detection on an uploaded image and draw bounding boxes
def detect_image(
    image_path: str,
    out_path: str = "detected.png",
    score_thresh: float = 0.6,
):
    # Open the uploaded file and force 3-channel RGB format
    img = Image.open(image_path).convert("RGB")

    # Convert PIL image to normalized tensor and move to CPU/CUDA
    x = preprocess(img).to(device)

    # Disable gradient tracking to save memory and speed up inference
    with torch.no_grad():
        pred = model([x])[0]

    draw = ImageDraw.Draw(img)
    hits = []

    # Iterate through predicted boxes, class IDs, and confidence scores
    for box, label_id, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        s = float(score.item())
        if s < score_thresh:
            continue  # Skip low-confidence detections

        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        name = categories[int(label_id.item())]
        hits.append(
            (
                name,
                round(s, 3),
                [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            )
        )

        # Draw bounding box and label directly onto the image copy
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(0.0, y1 - 14)), f"{name} {s:.2f}", fill="red")

    # Save annotated image to disk and return structured detections
    img.save(out_path)
    return hits

# Step 7: Script entry point for quick verification
if __name__ == "__main__":
    # detections = detect_image("simple.jpg")
    detections = detect_image("image.png")
    print(detections)