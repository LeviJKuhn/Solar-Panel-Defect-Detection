"""GradCAM explainability."""
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def apply_gradcam(model, image_tensor, target_layer, device, class_idx=None):
    model.eval()

    cam = GradCAM(model=model, target_layers=[target_layer])

    targets = None
    if class_idx is not None:
        targets = [ClassifierOutputTarget(class_idx)]

    grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]

    img = image_tensor[0].cpu().permute(1, 2, 0).numpy()
    img = (img - img.min()) / (img.max() - img.min())

    visualization = show_cam_on_image(img, grayscale_cam, use_rgb=True)

    plt.imshow(visualization)
    plt.axis("off")
    plt.show()

    return grayscale_cam


def compute_gradcam(model, image_tensor, target_layer, class_idx=None):
    """Return the raw Grad-CAM heatmap (H x W, values 0-1) without plotting.

    Use this from the Streamlit app: matplotlib's plt.show() doesn't display
    there, so the app blends the heatmap onto the image itself.
    """
    model.eval()
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(class_idx)] if class_idx is not None else None
    return cam(input_tensor=image_tensor, targets=targets)[0, :]


def overlay_heatmap(rgb_image, grayscale_cam, image_weight=0.5):
    """Blend a Grad-CAM heatmap onto an RGB float image (H x W x 3, values 0-1).

    image_weight: 1.0 shows only the photo, 0.0 shows only the heatmap.
    """
    return show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True, image_weight=image_weight)
