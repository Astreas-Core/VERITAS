import io
import random
from PIL import Image, ImageFilter
from torchvision import transforms

# ImageNet normalization for pretrained EfficientNet-B0 and ViT-Tiny
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomJPEGCompression:
    """Randomly re-encode PIL image as JPEG (including heavy thumbnail compression)."""

    def __init__(self, p: float = 0.40, quality_range: tuple[int, int] = (40, 96)):
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


class RandomScreenshotSim:
    """Simulate taking a screenshot or saving a web thumbnail (downscale + PNG/JPEG)."""

    def __init__(self, p: float = 0.30, min_side: int = 240, max_side: int = 512):
        self.p = p
        self.min_side = min_side
        self.max_side = max_side

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        target_short = random.randint(self.min_side, self.max_side)
        if min(w, h) > target_short:
            scale = target_short / float(min(w, h))
            new_w = max(64, int(round(w * scale)))
            new_h = max(64, int(round(h * scale)))
            resample = random.choice([Image.BILINEAR, Image.BICUBIC])
            img = img.resize((new_w, new_h), resample=resample)
        if random.random() < 0.5:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            buf.seek(0)
            with Image.open(buf) as png_img:
                return png_img.convert("RGB")
        return img


class RandomRecaptureSim:
    """Simulate smartphone re-capture of screens or casual selfie lighting/sharpening."""

    def __init__(self, p: float = 0.25):
        self.p = p
        self.perspective = transforms.RandomPerspective(distortion_scale=0.05, p=0.5)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        img = self.perspective(img)
        if random.random() < 0.5:
            img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3))
        return img


train_transforms = transforms.Compose([
    RandomScreenshotSim(p=0.30, min_side=240, max_side=512),
    RandomRecaptureSim(p=0.25),
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.6, 1.0),
        ratio=(0.8, 1.25),
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    RandomJPEGCompression(p=0.40, quality_range=(40, 96)),
    transforms.RandomApply(
        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
        p=0.15,
    ),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1,
        saturation=0.1,
        hue=0.02,
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

validation_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

if __name__ == "__main__":
    print("VERITAS preprocessing initialized!")
    print("Training augmentation: RandomScreenshotSim, RandomResizedCrop, Flip, JPEG(40-96), Blur, ColorJitter")
