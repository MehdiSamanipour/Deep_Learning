import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import functional as F


# Simulate low light through global brightness reduction and gamma correction.
class SimpleLowLightAugmentation:
    def __init__(
        self,
        probability=0.8,
        brightness_range=(0.25, 0.65),
        gamma_range=(1.3, 2.2),
    ):
        self.probability = probability
        self.brightness_range = brightness_range
        self.gamma_range = gamma_range

    def __call__(self, image, target):
        # Sample whether to transform this image on this access; otherwise retain the original.
        if random.random() < self.probability:
            brightness_factor = random.uniform(
                *self.brightness_range
            )

            image = F.adjust_brightness(
                image,
                brightness_factor,
            )

            # Gamma greater than one further reduces mid-tone intensities.
            gamma = random.uniform(
                *self.gamma_range
            )

            image = F.adjust_gamma(
                image,
                gamma=gamma,
                gain=1.0,
            )

        image = F.to_tensor(image)

        # Photometric changes leave bounding-box coordinates and class labels unchanged.
        return image, target


# Combine darkening with noise and optional colour shifts, blur and local glare.
class RealisticLowLightAugmentation:
    def __init__(
        self,
        probability=0.8,
        brightness_range=(0.20, 0.60),
        gamma_range=(1.4, 2.4),
        noise_std_range=(0.005, 0.035),
        blur_probability=0.30,
        color_shift_probability=0.50,
        glare_probability=0.25,
    ):
        self.probability = probability
        self.brightness_range = brightness_range
        self.gamma_range = gamma_range
        self.noise_std_range = noise_std_range
        self.blur_probability = blur_probability
        self.color_shift_probability = color_shift_probability
        self.glare_probability = glare_probability

    # Scale RGB channels separately to vary the colour balance.
    def _apply_color_shift(self, image):
        image_array = np.asarray(
            image,
            dtype=np.float32,
        ).copy() / 255.0

        red_scale = random.uniform(
            0.85,
            1.10,
        )

        green_scale = random.uniform(
            0.85,
            1.05,
        )

        blue_scale = random.uniform(
            0.90,
            1.20,
        )

        image_array[..., 0] *= red_scale
        image_array[..., 1] *= green_scale
        image_array[..., 2] *= blue_scale

        image_array = np.clip(
            image_array,
            0.0,
            1.0,
        )

        image_array = (
            image_array * 255.0
        ).astype(np.uint8)

        return Image.fromarray(image_array)

    # Add Gaussian noise on the normalised intensity scale, then clip to [0, 1].
    def _apply_noise(self, image):
        tensor = F.to_tensor(image)

        noise_std = random.uniform(
            *self.noise_std_range
        )

        noise = torch.randn_like(
            tensor
        ) * noise_std

        tensor = torch.clamp(
            tensor + noise,
            0.0,
            1.0,
        )

        return F.to_pil_image(tensor)

    # Blend a warm Gaussian light source into a randomly selected image region.
    def _apply_glare(self, image):
        image_array = np.asarray(
            image,
            dtype=np.float32,
        ).copy()

        height, width = image_array.shape[:2]

        center_x = random.randint(
            int(width * 0.2),
            int(width * 0.8),
        )

        center_y = random.randint(
            int(height * 0.15),
            int(height * 0.60),
        )

        radius = random.randint(
            max(20, int(width * 0.02)),
            max(30, int(width * 0.08)),
        )

        strength = random.uniform(
            0.15,
            0.45,
        )

        yy, xx = np.ogrid[
            :height,
            :width,
        ]

        distance = np.sqrt(
            (xx - center_x) ** 2
            + (yy - center_y) ** 2
        )

        mask = np.exp(
            -(distance ** 2)
            / (2.0 * radius ** 2)
        )

        mask = mask[..., None] * strength

        glare_color = np.array(
            [255.0, 235.0, 190.0],
            dtype=np.float32,
        )

        image_array = (
            image_array * (1.0 - mask)
            + glare_color * mask
        )

        image_array = np.clip(
            image_array,
            0,
            255,
        ).astype(np.uint8)

        return Image.fromarray(image_array)

    def __call__(self, image, target):
        # Sample whether to transform this image on this access; otherwise retain the original.
        if random.random() < self.probability:
            brightness_factor = random.uniform(
                *self.brightness_range
            )

            image = F.adjust_brightness(
                image,
                brightness_factor,
            )

            # Gamma greater than one further reduces mid-tone intensities.
            gamma = random.uniform(
                *self.gamma_range
            )

            image = F.adjust_gamma(
                image,
                gamma=gamma,
                gain=1.0,
            )

            if (
                random.random()
                < self.color_shift_probability
            ):
                image = self._apply_color_shift(
                    image
                )

            image = self._apply_noise(
                image
            )

            if (
                random.random()
                < self.blur_probability
            ):
                radius = random.uniform(
                    0.3,
                    1.2,
                )

                image = image.filter(
                    ImageFilter.GaussianBlur(
                        radius=radius
                    )
                )

            if (
                random.random()
                < self.glare_probability
            ):
                image = self._apply_glare(
                    image
                )

        image = F.to_tensor(image)

        # Photometric changes leave bounding-box coordinates and class labels unchanged.
        return image, target


# Omit noise for a separate follow-up ablation; retain the other settings.
class CompositeWithoutNoise(RealisticLowLightAugmentation):
    """Leave-one-component-out control with unchanged C intensity ranges."""
    # Leave pixel values unchanged in this no-noise control.
    def _apply_noise(self, image):
        return image


# Select the augmentation policy named in the training configuration.
def build_training_transform(
    augmentation_name,
):
    if augmentation_name == "none":
        return None

    if augmentation_name == "simple_lowlight":
        return SimpleLowLightAugmentation()

    if augmentation_name == "realistic_lowlight":
        return RealisticLowLightAugmentation()

    if augmentation_name == "composite_without_noise":
        return CompositeWithoutNoise()

    if augmentation_name == "composite_without_blur":
        return RealisticLowLightAugmentation(blur_probability=0.0)

    if augmentation_name == "composite_without_glare":
        return RealisticLowLightAugmentation(glare_probability=0.0)

    # Factorial controls retain the simple transform and its 0.8 application rate.
    if augmentation_name == "composite_without_color":
        return RealisticLowLightAugmentation(color_shift_probability=0.0)

    if augmentation_name in {"simple_c_brightness", "simple_c_gamma", "simple_c_ranges"}:
        simple = SimpleLowLightAugmentation()
        composite = RealisticLowLightAugmentation()
        if augmentation_name != "simple_c_gamma":
            simple.brightness_range = composite.brightness_range
        if augmentation_name != "simple_c_brightness":
            simple.gamma_range = composite.gamma_range
        return simple

    raise ValueError(
        f"Unknown augmentation: {augmentation_name}"
    )
