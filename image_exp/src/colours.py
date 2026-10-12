"""Implementation of YCoCg lossless transform.

These transforms are direct copies of the one in:
https://github.com/gengala/ten-pics/blob/main/data/transforms.py#L76
"""

import torch


class Rgb2GenT:
    """G. Gala's version of YCoCg-R."""

    def __call__(self, rgb_images: torch.Tensor) -> torch.Tensor:
        """Transform from RGB to YCoCg-R.

        Args:
            rgb_images: Images as discrete [0,255] tensor

        Returns:
            Transformed images

        """
        assert rgb_images.size(0) == 3

        def forward_lift(x, y):
            diff = (y - x) % 256
            average = (x + (diff >> 1)) % 256
            return average, diff

        red, green, blue = rgb_images[0, ...], rgb_images[1, ...], rgb_images[2, ...]
        temp, co = forward_lift(red, blue)
        y, cg = forward_lift(green, temp)
        ycc_images = torch.stack([y, co, cg], dim=0)
        return ycc_images


class Ycc2RgbLossless:
    """Invert the YCoCg-R transform."""

    def __call__(self, ycc_images: torch.Tensor) -> torch.Tensor:
        """Transform from YCoCg-R to RGB.

        Args:
            ycc_images : Images in the YCoCg-R colorspace

        Returns:
            Transformed images

        """
        assert ycc_images.size(0) == 3

        def reverse_lift(average, diff):
            x = (average - (diff >> 1)) % 256
            y = (x + diff) % 256
            return x, y

        y, co, cg = ycc_images[0, ...], ycc_images[1, ...], ycc_images[2, ...]
        green, temp = reverse_lift(y, cg)
        red, blue = reverse_lift(temp, co)
        rgb_images = torch.stack([red, green, blue], dim=0)
        return rgb_images
