"""Image in, tag dictionary out: {fine_type, coarse_type, pattern, colors, material, embedding}."""
from __future__ import annotations

import numpy as np

from app.services.embedding import get_backend
from app.services.imaging import DISPLAY_SIZE, aspect_ratio, load_image, preprocess
from ml.color import dominant_colors, nearest_named_color
from ml.taxonomy import CLOTHING_ASK_BELOW, CLOTHING_REJECT_BELOW, FINE_TO_COARSE, coarse_of


class NotClothing(Exception):
    """The photo does not look like a clothing item. `sure` False means borderline: the user may confirm it."""

    def __init__(self, prob: float, sure: bool):
        self.prob, self.sure = prob, sure
        super().__init__("This doesn't look like a clothing item. If it is, pick its type and upload it again."
                         if sure else "Not sure this photo shows a clothing item.")


def check_clothing(prob: float | None, confirmed: bool = False):
    if prob is None or prob >= CLOTHING_ASK_BELOW:
        return
    if prob < CLOTHING_REJECT_BELOW:
        raise NotClothing(prob, sure=True)
    if not confirmed:
        raise NotClothing(prob, sure=False)


def tag_image(data: bytes, type_hint: str | None = None, wear: str | None = None, confirmed: bool = False) -> dict:
    """Tag an uploaded photo. `type_hint` (a fine label) overrides the predicted type and skips the clothing check;
    `wear="menswear"` stops the tagger from predicting dresses and skirts. Raises NotClothing for photos that do not
    look like clothing (borderline ones pass when `confirmed`)."""
    img = load_image(data)
    aspect = aspect_ratio(img)
    clean, fg, display = preprocess(img, DISPLAY_SIZE)
    backend = get_backend()
    emb = backend.embed(clean, fg)
    if not type_hint:
        check_clothing(backend.clothing_prob(emb), confirmed)
    tags = backend.tag(clean, emb, aspect, wear)
    if type_hint:
        if type_hint not in FINE_TO_COARSE:
            raise ValueError(f"unknown type '{type_hint}'")
        tags["fine_type"], tags["type_confidence"] = type_hint, 1.0
    colors = [
        {"name": nearest_named_color(rgb), "rgb": list(rgb), "fraction": round(frac, 3)}
        for rgb, frac in dominant_colors(fg, k=3, drop_background=False)
    ]
    return {
        **tags,
        "coarse_type": coarse_of(tags["fine_type"]),
        "colors": colors,
        "embedding": np.asarray(emb, dtype=np.float32),
        "display": display,   # background-removed photo for the app; the original is kept too
    }
