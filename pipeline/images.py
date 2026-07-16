from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat


def validate_image(path: Path, minimum_side: int = 512) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 10_000:
            return False
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            return min(width, height) >= minimum_side
    except (OSError, ValueError):
        return False


def validate_generated_image(
    path: Path,
    aspect_ratio: str = "16:9",
    minimum_side: int = 512,
    ratio_tolerance: float = 0.08,
) -> bool:
    if not validate_image(path, minimum_side):
        return False
    try:
        left, right = (float(part) for part in aspect_ratio.split(":", 1))
        expected_ratio = left / right
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            if abs(width / height - expected_ratio) / expected_ratio > ratio_tolerance:
                return False
            preview = ImageOps.exif_transpose(image).convert("RGB").resize((64, 64))
            if sum(ImageStat.Stat(preview).stddev) < 6.0:
                return False
        return True
    except (OSError, ValueError, ZeroDivisionError):
        return False


def save_normalized_image(data: bytes, target: Path) -> None:
    from io import BytesIO

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.png")
    with Image.open(BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if min(image.size) < 512:
            raise ValueError(f"Generated image is too small: {image.size}")
        image.save(temporary, format="PNG", optimize=True)
    temporary.replace(target)


def create_contact_sheets(
    project_root: Path,
    state: dict[str, Any],
    maximum_sheets: int = 2,
) -> list[Path]:
    image_dir = project_root / "images"
    scenes = [
        scene
        for scene in state.get("scenes", [])
        if validate_image(image_dir / f"{state['prefix']}-{int(scene['index']):03d}.png")
    ]
    if not scenes:
        raise RuntimeError("No processed images are available for contact sheets")
    output_dir = project_root / "contact_sheets"
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_count = min(maximum_sheets, len(scenes))
    per_sheet = math.ceil(len(scenes) / sheet_count)
    outputs: list[Path] = []
    font = _load_font(18)
    for sheet_number in range(sheet_count):
        subset = scenes[sheet_number * per_sheet : (sheet_number + 1) * per_sheet]
        if not subset:
            continue
        columns = min(12, max(3, math.ceil(math.sqrt(len(subset) * 16 / 9))))
        rows = math.ceil(len(subset) / columns)
        tile_width, image_height, label_height = 360, 203, 36
        sheet = Image.new(
            "RGB",
            (columns * tile_width, rows * (image_height + label_height)),
            "#151817",
        )
        draw = ImageDraw.Draw(sheet)
        for position, scene in enumerate(subset):
            row, column = divmod(position, columns)
            x = column * tile_width
            y = row * (image_height + label_height)
            source_path = image_dir / f"{state['prefix']}-{int(scene['index']):03d}.png"
            with Image.open(source_path) as source:
                frame = ImageOps.fit(
                    ImageOps.exif_transpose(source).convert("RGB"),
                    (tile_width, image_height),
                    method=Image.Resampling.LANCZOS,
                )
            sheet.paste(frame, (x, y))
            label = f"{state['prefix']}-{int(scene['index']):03d}"
            draw.rectangle((x, y + image_height, x + tile_width, y + image_height + label_height), fill="#151817")
            draw.text((x + 10, y + image_height + 4), label, fill="#f4f1e8", font=font)
        target = output_dir / f"{state['prefix']}-SHEET-{sheet_number + 1:02d}.jpg"
        sheet.save(target, format="JPEG", quality=92, optimize=True)
        outputs.append(target)
    return outputs


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
    )
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()
