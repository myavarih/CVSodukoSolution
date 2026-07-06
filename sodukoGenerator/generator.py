#!/usr/bin/env python


###########
# Imports #
###########

import base64
import cairo
import io
import numpy as np
import random
import json

from PIL import Image

#############
# Functions #
#############


# Western digits 0-9.
ENGLISH_DIGIT_CHARS = "0123456789"

# Persian/Farsi digits (Extended Arabic-Indic block, U+06F0-U+06F9), in the
# same 0-9 order as ENGLISH_DIGIT_CHARS so `ENGLISH_DIGIT_CHARS[d]` and
# `PERSIAN_DIGIT_CHARS[d]` both mean digit `d`.
PERSIAN_DIGIT_CHARS = "۰۱۲۳۴۵۶۷۸۹"


def digitToChar(digit, lang="en"):
    """Map an integer digit (0-9) to the glyph used to render it."""
    return PERSIAN_DIGIT_CHARS[digit] if lang == "fa" else ENGLISH_DIGIT_CHARS[digit]


def _findFonts(required_chars, allowed_prefixes):
    import matplotlib.font_manager as fm
    from fontTools.ttLib import TTFont

    fonts = set()

    for font in fm.findSystemFonts():
        if not font.endswith((".ttf", ".TTF")):
            continue
        try:
            props = fm.FontProperties(fname=font)
            family = props.get_name()
            if not family or not any(family.startswith(prefix) for prefix in allowed_prefixes):
                continue

            tt = TTFont(font)
            cmap = tt["cmap"]
            if not all(
                any(table.cmap.get(ord(ch)) is not None for table in cmap.tables)
                for ch in required_chars
            ):
                continue

            fonts.add(family)
        except Exception:
            continue

    return sorted(fonts)


def findEnglishFonts():
    allowed_prefixes = (
        "DejaVu",
        "Liberation",
        "Lato",
        "Ubuntu",
        "Adwaita",
        "Carlito",
        "Caladea",
        "FreeSans",
        "FreeSerif",
        "FreeMono",
        "Nimbus",
        "JetBrains Mono",
        "Caskaydia Mono",
        "Cascadia Code",
        "Hack",
        "Open Sans",
        "Roboto",
        "Source Code Pro",
        "PT Sans",
        "PT Serif",
    )
    required_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    return _findFonts(required_chars, allowed_prefixes)


def findPersianFonts(allow_fallback=True):
    """Find system fonts that can render Persian (Extended Arabic-Indic) digits.

    Restricted to well-known open-source Arabic/Persian typefaces that are
    commonly available on Linux (e.g. via the `fonts-noto`, `fonts-lateef`,
    `fonts-scheherazade` packages), analogous to the allowlist used for
    findEnglishFonts().
    
    If allow_fallback=True and no Persian fonts found, returns generic fallbacks
    that might work (though they won't display Arabic script perfectly).
    """
    allowed_prefixes = (
        "Noto Naskh Arabic",
        "Noto Sans Arabic",
        "Noto Kufi Arabic",
        "Amiri",
        "Lateef",
        "Scheherazade",
        "Katibeh",
        "Reem Kufi",
        "Vazirmatn",
        "Vazir",
        "Mada",
        "Cairo",
        "Jomhuria",
        "Harmattan",
        "Aref Ruqaa",
        "Markazi Text",
    )
    # Extended Arabic-Indic digits (Persian) -- this is the block
    # digitToChar() actually renders from, so it's the only one we require.
    required_chars = PERSIAN_DIGIT_CHARS
    fonts = _findFonts(required_chars, allowed_prefixes)
    
    # If no fonts found and fallback enabled, try generic fonts that might support Persian
    if not fonts and allow_fallback:
        print("  [findPersianFonts] No Persian-specific fonts found, trying generic fallbacks...")
        fallback_prefixes = (
            "DejaVu",
            "Liberation",
            "Ubuntu",
            "Noto",  # Any Noto font
        )
        fonts = _findFonts(required_chars, fallback_prefixes)
    
    return fonts


def base64ToPIL(x):
    return Image.open(io.BytesIO(base64.b64decode(x.encode())))


def base64FromPIL(x):
    f = io.BytesIO()
    x.save(f, format="PNG")
    return base64.b64encode(f.getvalue()).decode()


def buildPrintedDigits(filename, size=28, langs=("en", "fa")):
    """Render every digit 0-9 in every available font, for one or more
    languages/scripts, into a CSV of (font, digit, base64 PNG) rows.

    `langs` controls which scripts are rendered: "en" for Latin digits,
    "fa" for Persian digits, or both (default). The digit label is always
    the integer value 0-9 regardless of which script drew it, so a
    downstream classifier trained on this CSV learns to recognise a digit's
    *value*, not its script.
    """
    import csv

    font_finders = {
        "en": findEnglishFonts,
        "fa": findPersianFonts,
    }

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)

        with cairo.ImageSurface(cairo.Format.RGB24, size, size) as surface:
            ctx = cairo.Context(surface)
            ctx.scale(size, size)

            for lang in langs:
                for font in font_finders[lang]():
                    ## Select Font
                    ctx.select_font_face(font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
                    ctx.set_font_size(0.9)

                    for digit in range(10):
                        ### Fill background
                        ctx.rectangle(0, 0, 1, 1)
                        ctx.set_source_rgb(0, 0, 0)
                        ctx.fill()
                        ctx.set_source_rgb(1, 1, 1)

                        ### Write digit
                        char = digitToChar(digit, lang)
                        _, _, width, height, _, _ = ctx.text_extents(char)
                        ctx.move_to(0.5 - width / 2, 0.5 + height / 2)
                        ctx.show_text(char)

                        ### Export
                        g = io.BytesIO()
                        surface.write_to_png(g)
                        img = Image.open(g).convert("L")

                        writer.writerow([font, digit, base64FromPIL(img)])


def apply_lighting(arr, rng=random):
    """Randomly rescale brightness/contrast, simulating different ambient light."""
    contrast = rng.uniform(0.85, 1.15)
    brightness = rng.uniform(0.7, 1.3)
    arr = (arr - 128.0) * contrast + 128.0
    arr = arr * brightness
    return arr


def apply_shadow(arr, rng=random):
    """Blend in a soft directional/radial shadow, as if cast by a hand, phone,
    or nearby object while photographing the sudoku sheet."""
    h, w = arr.shape[:2]
    cx = rng.uniform(-0.3, 1.3) * w
    cy = rng.uniform(-0.3, 1.3) * h
    radius = rng.uniform(0.6, 1.4) * max(h, w)
    strength = rng.uniform(0.15, 0.5)

    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    falloff = np.clip(1.0 - dist / radius, 0.0, 1.0) ** 2
    darken = 1.0 - strength * falloff

    return arr * darken[..., None]


def apply_noise(arr, rng=random):
    """Disabled Gaussian noise (removed for cleaner dataset)."""
    return arr

def apply_photo_effects(
    img,
    rng=random,
    p_lighting=0.85,
    p_shadow=0.5,
    p_noise=0.7,
):
    """Apply a random subset of lighting/shadow/noise effects to a rendered
    PIL image, returning a new PIL image. Each effect is independently
    randomised and independently toggled, so not every photo gets every
    effect (mirrors how real photos vary)."""
    arr = np.asarray(img, dtype=np.float32)

    if rng.random() < p_lighting:
        arr = apply_lighting(arr, rng=rng)
    if rng.random() < p_shadow:
        arr = apply_shadow(arr, rng=rng)
    # Gaussian noise disabled
    # if rng.random() < p_noise:
    #     arr = apply_noise(arr, rng=rng)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def draw(grid, font, size=1024, lang="en"):
    with cairo.ImageSurface(cairo.Format.RGB24, size, size) as surface:
        ctx = cairo.Context(surface)
        ctx.scale(size, size)

        n = int(np.sqrt(grid.shape[0]))

        start = 0.1
        end = 0.9
        step = (end - start) / n**2

        # Background
        ctx.rectangle(0, 0, 1, 1)
        ctx.set_source_rgb(1, 1, 1)
        ctx.fill()

        # Noise
        ctx.save()
        ctx.rotate((random.random() - 0.5) * np.pi / 18)
        ctx.rectangle(
            random.random() * 2 * start,
            random.random() * 2 * start,
            1.05 * (end - start),
            1.05 * (end - start),
        )
        ctx.set_source_rgb(
            0.6 + random.random() * 0.4,
            0.6 + random.random() * 0.4,
            0.6 + random.random() * 0.4,
        )
        ctx.fill()
        ctx.restore()

        # Grid
        ctx.rectangle(start, start, end - start, end - start)
        ctx.set_source_rgb(1, 1, 1)
        ctx.fill_preserve()
        ctx.set_source_rgb(0, 0, 0)
        ctx.set_line_width(0.01)
        ctx.stroke()

        for i, x in enumerate(np.arange(start, end, step)):
            if i == 0:
                continue

            ctx.set_line_width(0.01 if i % n == 0 else 0.005)

            ctx.move_to(start, x)
            ctx.line_to(end, x)
            ctx.stroke()

            ctx.move_to(x, start)
            ctx.line_to(x, end)
            ctx.stroke()

        # Numbers
        ctx.select_font_face(font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(0.09 * (end - start))

        for (i, j), number in np.ndenumerate(grid):
            if number == 0:
                continue

            char = digitToChar(int(number), lang)
            _, _, width, height, _, _ = ctx.text_extents(char)

            ctx.move_to(
                start + (j + 0.5) * step - width / 2,
                start + (i + 0.5) * step + height / 2,
            )
            ctx.show_text(char)

        f = io.BytesIO()
        surface.write_to_png(f)

    img = Image.open(f).convert("RGB")

    # ----------------------------
    # CORNERS (in pixel space)
    # ----------------------------
    grid_corners = np.array([
        [start * size, start * size],   # TL
        [end * size, start * size],     # TR
        [end * size, end * size],       # BR
        [start * size, end * size],     # BL
    ], dtype=np.float32)

    # ----------------------------
    # RANDOM ROTATION
    # ----------------------------
    angle = random.uniform(-12, 12)

    rotated = img.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(255, 255, 255)
    )

    # ----------------------------
    # CORRECT GEOMETRIC TRANSFORM
    # ----------------------------
    # NOTE 1: PIL's Image.rotate(angle) rotates the *displayed* image
    # counter-clockwise for positive angle. Pixel coordinates have y
    # pointing DOWN though, so the "standard" CCW rotation matrix
    # [[c, -s], [s, c]] built from +theta actually corresponds to a
    # visually CLOCKWISE rotation in image space -- the opposite of what
    # rotate() just did to the pixels. Negating the angle here makes the
    # matrix match PIL's convention.
    theta = np.radians(-angle)
    c, s = np.cos(theta), np.sin(theta)

    R = np.array([
        [c, -s],
        [s,  c]
    ], dtype=np.float32)

    w, h = img.size  # pre-rotation size; rotation is about the pre-rotation center
    cx, cy = w / 2, h / 2

    def rotate_points(points):
        out = []
        for p in points:
            p = p - np.array([cx, cy])
            p = R @ p
            out.append(p)
        return np.array(out)

    # NOTE 2: expand=True resizes the canvas to fit the ROTATED FULL IMAGE,
    # not the rotated grid. The grid sits inset from the image edges
    # (start=0.1..end=0.9), so its own rotated bounding box has a different
    # origin than the actual output canvas. Shifting by the grid corners'
    # own minimum (as in the original code) introduces a constant offset
    # error. The shift must instead be computed from the full image's four
    # corners, since that's what determines where (0, 0) of the expanded
    # canvas actually is. (Verified empirically: this matches the true
    # rendered corner positions to sub-pixel accuracy.)
    image_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    canvas_shift = rotate_points(image_corners).min(axis=0)

    rotated_corners = rotate_points(grid_corners) - canvas_shift

    corners_dict = {
        "top_left":     [int(x) for x in rotated_corners[0]],
        "top_right":    [int(x) for x in rotated_corners[1]],
        "bottom_right": [int(x) for x in rotated_corners[2]],
        "bottom_left":  [int(x) for x in rotated_corners[3]],
    }

    # ----------------------------
    # PHOTO EFFECTS (lighting, shadow, sensor noise)
    # ----------------------------
    rotated = apply_photo_effects(rotated)

    return rotated, corners_dict

########
# Main #
########

if __name__ == "__main__":
    # Imports
    import argparse
    import os
    import random

    from solver import Sudoku

    random.seed(42)

    # Parser
    parser = argparse.ArgumentParser(description="Sudoku Solver")
    parser.add_argument("-o", "--output", default="sudoku")
    parser.add_argument("-n", "--number", type=int, default=300)
    parser.add_argument(
        "-l",
        "--lang",
        choices=["en", "fa", "mixed"],
        default="mixed",
        help="Digit script to render on generated boards: English, Farsi, or a "
        "random mix of both per board (default).",
    )
    args = parser.parse_args()

    # Project root (one level above sodukoGenerator/)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Output directories inside data/raw/sudoku/source_3/
    gen_dir = os.path.join(project_root, "data", "raw", "sudoku", "source_3")
    images_dir = os.path.join(gen_dir, "images")
    manifests_dir = os.path.join(gen_dir, "manifests")
    labels_dir = os.path.join(gen_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(manifests_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    jpg_path = os.path.join(images_dir, args.output) + "_{:04}.jpg"
    dat_path = os.path.join(manifests_dir, args.output) + "_{:04}.dat"
    json_path = os.path.join(labels_dir, args.output) + "_{:04}.json"

    # Fonts (only look up the ones we'll actually need)
    fonts_by_lang = {}
    if args.lang in ("en", "mixed"):
        fonts_by_lang["en"] = findEnglishFonts()
        print(f"[fonts] Found {len(fonts_by_lang['en'])} English fonts")
    
    if args.lang in ("fa", "mixed"):
        fonts_by_lang["fa"] = findPersianFonts(allow_fallback=True)
        if not fonts_by_lang["fa"]:
            print(
                "⚠️  WARNING: NO Persian fonts found on this system!\n"
                "   To fix, install Persian fonts:\n"
                "   Ubuntu/Debian: sudo apt-get install fonts-noto fonts-lateef fonts-scheherazade\n"
                "   Fedora: sudo dnf install google-noto-arabic-fonts fonts-lateef\n"
                "   macOS: brew install font-noto-naskh-arabic\n"
                "   Farsi sudokus will be SKIPPED if only English is available."
            )
        else:
            print(f"[fonts] Found {len(fonts_by_lang['fa'])} Persian fonts")
    
    # Validate we have at least some fonts
    if args.lang == "fa" and not fonts_by_lang.get("fa"):
        print("❌ FATAL: Requested Farsi (--lang=fa) but no Persian fonts available!")
        exit(1)
    
    if args.lang == "mixed" and not any(fonts_by_lang.values()):
        print("❌ FATAL: No fonts found at all (English or Persian)!")
        exit(1)

    # Grids
    lang_counts = {"en": 0, "fa": 0}
    for i in range(1, args.number + 1):
        for solution in Sudoku(n=3, d=2).solve(shuffle=True):
            break

        solution = Sudoku(grid=solution).unsolve()

        ## Pick a language for this board
        available_langs = [l for l in fonts_by_lang if fonts_by_lang[l]]
        
        if not available_langs:
            print(f"❌ ERROR at iteration {i}: No fonts available! Check font installation.")
            break
        
        if args.lang == "mixed":
            lang = random.choice(available_langs)
        else:
            lang = args.lang
            if lang not in available_langs:
                print(f"❌ ERROR at iteration {i}: Requested lang '{lang}' not available!")
                break
        
        font = random.choice(fonts_by_lang[lang])
        lang_counts[lang] += 1

        ## Draw
        img, corners = draw(solution, font, lang=lang)
        
        # Log every 50th image (progress indicator)
        if i % 50 == 0:
            print(f"  [{i:4d}/{args.number}] Generated {lang} sudoku with font: {font}")

        ## Save
        img.save(jpg_path.format(i))

        np.savetxt(dat_path.format(i), solution, fmt="%d")

        with open(json_path.format(i), "w") as f:
            json.dump(corners, f, indent=4)
    
    # Print summary
    print("\n" + "="*70)
    print("✅ GENERATION COMPLETE!")
    print("="*70)
    print(f"Total sudokus generated: {args.number}")
    if args.lang == "mixed":
        print(f"  English sudokus: {lang_counts['en']} ({100*lang_counts['en']/args.number:.1f}%)")
        print(f"  Farsi sudokus:   {lang_counts['fa']} ({100*lang_counts['fa']/args.number:.1f}%)")
    else:
        print(f"  Language: {args.lang}")
    print(f"Images saved to: {images_dir}")
    print(f"Manifests saved to: {manifests_dir}")
    print(f"Labels saved to: {labels_dir}")
    print("="*70)