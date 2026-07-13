"""
Generate individual Farsi digit images with various fonts for training.

This script creates a dataset of Farsi digits (۰-۹) rendered with different
fonts, sizes, and augmentations. The output is ready for training digit
recognition models.
"""

import os
import numpy as np
import cv2
import cairo
import io
import random
from pathlib import Path
from tqdm import tqdm


PERSIAN_DIGIT_CHARS = "۰۱۲۳۴۵۶۷۸۹"


def digitToChar(digit):
    """Map an integer digit (0-9) to the Persian character."""
    return PERSIAN_DIGIT_CHARS[digit]


def find_persian_fonts():
    """Find available Persian fonts on the system."""
    import matplotlib.font_manager as fm
    from fontTools.ttLib import TTFont
    
    allowed_prefixes = (
        "Anjoman",
        "Aviny",
        "AzarMehr",
        "Badee",
        "Bahman",
        "Bidad",
        "Bonyade Koodak",
        "Dana",
        "Darab",
        "Dibaj",
        "Doran",
        "Dorna",
        "Falsafeh",
        "Farang",
        "Farhang",
        "Gofteh",
        "Gohar",
        "Hasti",
        "Hilda",
        "IranNastaliq",
        "IRANSans",
        "IRANYekan",
        "Kahroba",
        "Kalameh",
        "Kenaar",
        "Leila",
        "Liana",
        "Mahoor",
        "Modam",
        "Morabba",
    )
    
    required_chars = PERSIAN_DIGIT_CHARS
    fonts = set()
    
    for font_path in fm.findSystemFonts():
        if not font_path.endswith((".ttf", ".TTF")):
            continue
        try:
            props = fm.FontProperties(fname=font_path)
            family = props.get_name()
            if not family or family not in allowed_prefixes:
                continue
            
            tt = TTFont(font_path)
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


def render_digit_cairo(digit, font_name, size=200):
    """
    Render a single digit using Cairo.
    
    Args:
        digit: Integer 0-9
        font_name: Name of the font to use
        size: Canvas size (default 200x200)
    
    Returns:
        np.ndarray: Grayscale image of the digit
    """
    # Create surface
    surface = cairo.ImageSurface(cairo.Format.RGB24, size, size)
    ctx = cairo.Context(surface)
    
    # White background
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    
    # Select font and size
    ctx.select_font_face(font_name, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size * 0.6)
    
    # Get character
    char = digitToChar(digit)
    
    # Measure text
    _, _, width, height, _, _ = ctx.text_extents(char)
    
    # Center text
    x = (size - width) / 2
    y = (size + height) / 2
    
    # Draw text in black
    ctx.set_source_rgb(0, 0, 0)
    ctx.move_to(x, y)
    ctx.show_text(char)
    
    # Convert to numpy array
    buf = surface.get_data()
    img = np.frombuffer(buf, np.uint8).copy()
    img = img.reshape((size, size, 4))
    
    # Convert ARGB to BGR and then to grayscale
    img_bgr = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    return gray


def apply_random_rotation(img, max_angle=15):
    """Apply random rotation to image."""
    angle = random.uniform(-max_angle, max_angle)
    h, w = img.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderValue=255)
    return rotated


def apply_random_noise(img, sigma=5):
    """Add random Gaussian noise."""
    noise = np.random.normal(0, sigma, img.shape)
    noisy = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    return noisy


def apply_random_blur(img, kernel_range=(3, 7)):
    """Apply random blur."""
    kernel = random.choice(range(kernel_range[0], kernel_range[1], 2)) * 2 + 1
    blurred = cv2.GaussianBlur(img, (kernel, kernel), 0)
    return blurred


def apply_random_brightness(img, factor_range=(0.8, 1.2)):
    """Apply random brightness adjustment."""
    factor = random.uniform(*factor_range)
    adjusted = np.clip(img.astype(float) * factor, 0, 255).astype(np.uint8)
    return adjusted


def apply_random_contrast(img, factor_range=(0.8, 1.2)):
    """Apply random contrast adjustment."""
    factor = random.uniform(*factor_range)
    adjusted = np.clip((img.astype(float) - 128) * factor + 128, 0, 255).astype(np.uint8)
    return adjusted


def resize_to_target(img, target_size=28):
    """Resize image to target size with padding."""
    # Crop to bounding box to remove font-specific and rotation padding
    # Threshold at 128 to ignore background noise
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w_box, h_box = cv2.boundingRect(coords)
        x = max(0, x - 2)
        y = max(0, y - 2)
        w_box = min(img.shape[1] - x, w_box + 4)
        h_box = min(img.shape[0] - y, h_box + 4)
        img = img[y:y+h_box, x:x+w_box]

    h, w = img.shape
    # Scale to 75% of target size (reduces empty space significantly)
    scale = min(target_size * 0.75 / h, target_size * 0.75 / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Pad with white
    padded = np.full((target_size, target_size), 255, dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return padded


def generate_farsi_digit_dataset(
    output_dir: str,
    num_samples_per_digit: int = 4372,
    target_size: int = 28,
    apply_augmentation: bool = True,
    random_seed: int = 42,
):
    """
    Generate a dataset of Farsi digits with various fonts and augmentations.
    
    Args:
        output_dir: Directory to save the dataset
        num_samples_per_digit: Number of samples to generate per digit (0-9)
        target_size: Target image size (default 28x28)
        apply_augmentation: Whether to apply random augmentations
        random_seed: Random seed for reproducibility
    """
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Find available fonts
    print("🔍 Searching for Persian fonts...")
    fonts = find_persian_fonts()
    
    if not fonts:
        print("❌ ERROR: No Persian fonts found!")
        print("   Please install: sudo apt-get install fonts-noto fonts-lateef fonts-scheherazade")
        return
    
    print(f"✅ Found {len(fonts)} Persian fonts")
    print(f"   Fonts: {', '.join(fonts[:5])}{'...' if len(fonts) > 5 else ''}")
    
    # Generate digits
    all_images = []
    all_labels = []
    
    print(f"\n📝 Generating {num_samples_per_digit} samples per digit...")
    
    for digit in range(1, 10):
        print(f"\n  Digit {digitToChar(digit)} ({digit}/9):")
        
        digit_images = []
        
        for sample_idx in tqdm(range(num_samples_per_digit), desc=f"    Digit {digit}", leave=False):
            # Random font selection
            font = random.choice(fonts)
            
            try:
                # Render digit
                img = render_digit_cairo(digit, font, size=200)
                
                # Apply augmentations
                if apply_augmentation and random.random() > 0.3:
                    if random.random() > 0.5:
                        img = apply_random_rotation(img, max_angle=20)
                    if random.random() > 0.7:
                        img = apply_random_noise(img, sigma=random.uniform(2, 8))
                    if random.random() > 0.6:
                        img = apply_random_blur(img, kernel_range=(3, 7))
                    if random.random() > 0.5:
                        img = apply_random_brightness(img, factor_range=(0.7, 1.3))
                    if random.random() > 0.5:
                        img = apply_random_contrast(img, factor_range=(0.7, 1.3))
                
                # Resize to target
                img = resize_to_target(img, target_size=target_size)
                
                # Invert to white digit on black background
                img = 255 - img
                
                digit_images.append(img)
                all_images.append(img)
                all_labels.append(digit)
                
            except Exception as e:
                print(f"      ⚠️  Error rendering: {e}")
                continue
        
        print(f"    ✅ Generated {len(digit_images)} samples")
    
    # Convert to numpy arrays
    images = np.array(all_images, dtype=np.uint8)
    labels = np.array(all_labels, dtype=np.uint8)
    
    print(f"\n📊 Dataset Summary:")
    print(f"   Total samples: {len(images)}")
    print(f"   Image shape: {images[0].shape}")
    print(f"   Classes: {np.unique(labels)}")
    
    # Save dataset
    output_npz = os.path.join(output_dir, "farsi_digits.npz")
    np.savez_compressed(output_npz, images=images, labels=labels)
    print(f"\n💾 Dataset saved to: {output_npz}")
    
    # Save sample images
    samples_dir = os.path.join(output_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    
    print(f"\n🖼️  Saving sample images...")
    for digit in range(1, 10):
        digit_mask = labels == digit
        digit_indices = np.where(digit_mask)[0]
        
        # Save first 5 samples for each digit
        for i, idx in enumerate(digit_indices[:5]):
            sample_path = os.path.join(samples_dir, f"digit_{digit}_sample_{i}.png")
            cv2.imwrite(sample_path, images[idx])
    
    print(f"   ✅ Samples saved to: {samples_dir}")
    
    return images, labels


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate Farsi digit dataset")
    parser.add_argument(
        "--output-dir",
        default="./data/farsi_digits",
        help="Output directory for the dataset",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=4372,
        help="Number of samples per digit (default: 4372)",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=28,
        help="Target image size (default: 28x28)",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable random augmentations",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    
    args = parser.parse_args()
    
    generate_farsi_digit_dataset(
        output_dir=args.output_dir,
        num_samples_per_digit=args.num_samples,
        target_size=args.target_size,
        apply_augmentation=not args.no_augmentation,
        random_seed=args.seed,
    )
