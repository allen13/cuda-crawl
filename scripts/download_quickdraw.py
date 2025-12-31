#!/usr/bin/env python3
"""
Download and prepare Quick, Draw! dataset for CUDA neural network training.

Downloads 10 categories of doodles from Google Cloud Storage,
processes them, and creates binary files for fast C++ loading.

Usage:
    python download_quickdraw.py [--data-dir PATH] [--samples-per-class N]
"""

import os
import sys
import struct
import urllib.request
import argparse
from pathlib import Path

# Check for numpy
try:
    import numpy as np
except ImportError:
    print("NumPy is required. Install with: pip install numpy")
    sys.exit(1)

# Dataset configuration
CATEGORIES = [
    'cat', 'dog', 'fish', 'bird', 'apple',
    'banana', 'car', 'bicycle', 'house', 'tree'
]

BASE_URL = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'

SPLITS = {
    'train': 10000,
    'val': 1000,
    'test': 1000
}


def download_category(category: str, raw_dir: Path) -> np.ndarray:
    """Download and return numpy array for a category."""
    url = f"{BASE_URL}{category}.npy"
    filepath = raw_dir / f"{category}.npy"

    if filepath.exists():
        print(f"  {category}: Using cached file")
    else:
        print(f"  {category}: Downloading from {url}...")
        try:
            urllib.request.urlretrieve(url, filepath)
        except Exception as e:
            print(f"    Error downloading {category}: {e}")
            raise

    data = np.load(filepath)
    print(f"  {category}: Loaded {len(data)} samples")
    return data


def create_binary_dataset(split: str, data: dict, output_dir: Path,
                          samples_per_class: int):
    """Create binary file for a split."""
    output_path = output_dir / split / 'data.bin'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect samples
    all_images = []
    all_labels = []

    for label, category in enumerate(CATEGORIES):
        images = data[category]
        n = min(samples_per_class, len(images))

        if n < samples_per_class:
            print(f"  Warning: {category} has only {n} samples for {split}")

        all_images.append(images[:n])
        all_labels.extend([label] * n)

    images = np.vstack(all_images).astype(np.uint8)
    labels = np.array(all_labels, dtype=np.uint8)

    # Shuffle
    perm = np.random.permutation(len(labels))
    images = images[perm]
    labels = labels[perm]

    # Write binary file
    # Header: magic (4) + version (4) + num_samples (4) + image_size (4)
    # Data: [label (1) + pixels (784)] * num_samples

    with open(output_path, 'wb') as f:
        # Header
        f.write(b'DRAW')  # Magic number
        f.write(struct.pack('<I', 1))  # Version
        f.write(struct.pack('<I', len(labels)))  # Num samples
        f.write(struct.pack('<I', 784))  # Image size

        # Data
        for label, image in zip(labels, images):
            f.write(struct.pack('B', label))
            f.write(image.tobytes())

    file_size = output_path.stat().st_size / (1024 * 1024)
    print(f"  Created {output_path}: {len(labels)} samples ({file_size:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description='Download and prepare Quick, Draw! dataset'
    )
    parser.add_argument(
        '--data-dir', type=str, default='data/quickdraw',
        help='Directory to store dataset (default: data/quickdraw)'
    )
    parser.add_argument(
        '--samples-per-class', type=int, default=12000,
        help='Total samples per class to download (default: 12000 = 10k train + 1k val + 1k test)'
    )
    args = parser.parse_args()

    # Setup paths
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    data_dir = project_dir / args.data_dir
    raw_dir = data_dir / 'raw'

    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Quick, Draw! Dataset Downloader")
    print("=" * 60)
    print(f"Categories: {', '.join(CATEGORIES)}")
    print(f"Data directory: {data_dir}")
    print()

    # Set random seed for reproducibility
    np.random.seed(42)

    # Download all categories
    print("Downloading categories...")
    raw_data = {}
    for cat in CATEGORIES:
        try:
            raw_data[cat] = download_category(cat, raw_dir)
        except Exception as e:
            print(f"Failed to download {cat}: {e}")
            return 1

    print()

    # Shuffle within each category
    print("Shuffling data...")
    for cat in CATEGORIES:
        perm = np.random.permutation(len(raw_data[cat]))
        raw_data[cat] = raw_data[cat][perm]

    # Create splits
    # train: first 10000, val: 10000-11000, test: 11000-12000
    print("\nCreating dataset splits...")

    # Compute offsets for each split
    train_end = SPLITS['train']
    val_end = train_end + SPLITS['val']
    test_end = val_end + SPLITS['test']

    train_data = {cat: raw_data[cat][:train_end] for cat in CATEGORIES}
    val_data = {cat: raw_data[cat][train_end:val_end] for cat in CATEGORIES}
    test_data = {cat: raw_data[cat][val_end:test_end] for cat in CATEGORIES}

    print("\nTrain split:")
    create_binary_dataset('train', train_data, data_dir, SPLITS['train'])

    print("\nValidation split:")
    create_binary_dataset('val', val_data, data_dir, SPLITS['val'])

    print("\nTest split:")
    create_binary_dataset('test', test_data, data_dir, SPLITS['test'])

    # Summary
    print()
    print("=" * 60)
    print("Dataset prepared successfully!")
    print("=" * 60)
    print(f"\nFiles created:")
    print(f"  - {data_dir}/train/data.bin (100,000 samples)")
    print(f"  - {data_dir}/val/data.bin   (10,000 samples)")
    print(f"  - {data_dir}/test/data.bin  (10,000 samples)")
    print()
    print("Class labels:")
    for i, cat in enumerate(CATEGORIES):
        print(f"  {i}: {cat}")
    print()
    print("You can now run the training with:")
    print("  .\\build\\bin\\train_doodles.exe")
    print()

    return 0


if __name__ == '__main__':
    sys.exit(main())
