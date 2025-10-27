#!/usr/bin/env python3
"""Quick validation script to verify device detection and basic tensor move."""
import sys
import torch
from kblam.utils.device_utils import get_device, empty_cache


def main():
    device = get_device()
    print("Detected device:", device)
    try:
        x = torch.tensor([1.0, 2.0, 3.0])
        x = x.to(device)
        print("Tensor moved to device:", x.device)
        try:
            empty_cache(device)
            print("empty_cache() executed successfully.")
        except Exception as e:
            print("empty_cache() raised:", e)
    except Exception as e:
        print("Error moving tensor to device:", e)
        sys.exit(2)

    print("Basic device validation completed.")


if __name__ == '__main__':
    main()
