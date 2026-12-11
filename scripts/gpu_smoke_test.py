import torch
import spconv.pytorch as spconv
import numpy as np
import scipy
import trimesh


def main():
    print("=== YOLO-Pro3D Environment Test ===")

    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA:", torch.version.cuda)
    print("NumPy:", np.__version__)
    print("SciPy:", scipy.__version__)
    print("Trimesh:", trimesh.__version__)

    assert torch.cuda.is_available(), "CUDA unavailable"

    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(device))

    # Sparse voxel coordinates [batch, z, y, x]
    coords = torch.randint(
        0, 16, (100, 4),
        dtype=torch.int32,
        device=device,
    )
    coords[:, 0] = 0
    coords = torch.unique(coords, dim=0)

    features = torch.randn(
        coords.shape[0], 8, device=device
    )

    sparse_tensor = spconv.SparseConvTensor(
        features=features,
        indices=coords,
        spatial_shape=[16, 16, 16],
        batch_size=1,
    )

    conv = spconv.SubMConv3d(
        8, 16, kernel_size=3, padding=1
    ).to(device)

    output = conv(sparse_tensor)
    torch.cuda.synchronize()

    assert output.features.shape == (coords.shape[0], 16)

    print("Sparse convolution:", output.features.shape)
    print("=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    main()
