import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class LytroDataset(Dataset):
    def __init__(self, root_dir, transform=None, use_triple_series=False):
        self.root_dir = root_dir
        self.transform = transform
        self.use_triple_series = use_triple_series
        self.image_pairs = []

        if use_triple_series:
            triple_dir = os.path.join(root_dir, "Triple Series")
            for i in range(1, 5):
                near_path = os.path.join(triple_dir, f"lytro-{i:02d}-A.jpg")
                far_path = os.path.join(triple_dir, f"lytro-{i:02d}-B.jpg")
                if os.path.exists(near_path) and os.path.exists(far_path):
                    self.image_pairs.append((near_path, far_path))
        else:
            for i in range(1, 21):
                near_path = os.path.join(root_dir, f"lytro-{i:02d}-A.jpg")
                far_path = os.path.join(root_dir, f"lytro-{i:02d}-B.jpg")
                if os.path.exists(near_path) and os.path.exists(far_path):
                    self.image_pairs.append((near_path, far_path))

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        near_path, far_path = self.image_pairs[idx]

        near = Image.open(near_path).convert("RGB")
        far = Image.open(far_path).convert("RGB")

        if self.transform:
            near = self.transform(near)
            far = self.transform(far)

        return near, far


class LytroAugmentedDataset(Dataset):
    def __init__(self, root_dir, transform=None, augmentation_factor=4):
        self.root_dir = root_dir
        self.transform = transform
        self.augmentation_factor = augmentation_factor
        self.base_pairs = []

        for i in range(1, 21):
            near_path = os.path.join(root_dir, f"lytro-{i:02d}-A.jpg")
            far_path = os.path.join(root_dir, f"lytro-{i:02d}-B.jpg")
            if os.path.exists(near_path) and os.path.exists(far_path):
                self.base_pairs.append((near_path, far_path))

        triple_dir = os.path.join(root_dir, "Triple Series")
        for i in range(1, 5):
            near_path = os.path.join(triple_dir, f"lytro-{i:02d}-A.jpg")
            far_path = os.path.join(triple_dir, f"lytro-{i:02d}-B.jpg")
            if os.path.exists(near_path) and os.path.exists(far_path):
                self.base_pairs.append((near_path, far_path))

        self.aug_transforms = [
            transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=1.0),
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                    ),
                ]
            ),
            transforms.Compose(
                [
                    transforms.RandomVerticalFlip(p=1.0),
                    transforms.RandomRotation(degrees=30),
                    transforms.ColorJitter(brightness=0.3, contrast=0.3),
                ]
            ),
            transforms.Compose(
                [
                    transforms.RandomRotation(degrees=45),
                    transforms.ColorJitter(
                        brightness=0.1, contrast=0.1, saturation=0.3
                    ),
                ]
            ),
            transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=1.0),
                    transforms.RandomVerticalFlip(p=1.0),
                    transforms.ColorJitter(hue=0.2),
                ]
            ),
        ]

    def __len__(self):
        return len(self.base_pairs) * (1 + self.augmentation_factor)

    def __getitem__(self, idx):
        base_idx = idx // (1 + self.augmentation_factor)
        aug_idx = idx % (1 + self.augmentation_factor)

        near_path, far_path = self.base_pairs[base_idx]

        near = Image.open(near_path).convert("RGB")
        far = Image.open(far_path).convert("RGB")

        if aug_idx > 0:
            aug_transform = self.aug_transforms[aug_idx - 1]
            near = aug_transform(near)
            far = aug_transform(far)

        if self.transform:
            near = self.transform(near)
            far = self.transform(far)

        return near, far


def get_transforms(img_size=224, is_training=True):
    if is_training:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )


def get_dataloader(
    root_dir, batch_size=8, img_size=224, use_augmentation=True, shuffle=True
):
    transform = get_transforms(img_size, is_training=True)

    if use_augmentation:
        dataset = LytroAugmentedDataset(root_dir, transform=transform)
    else:
        dataset = LytroDataset(root_dir, transform=transform)

    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4, pin_memory=True
    )


def get_validation_dataloader(root_dir, batch_size=8, img_size=224):
    transform = get_transforms(img_size, is_training=False)
    dataset = LytroDataset(root_dir, transform=transform, use_triple_series=True)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )
