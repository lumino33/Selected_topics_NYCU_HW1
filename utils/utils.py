import os
import torch
import random
import zipfile
import numpy as np
import pandas as pd
import torch.nn as nn
import torchvision.transforms as transforms

from PIL import Image
from tqdm import tqdm
from termcolor import colored
from collections import Counter
from torch.utils.data import WeightedRandomSampler

def seed_everything(seed=123):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def sampler_imbalance(train_dataset):
    # Retrieve labels from the training dataset
    labels = train_dataset.labels

    # Count the frequency of each label using Counter
    counts = Counter(labels)

    # Calculate class weights: if a class does not appear, assign a weight of
    # 0.0, otherwise assign the inverse of its count.
    class_weights = {}
    for c in range(100):
        if counts[c] == 0:
            class_weights[c] = 0.0
        else:
            class_weights[c] = 1.0 / counts[c]

    # Generate a weight for each sample based on its corresponding class weight
    sample_weights = [class_weights[label] for label in labels]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float)

    # Create the WeightedRandomSampler using the computed sample weights.
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


def check_model_size(model):
    total_params = sum(p.numel() for p in model.parameters())
    # Print model size in millions using green colored text.
    print(colored(
        f"Total parameters: {total_params/1e6:.2f} M",
        color="green",
        force_color=True
    ))
    # Ensure model size does not exceed 100M parameters.
    assert total_params <= 100e6, (
        "Model size exceeds 100M parameters! Current size: " +
        f"{total_params/1e6:.2f} M"
    )


def validate(model, dataloader, device, criterion):
    model.eval()
    all_preds = []
    all_labels = []
    running_val_loss = 0.0
    running_total = 0

    # Disable gradient computation for validation.
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Validating"):
            # Move images and labels to the specified device.
            images = batch_data["img_w"].to(device)
            labels = batch_data["target"].to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            running_val_loss += loss.item() * batch_size
            running_total += batch_size

            # Obtain predictions by selecting the index with the maximum logit.
            _, preds = torch.max(outputs, 1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    # Concatenate predictions and labels from all batches.
    labels_tensor = torch.cat(all_labels, dim=0)
    predicts_tensor = torch.cat(all_preds, dim=0)

    # Calculate accuracy.
    accuracy = (
        torch.sum(predicts_tensor == labels_tensor).item() /
        len(labels_tensor)
    )
    avg_loss = running_val_loss / running_total if running_total > 0 else 0.0
    return accuracy, avg_loss


def inference(model, dataloader, device, save_dir):
    model.eval()
    predictions = []

    # Disable gradient computation during testing.
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Testing"):
            images = batch_data["img"].to(device)
            outputs = model(images)

            # Get the predicted class indices.
            _, preds = torch.max(outputs, 1)

            # Collect predictions with their corresponding image names.
            image_names = batch_data["image_name"]
            for img_name, pred in zip(image_names, preds):
                predictions.append({
                    "image_name": img_name,
                    "pred_label": int(pred)
                })

    # Save predictions to a CSV file.
    df = pd.DataFrame(predictions)
    output_csv = os.path.join(save_dir, "prediction.csv")
    df.to_csv(output_csv, index=False)
    print(f"Saved predictions to {output_csv}")

    # Create a zip archive containing the CSV file.
    exp_name = os.path.basename(os.path.normpath(save_dir))
    zip_filename = (
        f"{save_dir}/{exp_name}.zip"
    )
    with zipfile.ZipFile(
        zip_filename, 'w', zipfile.ZIP_DEFLATED
    ) as zipf:
        zipf.write(output_csv, arcname="prediction.csv")

    print(
        f"Saved zipped predictions to {zip_filename}"
    )


# Transform
def train_transform(resize_size=256, rs_type='Random_Resized_Crop', data_augmentation=True, use_randaug=False):
    transforms_list = []

    # Resize/Crop trước
    if rs_type == 'Random_Resized_Crop':
        transforms_list.append(
            transforms.RandomResizedCrop(
                size=(resize_size, resize_size),
                scale=(0.6, 1.0), ratio=(0.75, 1.3333),
                interpolation=transforms.InterpolationMode.BICUBIC
            )
        )
    elif rs_type == 'Center_Crop':
        transforms_list.extend([
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((resize_size, resize_size))
        ])
    else:
        transforms_list.extend([
            transforms.Lambda(lambda img: resize_longest_side(img, target_size=resize_size)),
            transforms.Lambda(lambda img: pad_to_square(img)),
            transforms.Resize((resize_size, resize_size))
        ])

    # Augmentation
    if data_augmentation:
        if use_randaug:
            transforms_list.append(transforms.RandAugment(num_ops=2, magnitude=9))
            transforms_list.append(transforms.RandomHorizontalFlip(p=0.5))
        else:
            transforms_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.RandomRotation(degrees=10),
            ])

    # Tensor + Normalize sau cùng
    transforms_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return transforms.Compose(transforms_list)

def val_transform(resize_size=256, rs_type='Center_Crop'):
    transforms_list = []

    if rs_type == 'Center_Crop' or rs_type == 'Random_Resized_Crop':
        transforms_list.extend([
            transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop((resize_size, resize_size))
        ])
    else:
        transforms_list.extend([
            transforms.Lambda(lambda img: resize_longest_side(img, target_size=resize_size)),
            transforms.Lambda(lambda img: pad_to_square(img)),
            transforms.Resize((resize_size, resize_size))
        ])

    transforms_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return transforms.Compose(transforms_list)

# Resize func
def resize_longest_side(img, target_size):
    """ Resize with longer edge, maintain ratio """
    print('img ', img)
    w, h = img.size
    if w > h:
        new_w, new_h = target_size, int(h * target_size / w)
    else:
        new_w, new_h = int(w * target_size / h), target_size
    return img.resize((new_w, new_h), Image.BICUBIC)

def pad_to_square(img):
    """ Padding to square shape """
    w, h = img.size
    max_side = max(w, h)
    padding_left = (max_side - w) // 2
    padding_right = max_side - w - padding_left
    padding_top = (max_side - h) // 2
    padding_bottom = max_side - h - padding_top

    return transforms.functional.pad(img, (padding_left, padding_top, padding_right, padding_bottom), fill=0)