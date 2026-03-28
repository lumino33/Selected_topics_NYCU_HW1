import os
import timm
import torch
import argparse
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from termcolor import colored
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ExponentialLR
from torch.nn import TransformerEncoder, TransformerEncoderLayer

from utils.utils import *
from utils.dataloader import ImageDataset, TestImageDataset

seed_everything(seed=42)
torch.backends.cudnn.benchmark = True


def main():
    """Main function to train, validate, and test the classification model."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Classification")
    # Data parameters
    parser.add_argument(
        "--train_dir", type=str, default="data/train",
        help="Path to the training directory"
    )
    parser.add_argument(
        "--test_dir", type=str, default="data/test",
        help="Path to the test directory"
    )
    parser.add_argument(
        "--val_dir", type=str, default="data/val",
        help="Path to the validation directory"
    )
    # Model parameters
    parser.add_argument(
        "--model", type=str,
        default="timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k_288",
        # "timm/resnet101.a1_in1k", #"timm/resnet50.a1_in1k",
        # Check list_timm_model.ipynb to see all available resnet-based models
        help="Model name from timm"
    )
    parser.add_argument(
        "--drop_path_rate", type=float, default=0.0,
        help="Stochastic Depth (DropPath) rate for timm backbone"
    )
    parser.add_argument(
        "--head", type=str,
        default="Transformer",
        help="HEAD selection",
        choices=['1_FC', '2_FC', 'Transformer']
    )

    # Resize selection
    parser.add_argument(
        "--rs", type=str,
        default="Random_Resized_Crop",
        help="Resize selection",
        choices=['Random_Resized_Crop', 'Center_Crop', 'Padding']
    )
    parser.add_argument(
        "--input_size", type=int, default=None,
        help="Input image size. If None, auto-detect from model pretrained/default cfg"
    )

    # Data augmentation
    parser.add_argument(
        "--aug", action="store_true",
        help="Enable data augmentation"
    )
    parser.add_argument(
        "--use_randaug", action="store_true",
        help="Enable data augmentation"
    )
    parser.add_argument(
        "--use_mixup", action="store_true",
        help="Enable MixUp"
    )
    parser.add_argument(
        "--mixup_alpha", type=float, default=0.2,
        help="MixUp alpha"
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="Enable automatic mixed precision training"
    )
    parser.add_argument(
        "--use_pseudo", action="store_true",
        help="Use pseudo-labeled test dataset in training"
    )

    # Training parameters
    parser.add_argument(
        "--bs", type=int, default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=0.0001,
        help="Learning rate"
    )
    parser.add_argument(
        "--optimizer", type=str, default="Adam",
        choices=["Adam", "AdamW"],
        help="Optimizer type"
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--early_stopping", type=int, default=5,
        help="Stop training if val accuracy does not improve for N epochs"
    )
    # Save directory parameters
    parser.add_argument(
        "--save_dir", type=str, default="new_exp/seresnexta_transformer_resume",
        help="Directory to save checkpoints and logs"
    )
    # Multi-GPUs training
    parser.add_argument(
        "--gpu_ids", type=str, default="0",
        help='GPU ids, e.g.: "0" or "0,1,2"'
    )

    args = parser.parse_args()

    # Set device for training
    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip() != ""]
    if torch.cuda.is_available() and len(gpu_ids) > 0:
        device = torch.device(f"cuda:{gpu_ids[0]}")
    else:
        device = torch.device("cpu")
    use_amp = args.amp and device.type == "cuda"

    print(colored(
        f"Loading model: {args.model}",
        color="red", force_color=True
    ))
    print(colored(
        f"Using device: {device}, gpu_ids={gpu_ids if device.type=='cuda' else 'CPU'}",
        color="yellow", force_color=True
    ))
    print(colored(f"AMP enabled: {use_amp}", color="yellow", force_color=True))

    # Prepare save directory and logging
    save_dir = f"{args.save_dir}"
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pth")

    # Initialize logger
    writer = SummaryWriter(log_dir=save_dir)

    # Load backbone and HEAD
    if args.head == '1_FC':
        model = timm.create_model(args.model,
                                pretrained=True,
                                num_classes=100,
                                drop_path_rate=args.drop_path_rate
                            )
    elif args.head =='2_FC':
        model = timm.create_model(args.model, pretrained=True, drop_path_rate=args.drop_path_rate)
        model.fc = nn.Sequential(
                nn.Linear(model.fc.in_features, 2048),
                nn.BatchNorm1d(2048),
                nn.LeakyReLU(0.1),
                nn.Dropout(0.4),
                nn.Linear(2048, 100)
                )
    else:
        model = timm.create_model(args.model, pretrained=True, drop_path_rate=args.drop_path_rate)
        encoder_layer = TransformerEncoderLayer(
            d_model=model.fc.in_features//2,
            nhead=4,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True
            )
        transformer = TransformerEncoder(encoder_layer, num_layers=1)
        model.fc = nn.Sequential(
            nn.Linear(model.fc.in_features, model.fc.in_features // 2),
            nn.LeakyReLU(0.1),
            transformer,
            nn.Linear(model.fc.in_features // 2, 100)
            )

    # Check model size, get input_size, and move to device
    check_model_size(model)
    if args.input_size is None:
        cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", {})
        input_size = cfg.get("input_size", (3, 224, 224))[1]
    else:
        input_size = args.input_size
    print(colored(
        f"Input size: {input_size}",
        color="yellow", force_color=True
    ))
    model.to(device)
    # Multi-GPU with DataParallel
    if device.type == "cuda" and len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)
        print(colored(f"DataParallel enabled on GPUs: {gpu_ids}", color="green", force_color=True))
    model.train()

    # Load datasets
    print(colored(
        f"Loading datasets from {args.train_dir}, {args.val_dir}, "
        f"{args.test_dir}",
        color="blue", force_color=True
    ))

    train_dataset = ImageDataset(
        args.train_dir,
        transform_w=train_transform(resize_size=input_size,
                                    rs_type=args.rs,
                                    data_augmentation=args.aug,
                                    use_randaug=args.use_randaug),
        use_pseudo = args.use_pseudo
    )
    val_dataset = ImageDataset(
        args.val_dir,
        transform_w=val_transform(resize_size=input_size,
                                  rs_type=args.rs)
    )
    test_dataset = TestImageDataset(
        args.test_dir,
        transform=val_transform(resize_size=input_size,
                                rs_type=args.rs)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.bs,
        sampler=sampler_imbalance(train_dataset),
        num_workers=4, drop_last=True, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.bs,
        shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.bs,
        shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True
    )

    # Loss functions and optimizer
    if args.use_mixup:
        train_criterion = SoftTargetCrossEntropy().to(device)
        mixup_fn = Mixup(
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=0.0,
            prob=1.0,
            switch_prob=0.0,
            mode="batch",
            num_classes=100
        )
        print(colored(f"Using MixUp: alpha={args.mixup_alpha}", color="cyan", force_color=True))
    else:
        train_criterion = nn.CrossEntropyLoss().to(device)
        mixup_fn = None
    # Validation should always use hard labels (no MixUp)
    val_criterion = nn.CrossEntropyLoss().to(device)
    if args.optimizer == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        print(colored("Using optimizer: AdamW (weight_decay=1e-4)", color="cyan", force_color=True))
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        print(colored("Using optimizer: Adam", color="cyan", force_color=True))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    scheduler = ExponentialLR(optimizer, gamma=0.9)


    best_valid_acc = float("-inf")
    no_improve_count = 0
    # Training loop
    for epoch in tqdm(range(args.epochs), desc="Training epochs"):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        for _, batch_train in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epochs {epoch}"):
            # Move training data to device
            train_w = batch_train["img_w"].to(device, non_blocking=True)
            hard_labels = batch_train["target"].to(device, non_blocking=True)
            labels_for_loss = hard_labels
            if mixup_fn is not None:
                train_w, labels_for_loss = mixup_fn(train_w, hard_labels)

            # Forward pass (AMP)x
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(train_w)
                loss = train_criterion(outputs, labels_for_loss)
            batch_size = hard_labels.size(0)
            running_loss += loss.item() * batch_size

            # Update training accuracy statistics
            _, preds = torch.max(outputs, 1)
            running_correct += (preds == hard_labels).sum().item()
            running_total += batch_size

            # Backward pass and optimizer step
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        train_acc = running_correct / running_total if running_total > 0 else 0.0
        avg_train_loss = running_loss / running_total if running_total > 0 else 0.0
        writer.add_scalar('Loss/train_epoch', avg_train_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)

        # Step the learning rate scheduler at the end of the epoch
        scheduler.step()

        # Validation phase
        print(f"Validating at epoch {epoch}")
        val_acc, val_loss = validate(model, val_loader, device, val_criterion)
        print(
            f"Epoch {epoch} | "
            f"Train Loss = {avg_train_loss:.6f} | Val Loss = {val_loss:.6f} | "
            f"Train Acc = {train_acc * 100:.3f}% | Val Acc = {val_acc * 100:.3f}%"
        )
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)


        # Save model if val_acc improves, otherwise increase patience counter
        if val_acc > best_valid_acc:
            best_valid_acc = val_acc
            no_improve_count = 0
            if isinstance(model, nn.DataParallel):
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()
            torch.save(state_dict, best_model_path)
            print(f"Saved best model with val accuracy: {best_valid_acc:.5f}")
        else:
            no_improve_count += 1
            print(
                f"No val_acc improvement for {no_improve_count}/{args.early_stopping} epoch(s)."
            )

        # Log best validation accuracy
        log_str = (
            "=====================================\n"
            f"Best Validation Accuracy: {best_valid_acc * 100:.3f}%\n"
            "====================================="
        )
        print(colored(log_str, color="red", force_color=True))

        if no_improve_count >= args.early_stopping:
            print(
                colored(
                    f"Early stopping triggered at epoch {epoch} (patience={args.early_stopping}).",
                    color="yellow", force_color=True
                )
            )
            break

    print("Testing best model...")
    state_dict = torch.load(best_model_path, map_location=device)
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)
    model.eval()
    inference(model, test_loader, device, save_dir)
    writer.close()

if __name__ == "__main__":
    main()
