import argparse
import logging
import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# Add workspace to path to allow importing src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))

LOGGER = logging.getLogger("uni_feature_extraction")

class TileDataset(Dataset):
    def __init__(self, tile_paths: list, transform=None):
        self.tile_paths = tile_paths
        self.transform = transform

    def __len__(self):
        return len(self.tile_paths)

    def __getitem__(self, idx):
        path = self.tile_paths[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            LOGGER.error("Failed to load image %s: %s", path, e)
            # Create a blank image as a fallback to avoid crashing the loader
            img = Image.new("RGB", (224, 224), (255, 255, 255))
            
        if self.transform:
            img = self.transform(img)
        return img, str(Path(path).name)

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def load_env_file(env_path: Path = None) -> None:
    if env_path is None:
        # Resolve relative to the project root (which is parent of src directory)
        env_path = Path(__file__).resolve().parents[1] / ".env"
    
    if env_path.exists():
        try:
            with open(env_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip().strip('"').strip("'")
                        if key:
                            os.environ[key] = val
                            # Map HG_TOKEN to HF_TOKEN for libraries expecting HF_TOKEN
                            if key == "HG_TOKEN" and "HF_TOKEN" not in os.environ:
                                os.environ["HF_TOKEN"] = val
                            elif key == "HF_TOKEN" and "HG_TOKEN" not in os.environ:
                                os.environ["HG_TOKEN"] = val
                            LOGGER.info("Loaded environment variable %s", key)
        except Exception as e:
            LOGGER.warning("Failed to load .env file: %s", e)
    else:
        LOGGER.warning(".env file not found at: %s", env_path)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 8: UNI Feature Extraction from WSI patches."
    )
    parser.add_argument(
        "--patches-dir",
        type=Path,
        default=Path("output/patches_512"),
        help="Directory containing patches and tile_manifest.csv"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/features"),
        help="Directory to save extracted features"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="hf-hub:MahmoodLab/UNI",
        help="Primary model name for timm"
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default="vit_large_patch16_224",
        help="Fallback model name for timm if UNI is unavailable"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for feature extraction"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of workers for DataLoader"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run extraction on"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate mock/random 1024-dimensional embeddings for testing"
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN") or os.environ.get("HG_TOKEN"),
        help="Hugging Face API token for gated model access"
    )
    return parser.parse_args()

def load_extraction_model(model_name: str, fallback_name: str, device: str, hf_token: str = None):
    import timm
    import torchvision.transforms as T
    
    if hf_token:
        try:
            from huggingface_hub import login
            login(token=hf_token)
            LOGGER.info("Successfully authenticated with Hugging Face Hub using token.")
        except Exception as e:
            LOGGER.warning("Hugging Face Hub authentication failed: %s. Proceeding...", e)

    model = None
    transform = None
    chosen_name = model_name

    # 1. Attempt to load the primary UNI model
    try:
        LOGGER.info("Attempting to load primary model: %s", model_name)
        model = timm.create_model(model_name, pretrained=True, num_classes=0, init_values=1e-5, dynamic_img_size=True)
        cfg = timm.data.resolve_data_config(model.pretrained_cfg)
        transform = timm.data.create_transform(**cfg, is_training=False)
        LOGGER.info("Successfully loaded primary model: %s", model_name)
    except Exception as e:
        LOGGER.warning("Failed to load primary model %s: %s", model_name, e)
        model = None

    # 2. Attempt fallback model
    if model is None:
        try:
            chosen_name = fallback_name
            LOGGER.info("Attempting to load fallback model: %s", fallback_name)
            model = timm.create_model(fallback_name, pretrained=True, num_classes=0)
            cfg = timm.data.resolve_data_config(model.pretrained_cfg)
            transform = timm.data.create_transform(**cfg, is_training=False)
            LOGGER.info("Successfully loaded fallback model: %s", fallback_name)
        except Exception as e:
            LOGGER.warning("Failed to load fallback model %s: %s", fallback_name, e)
            model = None

    # 3. Attempt ResNet50 projection fallback
    if model is None:
        try:
            import torchvision.models as tv_models
            LOGGER.info("Attempting to load torchvision ResNet50 as final fallback...")
            chosen_name = "resnet50_projected"
            
            class ResNetProjected(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    weights = tv_models.ResNet50_Weights.DEFAULT
                    self.base = tv_models.resnet50(weights=weights)
                    self.features = torch.nn.Sequential(*list(self.base.children())[:-1])
                    # Projection matrix to project 2048 to 1024-dimensional features
                    self.projection = torch.nn.Linear(2048, 1024)
                    # Initialize projection with identity-like structure or frozen random values
                    torch.nn.init.orthogonal_(self.projection.weight)
                    self.projection.bias.data.fill_(0.0)
                    
                    # Freeze all parameters
                    for p in self.parameters():
                        p.requires_grad = False

                def forward(self, x):
                    x = self.features(x)
                    x = torch.flatten(x, 1)
                    x = self.projection(x)
                    return x

            model = ResNetProjected()
            # ResNet standard transform
            transform = tv_models.ResNet50_Weights.DEFAULT.transforms()
            LOGGER.info("Successfully loaded ResNet50 projection fallback.")
        except Exception as e:
            LOGGER.error("All embedding models failed to load: %s", e)
            raise RuntimeError("Could not initialize any feature extraction model.") from e

    model = model.to(device)
    model.eval()
    return model, transform, chosen_name

def main() -> None:
    configure_logging()
    load_env_file()
    args = parse_args()
    
    LOGGER.info("Starting Phase 8: UNI Feature Extraction...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    tile_manifest_path = args.patches_dir / "tile_manifest.csv"
    if not tile_manifest_path.exists():
        LOGGER.error("Tile manifest not found at: %s. Run Phase 4-7 first.", tile_manifest_path)
        sys.exit(1)
        
    tile_manifest = pd.read_csv(tile_manifest_path)
    if tile_manifest.empty:
        LOGGER.error("Tile manifest is empty. No tiles to process.")
        sys.exit(1)
        
    LOGGER.info("Loaded tile manifest with %d tiles.", len(tile_manifest))
    
    # Setup directories
    embeddings_dir = args.output_dir / "UNI_embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    
    # Group tiles by patient and slide
    slide_groups = tile_manifest.groupby(["patient_id", "slide_id"])
    
    model = None
    transform = None
    model_details = "mock"
    
    if not args.mock:
        try:
            model, transform, model_details = load_extraction_model(
                args.model_name,
                args.fallback_model,
                args.device,
                args.hf_token
            )
        except Exception as e:
            LOGGER.error("Failed to load model: %s. If you don't have internet access or HF credentials, try running with --mock.", e)
            sys.exit(1)
            
    LOGGER.info("Using feature extraction backend: %s on device: %s", model_details, args.device)
    
    feature_manifest_rows = []
    
    # Process each slide group
    for (patient_id, slide_id), group in tqdm(slide_groups, desc="Extracting slide features"):
        LOGGER.info("Processing slide %s for patient %s (%d tiles)...", slide_id, patient_id, len(group))
        
        # Collect tile file paths and metadata in correct order
        tile_paths = []
        tile_filenames = []
        coords = []
        
        for _, row in group.iterrows():
            tile_filename = row["tile_filename"]
            tile_path = args.patches_dir / patient_id / tile_filename
            if tile_path.exists():
                tile_paths.append(tile_path)
                tile_filenames.append(tile_filename)
                coords.append((int(row["x"]), int(row["y"])))
            else:
                LOGGER.warning("Tile file %s not found. Skipping tile.", tile_path)
                
        if not tile_paths:
            LOGGER.warning("No tile files found for slide %s. Skipping.", slide_id)
            continue
            
        embeddings_out_path = embeddings_dir / f"{patient_id}_{slide_id}_embeddings.pt"
        
        if args.mock:
            # Generate mock features
            num_tiles = len(tile_paths)
            np.random.seed(42 + hash(slide_id) % 10000)
            embeddings_np = np.random.normal(0.0, 1.0, (num_tiles, 1024)).astype(np.float32)
            # L2 normalize mock features as ViTs typically output normalized or bounded scale features
            norms = np.linalg.norm(embeddings_np, axis=1, keepdims=True)
            embeddings_np = embeddings_np / np.maximum(norms, 1e-8)
            
            embeddings_tensor = torch.tensor(embeddings_np)
            feature_status = "Mock Generated"
        else:
            # Run model extraction
            dataset = TileDataset(tile_paths, transform)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(args.device != "cpu")
            )
            
            all_embs = []
            with torch.no_grad():
                for imgs, _ in loader:
                    imgs = imgs.to(args.device)
                    feats = model(imgs)
                    # Flatten spatial dimension if needed (e.g. if pooling not done)
                    feats = feats.view(feats.size(0), -1)
                    # Check dimension
                    if feats.size(1) != 1024:
                        LOGGER.warning("Feature dimension is %d, expected 1024. Projecting/padding...", feats.size(1))
                        if feats.size(1) > 1024:
                            feats = feats[:, :1024]
                        else:
                            padded = torch.zeros(feats.size(0), 1024, device=feats.device)
                            padded[:, :feats.size(1)] = feats
                            feats = padded
                    all_embs.append(feats.cpu())
                    
            embeddings_tensor = torch.cat(all_embs, dim=0)
            feature_status = f"Extracted via {model_details}"
            
        # Save as standard PyTorch dictionary artifact
        save_dict = {
            "patient_id": patient_id,
            "slide_id": slide_id,
            "embeddings": embeddings_tensor,
            "tile_filenames": tile_filenames,
            "coords": coords,
            "feature_dim": 1024,
            "extraction_backend": model_details
        }
        
        torch.save(save_dict, embeddings_out_path)
        LOGGER.info("Saved embeddings to: %s", embeddings_out_path)
        
        feature_manifest_rows.append({
            "patient_id": patient_id,
            "slide_id": slide_id,
            "num_tiles": len(tile_paths),
            "feature_path": str(embeddings_out_path.relative_to(args.output_dir.parent.parent)),
            "extraction_status": feature_status
        })

    # Save feature manifest
    feature_manifest_df = pd.DataFrame(feature_manifest_rows)
    feature_manifest_path = args.output_dir / "feature_manifest.csv"
    feature_manifest_df.to_csv(feature_manifest_path, index=False)
    
    LOGGER.info("======================================================================")
    LOGGER.info("PHASE 8 FEATURE EXTRACTION COMPLETE")
    LOGGER.info("Feature Manifest Location: %s", feature_manifest_path.resolve())
    LOGGER.info("Total Slides Processed:    %d", len(feature_manifest_df))
    LOGGER.info("======================================================================")

if __name__ == "__main__":
    main()
