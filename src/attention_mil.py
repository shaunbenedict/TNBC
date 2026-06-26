import argparse
import logging
import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

# Add workspace to path to allow importing src modules
sys.path.append(str(Path(__file__).resolve().parents[1]))

LOGGER = logging.getLogger("attention_mil")

class AttentionMIL(nn.Module):
    def __init__(self, input_dim: int = 1024, latent_dim: int = 256, num_classes: int = 2, gated: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.gated = gated
        self.num_classes = num_classes

        # Attention neural network
        self.attention_V = nn.Linear(self.input_dim, self.latent_dim, bias=False)
        if self.gated:
            self.attention_U = nn.Linear(self.input_dim, self.latent_dim, bias=False)
        self.attention_w = nn.Linear(self.latent_dim, 1, bias=False)

        # Classifier head
        # For num_classes = 1, it's regression or binary classification output
        # For num_classes > 1, it's multi-class cross entropy
        self.classifier = nn.Linear(self.input_dim, self.num_classes)

    def forward(self, h):
        # h shape: (num_tiles, input_dim)
        
        # Compute raw attention weights
        h_V = torch.tanh(self.attention_V(h)) # (num_tiles, latent_dim)
        if self.gated:
            h_U = torch.sigmoid(self.attention_U(h)) # (num_tiles, latent_dim)
            a = self.attention_w(h_V * h_U) # (num_tiles, 1)
        else:
            a = self.attention_w(h_V) # (num_tiles, 1)

        # Softmax over tiles
        alpha = torch.softmax(a, dim=0) # (num_tiles, 1)

        # Aggregate: Single Slide Embedding (weighted sum)
        # z shape: (1, input_dim)
        z = torch.sum(alpha * h, dim=0, keepdim=True)

        # Predict
        logits = self.classifier(z) # (1, num_classes)
        
        return logits, z, alpha

class SlideDataset(Dataset):
    def __init__(self, feature_paths: list, labels_df: pd.DataFrame, target_col: str):
        self.feature_paths = feature_paths
        self.labels_df = labels_df
        self.target_col = target_col

        # Pre-filter paths that have matching patient_id in labels_df
        self.valid_paths = []
        for path in self.feature_paths:
            patient_id = path.name.split("_")[0]
            if patient_id in self.labels_df.index:
                # Make sure label is not null
                if pd.notna(self.labels_df.loc[patient_id, self.target_col]):
                    self.valid_paths.append(path)

        LOGGER.info("Created SlideDataset: %d of %d feature files are valid with targets.", 
                    len(self.valid_paths), len(self.feature_paths))

    def __len__(self):
        return len(self.valid_paths)

    def __getitem__(self, idx):
        path = self.valid_paths[idx]
        data = torch.load(path, map_location="cpu")
        
        patient_id = data["patient_id"]
        slide_id = data["slide_id"]
        embeddings = data["embeddings"]
        tile_filenames = data["tile_filenames"]
        coords = data["coords"]

        label_val = self.labels_df.loc[patient_id, self.target_col]
        # Cast label appropriately
        label = torch.tensor(label_val, dtype=torch.long)

        return {
            "embeddings": embeddings,
            "label": label,
            "patient_id": patient_id,
            "slide_id": slide_id,
            "tile_filenames": tile_filenames,
            "coords": coords
        }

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
        description="Phase 9: Attention Multiple Instance Learning (Attention MIL) for WSI Slide Embeddings."
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path("output/features"),
        help="Directory containing extracted tile features (from Phase 8)"
    )
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        default=Path("output/cohort_extraction"),
        help="Directory containing patient molecular and clinical tables"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/models"),
        help="Directory to save trained model and results"
    )
    parser.add_argument(
        "--target-variable",
        type=str,
        default="SFRP4_mrna_class",
        choices=["SFRP4_mrna_class", "survival_status_class"],
        help="Target classification variable"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of epochs to train Attention MIL"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0005,
        help="Learning rate"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="L2 regularization weight decay"
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="Latent dimension size for attention layers"
    )
    parser.add_argument(
        "--non-gated",
        action="store_true",
        help="Use basic non-gated attention MIL instead of gated"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on"
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN") or os.environ.get("HG_TOKEN"),
        help="Hugging Face API token for gated model access"
    )
    return parser.parse_args()

def load_patient_labels(cohort_dir: Path, target_variable: str) -> pd.DataFrame:
    molecular_path = cohort_dir / "patient_molecular_table.csv"
    clinical_path = cohort_dir / "tnbc_cohort_clinical.csv"
    
    if not molecular_path.exists():
        raise FileNotFoundError(f"Molecular table not found at: {molecular_path}")
    if not clinical_path.exists():
        raise FileNotFoundError(f"Clinical table not found at: {clinical_path}")
        
    molecular_df = pd.read_csv(molecular_path)
    clinical_df = pd.read_csv(clinical_path)
    
    # Merge on patient_id
    merged = pd.merge(molecular_df[["patient_id", "SFRP4_mrna"]], clinical_df, on="patient_id", how="outer")
    merged = merged.set_index("patient_id")
    
    # Construct target classes
    if target_variable == "SFRP4_mrna_class":
        # Check median of non-null values
        sfrp4_vals = merged["SFRP4_mrna"].dropna()
        if sfrp4_vals.empty:
            # Fallback for empty mock runs
            merged["SFRP4_mrna_class"] = 0
            LOGGER.warning("All SFRP4 expression values are null. Setting all classes to 0.")
        else:
            median_val = sfrp4_vals.median()
            merged["SFRP4_mrna_class"] = (merged["SFRP4_mrna"] > median_val).astype(int)
            LOGGER.info("SFRP4 mRNA median split threshold: %.4f (High class count: %d, Low class count: %d)", 
                        median_val, int((merged["SFRP4_mrna_class"] == 1).sum()), int((merged["SFRP4_mrna_class"] == 0).sum()))
                        
    elif target_variable == "survival_status_class":
        # LIVING = 0, DECEASED = 1
        merged["survival_status_class"] = merged["survival_status"].map({"LIVING": 0, "DECEASED": 1})
        # Check distribution
        dist = merged["survival_status_class"].dropna().value_counts()
        LOGGER.info("Survival status distribution: %s", str(dist.to_dict()))
        
    return merged

def main() -> None:
    configure_logging()
    load_env_file()
    args = parse_args()
    
    # Authenticate with Hugging Face if token is provided
    if args.hf_token:
        try:
            from huggingface_hub import login
            login(token=args.hf_token)
            LOGGER.info("Successfully authenticated with Hugging Face Hub using token.")
        except Exception as e:
            LOGGER.warning("Hugging Face Hub authentication failed: %s. Proceeding...", e)
            
    LOGGER.info("Starting Phase 9: Attention Multiple Instance Learning (Attention MIL)...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load targets
    try:
        labels_df = load_patient_labels(args.cohort_dir, args.target_variable)
    except Exception as e:
        LOGGER.error("Failed to load patient labels: %s", e)
        sys.exit(1)
        
    # 2. Collect feature files
    embeddings_dir = args.features_dir / "UNI_embeddings"
    if not embeddings_dir.exists():
        LOGGER.error("Embeddings directory not found at: %s. Run Phase 8 first.", embeddings_dir)
        sys.exit(1)
        
    feature_paths = list(embeddings_dir.glob("*_embeddings.pt"))
    if not feature_paths:
        LOGGER.error("No embedding files (.pt) found in %s.", embeddings_dir)
        sys.exit(1)
        
    LOGGER.info("Found %d embedding files.", len(feature_paths))
    
    # 3. Create dataset & dataloader (batch size = 1 since slide bags have variable size)
    dataset = SlideDataset(feature_paths, labels_df, args.target_variable)
    if len(dataset) == 0:
        LOGGER.error("No slides with valid target labels found.")
        sys.exit(1)
        
    # Use standard train-test split (80% train, 20% test)
    # Ensure reproducible splits
    g = torch.Generator().manual_seed(42)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size], generator=g)
    
    LOGGER.info("Train slides: %d, Test slides: %d", len(train_dataset), len(test_dataset))
    
    # 4. Initialize model
    model = AttentionMIL(
        input_dim=1024,
        latent_dim=args.latent_dim,
        num_classes=2, # Binary classification
        gated=(not args.non_gated)
    ).to(args.device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # 5. Training Loop
    LOGGER.info("Training Attention MIL model on device: %s for %d epochs...", args.device, args.epochs)
    best_loss = float("inf")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        # Sequential processing of bags (batch size 1)
        for i in range(len(train_dataset)):
            batch = train_dataset[i]
            x = batch["embeddings"].to(args.device) # (num_tiles, 1024)
            y = batch["label"].to(args.device).unsqueeze(0) # (1)
            
            optimizer.zero_grad()
            logits, _, _ = model(x) # logits: (1, 2)
            
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += 1
            
        train_loss /= total
        train_acc = correct / total
        
        # Validation on test split
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for i in range(len(test_dataset)):
                batch = test_dataset[i]
                x = batch["embeddings"].to(args.device)
                y = batch["label"].to(args.device).unsqueeze(0)
                
                logits, _, _ = model(x)
                loss = criterion(logits, y)
                
                test_loss += loss.item()
                pred = logits.argmax(dim=1)
                test_correct += (pred == y).sum().item()
                test_total += 1
                
        test_loss /= test_total
        test_acc = test_correct / test_total
        
        LOGGER.info(f"Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                    f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
        
        # Save best model
        if test_loss < best_loss:
            best_loss = test_loss
            model_path = args.output_dir / "attention_mil.pt"
            torch.save(model.state_dict(), model_path)
            LOGGER.info("Saved new best model checkpoint to %s", model_path)

    # 6. Evaluation / Single Slide Embedding Extraction
    LOGGER.info("Extracting Slide-Level Attention Embeddings & Weights using best model...")
    # Load best checkpoint
    best_model_path = args.output_dir / "attention_mil.pt"
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    slide_embedding_rows = []
    tile_attention_rows = []
    
    # Process the entire dataset to extract aggregated slide embeddings and attention weights
    with torch.no_grad():
        for i in range(len(dataset)):
            batch = dataset[i]
            patient_id = batch["patient_id"]
            slide_id = batch["slide_id"]
            x = batch["embeddings"].to(args.device)
            tile_filenames = batch["tile_filenames"]
            coords = batch["coords"]
            
            logits, z, alpha = model(x) # z: (1, 1024), alpha: (num_tiles, 1)
            
            # Save slide level embedding vector
            z_np = z.squeeze(0).cpu().numpy()
            
            # Compute scaled attention weight: alpha_n * N
            # Average attention is 1.0. Higher is more important.
            num_tiles = len(tile_filenames)
            alpha_np = alpha.squeeze(1).cpu().numpy()
            scaled_alpha = alpha_np * num_tiles
            
            # Slide manifest row
            slide_emb_dict = {
                "patient_id": patient_id,
                "slide_id": slide_id,
                "num_tiles": num_tiles,
                "prediction": int(logits.argmax(dim=1).item())
            }
            # Add embedding components to slide CSV
            for dim_idx in range(1024):
                slide_emb_dict[f"dim_{dim_idx}"] = float(z_np[dim_idx])
            slide_embedding_rows.append(slide_emb_dict)
            
            # Record individual tile attention details
            for idx in range(num_tiles):
                tile_attention_rows.append({
                    "patient_id": patient_id,
                    "slide_id": slide_id,
                    "tile_filename": tile_filenames[idx],
                    "x": coords[idx][0],
                    "y": coords[idx][1],
                    "attention_weight": float(alpha_np[idx]),
                    "scaled_attention_weight": float(scaled_alpha[idx])
                })

    # Save outputs
    slide_emb_df = pd.DataFrame(slide_embedding_rows)
    slide_emb_path = args.features_dir / "slide_embeddings.csv"
    slide_emb_df.to_csv(slide_emb_path, index=False)
    LOGGER.info("Saved Single Slide Embeddings to: %s", slide_emb_path)
    
    tile_att_df = pd.DataFrame(tile_attention_rows)
    tile_att_path = args.features_dir / "tile_attention_weights.csv"
    tile_att_df.to_csv(tile_att_path, index=False)
    LOGGER.info("Saved Tile Attention Weights to:   %s", tile_att_path)
    
    # 7. Print Attention Report: Top attended tiles per slide
    LOGGER.info("======================================================================")
    LOGGER.info("PHASE 9 ATTENTION MIL PIPELINE COMPLETE")
    LOGGER.info("Single Slide Embeddings CSV: %s", slide_emb_path.resolve())
    LOGGER.info("Tile Attention Weights CSV:   %s", tile_att_path.resolve())
    LOGGER.info("----------------------------------------------------------------------")
    LOGGER.info("Top Attended Regions (High-Importance Tissue Tiles):")
    
    for (patient_id, slide_id), group in tile_att_df.groupby(["patient_id", "slide_id"]):
        top_tiles = group.sort_values(by="scaled_attention_weight", ascending=False).head(3)
        LOGGER.info("Slide %s (Patient %s):", slide_id, patient_id)
        for _, row in top_tiles.iterrows():
            LOGGER.info("  - Tile: %s | Coord: (%d, %d) | Scaled Attention: %.2fx", 
                        row["tile_filename"], row["x"], row["y"], row["scaled_attention_weight"])
    LOGGER.info("======================================================================")

if __name__ == "__main__":
    main()
