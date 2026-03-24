from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import entropy as scipy_entropy
from scipy.stats import spearmanr
from skimage.color import rgb2gray, rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import shannon_entropy
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


LOGGER = logging.getLogger("tnbc_pipeline")
TCGA_PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")
XY_RE = re.compile(r"_x(?P<x>\d+)_y(?P<y>\d+)")


@dataclass
class TileRecord:
	path: Path
	patient_id: str
	x: float
	y: float


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="TNBC WSI pipeline: tiles -> embeddings -> TME features -> sFRP4 correlation"
	)
	parser.add_argument("--patches-root", type=Path, default=Path("output/patches_2000"))
	parser.add_argument("--mrna-csv", type=Path, default=Path("data/data_mrna_seq_v2_rsem.csv"))
	parser.add_argument("--output-dir", type=Path, default=Path("output/results"))
	parser.add_argument(
		"--embedding-backend",
		choices=["uni", "resnet50", "ctranspath"],
		default="uni",
		help="Primary embedding model. Falls back to ResNet50 on load failure.",
	)
	parser.add_argument(
		"--ctranspath-model-name",
		type=str,
		default="hf-hub:MahmoodLab/ctranspath",
		help="timm model identifier for CTransPath fallback.",
	)
	parser.add_argument(
		"--device",
		type=str,
		default="cuda",
		help="Torch device. Uses CPU if unavailable.",
	)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--num-workers", type=int, default=2)
	parser.add_argument(
		"--max-tiles-per-patient",
		type=int,
		default=500,
		help="Random cap to keep runtime manageable on large slides.",
	)
	parser.add_argument(
		"--cluster-tiles",
		action="store_true",
		help="If enabled, run KMeans per patient and compute cluster-based features.",
	)
	parser.add_argument("--n-clusters", type=int, default=10)
	parser.add_argument(
		"--pooling",
		choices=["mean", "attention"],
		default="mean",
		help="Patient-level embedding pooling strategy.",
	)
	parser.add_argument(
		"--segmentation-mode",
		choices=["proxy", "unet"],
		default="proxy",
		help="Tumor/stroma segmentation mode. 'unet' requires a local checkpoint.",
	)
	parser.add_argument(
		"--unet-checkpoint",
		type=Path,
		default=None,
		help="Local checkpoint path for a binary U-Net tumor/stroma model.",
	)
	parser.add_argument(
		"--tile-glob",
		type=str,
		default="**/*",
		help="Glob under patches-root used to discover tiles.",
	)
	parser.add_argument("--seed", type=int, default=42)
	return parser.parse_args()


def configure_logging() -> None:
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s | %(levelname)s | %(message)s",
	)


def normalize_patient_id(text: str) -> Optional[str]:
	match = TCGA_PATIENT_RE.search(text)
	return match.group(0) if match else None


def parse_xy_from_tile_name(path: Path) -> Tuple[float, float]:
	match = XY_RE.search(path.stem)
	if not match:
		return float("nan"), float("nan")
	return float(match.group("x")), float(match.group("y"))


def discover_tiles(patches_root: Path, tile_glob: str) -> List[TileRecord]:
	valid_suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
	all_candidates = [p for p in patches_root.glob(tile_glob) if p.is_file()]
	tile_paths = [p for p in all_candidates if p.suffix.lower() in valid_suffixes]

	records: List[TileRecord] = []
	for path in tile_paths:
		patient_id = None
		for part in path.parts:
			patient_id = normalize_patient_id(part)
			if patient_id:
				break
		if patient_id is None:
			patient_id = normalize_patient_id(path.name)
		if patient_id is None:
			patient_id = "UNKNOWN"

		x, y = parse_xy_from_tile_name(path)
		records.append(TileRecord(path=path, patient_id=patient_id, x=x, y=y))

	LOGGER.info("Discovered %d tiles across %d patients", len(records), len({r.patient_id for r in records}))
	return records


def sample_tiles_per_patient(records: List[TileRecord], max_tiles: int, seed: int) -> List[TileRecord]:
	if max_tiles <= 0:
		return records

	rng = np.random.default_rng(seed)
	grouped: Dict[str, List[TileRecord]] = {}
	for record in records:
		grouped.setdefault(record.patient_id, []).append(record)

	sampled: List[TileRecord] = []
	for patient_id, patient_records in grouped.items():
		if len(patient_records) <= max_tiles:
			sampled.extend(patient_records)
			continue
		idx = rng.choice(len(patient_records), size=max_tiles, replace=False)
		sampled.extend([patient_records[i] for i in idx])
		LOGGER.info("Patient %s: sampled %d/%d tiles", patient_id, max_tiles, len(patient_records))

	return sampled


def _ensure_2048(features: np.ndarray, target_dim: int = 2048) -> np.ndarray:
	if features.shape[1] == target_dim:
		return features
	if features.shape[1] > target_dim:
		return features[:, :target_dim]
	out = np.zeros((features.shape[0], target_dim), dtype=np.float32)
	out[:, : features.shape[1]] = features.astype(np.float32)
	return out


def extract_embeddings(
	tile_paths: Sequence[Path],
	backend: str,
	ctranspath_model_name: str,
	batch_size: int,
	num_workers: int,
	device: str,
) -> np.ndarray:
	import torch
	from torch.utils.data import DataLoader, Dataset

	try:
		import timm
	except Exception as exc:
		raise RuntimeError("timm is required for embedding extraction.") from exc

	import torchvision.models as tv_models
	class TileDataset(Dataset):
		def __init__(self, paths: Sequence[Path], tfm):
			self.paths = list(paths)
			self.tfm = tfm

		def __len__(self) -> int:
			return len(self.paths)

		def __getitem__(self, idx: int):
			img = Image.open(self.paths[idx]).convert("RGB")
			return self.tfm(img)

	if not torch.cuda.is_available() and device.startswith("cuda"):
		device = "cpu"

	model = None
	transform = None
	chosen_backend = backend

	if backend == "uni":
		try:
			model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True, num_classes=0)
			cfg = timm.data.resolve_data_config(model.pretrained_cfg)
			transform = timm.data.create_transform(**cfg, is_training=False)
			LOGGER.info("Using UNI embeddings")
		except Exception as exc:
			LOGGER.warning("UNI load failed (%s). Falling back to ResNet50.", exc)
			chosen_backend = "resnet50"

	if chosen_backend == "ctranspath" and model is None:
		try:
			model = timm.create_model(ctranspath_model_name, pretrained=True, num_classes=0)
			cfg = timm.data.resolve_data_config(model.pretrained_cfg)
			transform = timm.data.create_transform(**cfg, is_training=False)
			LOGGER.info("Using CTransPath embeddings")
		except Exception as exc:
			LOGGER.warning("CTransPath load failed (%s). Falling back to ResNet50.", exc)
			chosen_backend = "resnet50"

	if chosen_backend == "resnet50" and model is None:
		weights = tv_models.ResNet50_Weights.DEFAULT
		net = tv_models.resnet50(weights=weights)
		model = torch.nn.Sequential(*list(net.children())[:-1])
		transform = weights.transforms()
		LOGGER.info("Using ResNet50 embeddings")

	if model is None or transform is None:
		raise RuntimeError("Failed to initialize any embedding backend.")

	model = model.to(device)
	model.eval()

	dataset = TileDataset(tile_paths, transform)
	loader = DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=(device != "cpu"),
	)

	outputs: List[np.ndarray] = []
	with torch.no_grad():
		for batch in loader:
			batch = batch.to(device)
			emb = model(batch)
			emb = emb.reshape(emb.shape[0], -1)
			outputs.append(emb.cpu().numpy().astype(np.float32))

	features = np.concatenate(outputs, axis=0)
	return _ensure_2048(features)


def segment_tumor_stroma_proxy(tile_rgb: np.ndarray) -> Tuple[float, float]:
	gray = rgb2gray(tile_rgb)
	try:
		thresh = threshold_otsu(gray)
	except ValueError:
		thresh = 0.95
	tissue_mask = gray < thresh
	if tissue_mask.sum() == 0:
		return 0.0, 0.0

	hed = rgb2hed(tile_rgb)
	eosin = hed[:, :, 1]
	eosin_tissue = eosin[tissue_mask]
	if eosin_tissue.size == 0:
		return 0.0, float(tissue_mask.sum())

	cut = np.percentile(eosin_tissue, 55)
	tumor_mask = tissue_mask & (eosin >= cut)
	stroma_mask = tissue_mask & (~tumor_mask)
	return float(tumor_mask.sum()), float(stroma_mask.sum())


def segment_tumor_stroma_unet(tile_rgb: np.ndarray, checkpoint_path: Optional[Path]) -> Tuple[float, float]:
	if checkpoint_path is None or not checkpoint_path.exists():
		raise ValueError("U-Net segmentation mode requires --unet-checkpoint pointing to a valid file.")
	# Placeholder for user-provided, domain-specific U-Net weights.
	return segment_tumor_stroma_proxy(tile_rgb)


def pixel_entropy(tile_rgb: np.ndarray) -> float:
	return float(shannon_entropy(tile_rgb))


def feature_entropy_from_labels(labels: np.ndarray) -> float:
	if labels.size == 0:
		return float("nan")
	counts = np.bincount(labels)
	probs = counts[counts > 0] / counts.sum()
	return float(scipy_entropy(probs, base=2))


def heterogeneity(features: np.ndarray) -> float:
	if features.size == 0:
		return float("nan")
	return float(np.var(features, axis=0).mean())


def attention_pool(features: np.ndarray) -> np.ndarray:
	if features.shape[0] == 1:
		return features[0]
	centered = features - features.mean(axis=0, keepdims=True)
	_, _, vt = np.linalg.svd(centered, full_matrices=False)
	direction = vt[0]
	scores = centered @ direction
	scores = scores - scores.max()
	weights = np.exp(scores)
	weights = weights / (weights.sum() + 1e-12)
	return (features * weights[:, None]).sum(axis=0)


def build_spatial_graph_metrics(
	coords: np.ndarray,
	labels: Optional[np.ndarray],
	k_neighbors: int = 8,
) -> Tuple[float, float]:
	if coords.shape[0] < 3:
		return float("nan"), float("nan")

	k = min(k_neighbors, coords.shape[0] - 1)
	nbrs = NearestNeighbors(n_neighbors=k + 1)
	nbrs.fit(coords)
	_, indices = nbrs.kneighbors(coords)

	graph = nx.Graph()
	graph.add_nodes_from(range(coords.shape[0]))
	for i in range(coords.shape[0]):
		for j in indices[i][1:]:
			graph.add_edge(i, int(j))

	clustering_coeff = float(nx.average_clustering(graph)) if graph.number_of_edges() else 0.0

	if labels is None:
		return clustering_coeff, float("nan")

	local_entropies: List[float] = []
	for node in graph.nodes:
		neigh = list(graph.neighbors(node))
		if not neigh:
			continue
		neigh_labels = labels[neigh]
		counts = np.bincount(neigh_labels)
		probs = counts[counts > 0] / counts.sum()
		local_entropies.append(float(scipy_entropy(probs, base=2)))
	spatial_entropy = float(np.mean(local_entropies)) if local_entropies else float("nan")
	return clustering_coeff, spatial_entropy


def extract_sfrp4_series(mrna_csv: Path) -> pd.Series:
	expr = pd.read_csv(mrna_csv)
	symbol_col = "Hugo_Symbol"
	row = expr[expr[symbol_col].astype(str).str.upper() == "SFRP4"]
	if row.empty:
		raise ValueError("Could not find SFRP4 row in mRNA expression matrix.")

	sfrp4 = row.iloc[0].drop(labels=[symbol_col, "Entrez_Gene_Id"], errors="ignore")
	sfrp4 = pd.to_numeric(sfrp4, errors="coerce").dropna()

	patient_vals: Dict[str, float] = {}
	for sample_id, val in sfrp4.items():
		pid = normalize_patient_id(sample_id)
		if pid is not None:
			patient_vals[pid] = float(val)

	result = pd.Series(patient_vals, name="sfrp4_expression")
	result.index.name = "patient_id"
	return result


def compute_patient_features(
	records: List[TileRecord],
	features: np.ndarray,
	cluster_tiles: bool,
	n_clusters: int,
	pooling: str,
	segmentation_mode: str,
	unet_checkpoint: Optional[Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
	tile_df = pd.DataFrame(
		{
			"tile_path": [str(r.path) for r in records],
			"patient_id": [r.patient_id for r in records],
			"x": [r.x for r in records],
			"y": [r.y for r in records],
		}
	)
	tile_df["pixel_entropy"] = np.nan
	tile_df["tumor_area"] = np.nan
	tile_df["stroma_area"] = np.nan
	tile_df["cluster_label"] = -1

	patient_rows: List[Dict[str, float]] = []
	for patient_id, idx in tile_df.groupby("patient_id").groups.items():
		idx_list = list(idx)
		patient_feats = features[idx_list]
		patient_coords = tile_df.loc[idx_list, ["x", "y"]].to_numpy(dtype=float)

		labels = None
		if cluster_tiles and patient_feats.shape[0] >= 2:
			k = min(n_clusters, patient_feats.shape[0])
			km = KMeans(n_clusters=k, random_state=42, n_init=10)
			labels = km.fit_predict(patient_feats)
			tile_df.loc[idx_list, "cluster_label"] = labels

		total_tumor = 0.0
		total_stroma = 0.0
		pixel_ents: List[float] = []
		for i in idx_list:
			tile_path = Path(tile_df.at[i, "tile_path"])
			tile_rgb = np.array(Image.open(tile_path).convert("RGB"))
			if segmentation_mode == "unet":
				tumor_area, stroma_area = segment_tumor_stroma_unet(tile_rgb, unet_checkpoint)
			else:
				tumor_area, stroma_area = segment_tumor_stroma_proxy(tile_rgb)
			pe = pixel_entropy(tile_rgb)

			total_tumor += tumor_area
			total_stroma += stroma_area
			pixel_ents.append(pe)

			tile_df.at[i, "tumor_area"] = tumor_area
			tile_df.at[i, "stroma_area"] = stroma_area
			tile_df.at[i, "pixel_entropy"] = pe

		tsr_denom = total_tumor + total_stroma
		tsr = total_tumor / tsr_denom if tsr_denom > 0 else float("nan")
		feat_entropy = feature_entropy_from_labels(labels) if labels is not None else float("nan")
		hetero = heterogeneity(patient_feats)
		cluster_coeff, spatial_ent = build_spatial_graph_metrics(patient_coords, labels)

		pooled = patient_feats.mean(axis=0) if pooling == "mean" else attention_pool(patient_feats)

		row: Dict[str, float] = {
			"patient_id": patient_id,
			"n_tiles": float(patient_feats.shape[0]),
			"tsr": tsr,
			"pixel_entropy_mean": float(np.mean(pixel_ents)) if pixel_ents else float("nan"),
			"feature_entropy": feat_entropy,
			"heterogeneity": hetero,
			"clusters_used": float(len(np.unique(labels))) if labels is not None else float("nan"),
			"spatial_clustering_coeff": cluster_coeff,
			"spatial_entropy": spatial_ent,
		}
		for j, value in enumerate(pooled):
			row[f"emb_{j:04d}"] = float(value)
		patient_rows.append(row)

	patient_df = pd.DataFrame(patient_rows)
	return tile_df, patient_df


def compute_spearman_table(merged_df: pd.DataFrame, target_col: str) -> pd.DataFrame:
	numeric_cols = merged_df.select_dtypes(include=[np.number]).columns.tolist()
	feature_cols = [c for c in numeric_cols if c != target_col]

	rows = []
	for col in feature_cols:
		sub = merged_df[[col, target_col]].dropna()
		if len(sub) < 3:
			corr, p = float("nan"), float("nan")
		else:
			corr, p = spearmanr(sub[col], sub[target_col])
		rows.append({"feature": col, "spearman_r": corr, "p_value": p, "n": len(sub)})

	return pd.DataFrame(rows).sort_values("p_value", na_position="last")


def main() -> None:
	args = parse_args()
	configure_logging()
	np.random.seed(args.seed)

	args.output_dir.mkdir(parents=True, exist_ok=True)

	records = discover_tiles(args.patches_root, args.tile_glob)
	if not records:
		raise ValueError(f"No tile images found under {args.patches_root}")

	records = sample_tiles_per_patient(records, args.max_tiles_per_patient, args.seed)
	tile_paths = [r.path for r in records]

	features = extract_embeddings(
		tile_paths=tile_paths,
		backend=args.embedding_backend,
		ctranspath_model_name=args.ctranspath_model_name,
		batch_size=args.batch_size,
		num_workers=args.num_workers,
		device=args.device,
	)
	LOGGER.info("Extracted embeddings with shape: %s", features.shape)

	tile_df, patient_df = compute_patient_features(
		records=records,
		features=features,
		cluster_tiles=args.cluster_tiles,
		n_clusters=args.n_clusters,
		pooling=args.pooling,
		segmentation_mode=args.segmentation_mode,
		unet_checkpoint=args.unet_checkpoint,
	)

	for j in range(features.shape[1]):
		tile_df[f"emb_{j:04d}"] = features[:, j]

	sfrp4_series = extract_sfrp4_series(args.mrna_csv)
	merged = patient_df.merge(
		sfrp4_series.rename("sfrp4_expression").to_frame().reset_index(),
		on="patient_id",
		how="left",
	)
	corr_df = compute_spearman_table(merged, target_col="sfrp4_expression")

	tile_out = args.output_dir / "tile_features.csv"
	patient_out = args.output_dir / "patient_features.csv"
	merged_out = args.output_dir / "patient_sfrp4_features.csv"
	corr_out = args.output_dir / "feature_sfrp4_spearman.csv"

	tile_df.to_csv(tile_out, index=False)
	patient_df.to_csv(patient_out, index=False)
	merged.to_csv(merged_out, index=False)
	corr_df.to_csv(corr_out, index=False)

	LOGGER.info("Saved tile-level features to %s", tile_out)
	LOGGER.info("Saved patient-level features to %s", patient_out)
	LOGGER.info("Saved merged patient+sFRP4 table to %s", merged_out)
	LOGGER.info("Saved Spearman correlation table to %s", corr_out)


if __name__ == "__main__":
	main()
