import os
import sys
import json
import traceback
import warnings
from pathlib import Path

import cv2
import numpy as np
import easyocr
from shapely.geometry import LineString
from shapely.ops import unary_union, polygonize

warnings.filterwarnings(
    "ignore",
    message=r".*torch\.quantize_per_tensor, torch\.quantize_per_channel and other quantized tensor creation functions.*deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"Neither gdal\.UseExceptions\(\) nor gdal\.DontUseExceptions\(\) has been explicitly called.*",
    category=FutureWarning,
)


def configure_gdal_paths() -> tuple[str, str, str]:
    """Configure GDAL plugin and DLL search paths for conda/Windows."""
    conda_prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    gdal_plugins = os.path.join(conda_prefix, "Library", "lib", "gdalplugins")
    gdal_bin = os.path.join(conda_prefix, "Library", "bin")

    if os.path.isdir(gdal_plugins):
        os.environ.setdefault("GDAL_DRIVER_PATH", gdal_plugins)
    if os.path.isdir(gdal_bin):
        os.environ["PATH"] = gdal_bin + os.pathsep + os.environ.get("PATH", "")

    return conda_prefix, gdal_plugins, gdal_bin


CONDA_PREFIX, GDAL_PLUGIN_PATH, GDAL_BIN_PATH = configure_gdal_paths()

try:
    from osgeo import gdal
except ImportError:
    print("ERROR: GDAL is required for automatic georeferencing.")
    sys.exit(1)
else:
    # Explicitly choose GDAL exception handling mode before any GDAL calls.
    # This avoids the GDAL 4.0 FutureWarning and makes errors easier to catch.
    gdal.UseExceptions()

OCR_READER = easyocr.Reader(['en'], gpu=False)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

PDF_PATH            = r"C:\Users\yolan_bosteels\Downloads\20260602133440 (1).pdf"
REFERENCE_TIFF_PATH = r"C:\Users\yolan_bosteels\Downloads\Rect_Schipgat7.tif"
OUTPUT_FOLDER       = r"C:\Users\yolan_bosteels\Downloads"

# Path to cloned DexiNed repo and its pretrained weights
DEXINED_DIR    = r"C:\tools\DexiNed"
DEXINED_WEIGHT = r"C:\tools\DexiNed\checkpoints\BIPED\10_model.pth"

EDGE_THRESHOLD = 0.5              # DexiNed confidence threshold: lower = more edges
CLOSE_KERNEL_SIZE = 7             # Gap closing: larger = bridges bigger gaps
MIN_AREA_PX = 50                  # Minimum noise area in pixels
PDF_DPI = 200                     # PDF extraction resolution
POLYGON_SIMPLIFY_TOLERANCE = 5.0  # Lower = closer to pixel layout, higher = fewer vertices
MIN_VERTEX_ANGLE_DEGREES = 8.0    # Larger = fewer waypoints, cleaner editable polygons


# ─────────────────────────────────────────────────────────────────────────────
# OCR / NUMBER REMOVAL
# ─────────────────────────────────────────────────────────────────────────────

def remove_handwritten_numbers(rgb):
    """Detect handwritten parcel numbers and remove them before DexiNed."""
    detections = OCR_READER.readtext(rgb, allowlist='0123456789', paragraph=False)

    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for box, text, *_ in detections:
        text = str(text).strip()
        if text and any(c.isdigit() for c in text):
            cv2.fillPoly(mask, [np.array(box, dtype=np.int32)], 255)

    # Expand mask slightly so all strokes disappear
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)

    cleaned = rgb.copy()
    cleaned[mask > 0] = (255, 255, 255)
    return cleaned, mask


def save_number_overlay(path, rgb, number_mask):
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay[number_mask > 0] = (0, 255, 255)
    cv2.imwrite(path, overlay)


# ─────────────────────────────────────────────────────────────────────────────
# SKELETONIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _neighbours(img, x, y):
    return [
        img[x-1, y], img[x-1, y+1], img[x, y+1], img[x+1, y+1],
        img[x+1, y], img[x+1, y-1], img[x, y-1], img[x-1, y-1],
    ]


def _transitions(neigh):
    return sum(neigh[i] == 0 and neigh[(i + 1) % 8] == 1 for i in range(8))


def zhang_suen_thinning(image: np.ndarray) -> np.ndarray:
    """Thin a binary image using the Zhang-Suen algorithm."""
    binary = (image > 0).astype(np.uint8)
    prev = np.zeros_like(binary)

    while True:
        for step in range(2):
            markers = []
            for x in range(1, binary.shape[0] - 1):
                for y in range(1, binary.shape[1] - 1):
                    if binary[x, y] != 1:
                        continue

                    neigh = _neighbours(binary, x, y)
                    B = sum(neigh)
                    A = _transitions(neigh)
                    if B < 2 or B > 6 or A != 1:
                        continue

                    if step == 0:
                        m1, m2 = neigh[0] * neigh[2] * neigh[4], neigh[2] * neigh[4] * neigh[6]
                    else:
                        m1, m2 = neigh[0] * neigh[2] * neigh[6], neigh[0] * neigh[4] * neigh[6]

                    if m1 == 0 and m2 == 0:
                        markers.append((x, y))

            for x, y in markers:
                binary[x, y] = 0

        if np.array_equal(binary, prev):
            break
        prev = binary.copy()

    return (binary * 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# DEXINED
# ─────────────────────────────────────────────────────────────────────────────

def run_dexined(rgb, dexined_dir, weight_path, threshold):
    import torch
    sys.path.insert(0, dexined_dir)
    from model import DexiNed

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  DexiNed running on {device.upper()}")

    model = DexiNed().to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
    bgr -= np.array([103.939, 116.779, 123.68], dtype=np.float32)

    orig_h, orig_w = bgr.shape[:2]
    pad_h = (16 - (orig_h % 16)) % 16
    pad_w = (16 - (orig_w % 16)) % 16
    if pad_h or pad_w:
        bgr = cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    tensor = torch.from_numpy(bgr.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)

    edge_map = torch.sigmoid(outputs[-1]).squeeze().cpu().numpy()
    if pad_h or pad_w:
        edge_map = edge_map[:orig_h, :orig_w]

    binary = (edge_map > threshold).astype(np.uint8) * 255
    return binary, edge_map


# ─────────────────────────────────────────────────────────────────────────────
# MORPHOLOGY & LINEWORK POLYGONIZATION
# ─────────────────────────────────────────────────────────────────────────────

def close_and_clean(edge_mask, close_ksize=CLOSE_KERNEL_SIZE):
    """Close gaps, skeletonize, remove small noise -> 1px boundary network."""
    if close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        closed = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, k, iterations=2)
    else:
        closed = edge_mask.copy()

    skeleton = zhang_suen_thinning(closed)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(skeleton)

    clean = np.zeros_like(skeleton)
    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_AREA_PX:
            clean[labels == lbl] = 255
    return clean


def _unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else np.zeros_like(vec)


def _endpoint_data(line: LineString) -> list[dict]:
    coords = np.asarray(line.coords)
    if coords.shape[0] < 2:
        return []

    return [
        {"point": coords[0], "direction": -_unit_vector(coords[0] - coords[1]),
         "line": line, "endpoint_type": "start"},
        {"point": coords[-1], "direction": _unit_vector(coords[-1] - coords[-2]),
         "line": line, "endpoint_type": "end"},
    ]


def _close_open_boundaries(lines: list[LineString], max_gap: float = 100.0) -> list[LineString]:
    endpoint_items = [item for line in lines for item in _endpoint_data(line)]
    if not endpoint_items:
        return lines

    # group endpoints that are already connected by exact integer position
    endpoint_counts: dict[tuple[int, int], int] = {}
    for item in endpoint_items:
        key = tuple(np.round(item["point"]).astype(int))
        endpoint_counts[key] = endpoint_counts.get(key, 0) + 1

    open_points = [
        item for item in endpoint_items
        if endpoint_counts[tuple(np.round(item["point"]).astype(int))] == 1
    ]
    if len(open_points) < 2:
        return lines

    lengths = [line.length for line in lines if line.length > 0]
    if lengths:
        max_gap = min(max_gap, max(10.0, float(np.median(lengths) * 0.5)))

    def pair_score(a, b):
        delta = b["point"] - a["point"]
        dist = np.linalg.norm(delta)
        if dist == 0:
            return float("inf")
        direction = _unit_vector(delta)
        return (
            dist
            + np.arccos(np.clip(np.dot(a["direction"], direction), -1.0, 1.0)) * 4.0
            + np.arccos(np.clip(np.dot(b["direction"], -direction), -1.0, 1.0)) * 4.0
        )

    closures = []
    remaining = list(open_points)
    while len(remaining) > 1:
        best, best_pair = None, None
        for i in range(len(remaining) - 1):
            for j in range(i + 1, len(remaining)):
                a, b = remaining[i], remaining[j]
                if np.linalg.norm(a["point"] - b["point"]) > max_gap:
                    continue
                score = pair_score(a, b)
                if best is None or score < best:
                    best, best_pair = score, (i, j)

        if best_pair is None:
            break

        i, j = best_pair
        a, b = remaining.pop(j), remaining.pop(i)
        closures.append(LineString([tuple(a["point"]), tuple(b["point"])]))

    return lines + closures if closures else lines


def skeleton_to_lines(cleaned_mask):
    """Convert raster skeleton into Shapely LineStrings."""
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    lines = []
    for cnt in contours:
        coords = cnt[:, 0, :]
        if len(coords) < 2:
            continue
        try:
            line = LineString(coords)
            if line.length > 5:
                lines.append(line)
        except Exception:
            pass
    return lines


def _reduce_polygon_vertices(coords, min_angle_deg=MIN_VERTEX_ANGLE_DEGREES):
    if len(coords) <= 4:
        return coords

    min_cos = np.cos(np.deg2rad(min_angle_deg))
    reduced = [coords[0]]

    for i in range(1, len(coords) - 1):
        v1 = np.asarray(coords[i], dtype=np.float64) - np.asarray(coords[i - 1], dtype=np.float64)
        v2 = np.asarray(coords[i + 1], dtype=np.float64) - np.asarray(coords[i], dtype=np.float64)

        norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if norm1 < 1e-6 or norm2 < 1e-6:
            continue

        cosine = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
        if cosine <= min_cos:
            reduced.append(coords[i])

    reduced.append(coords[-1])
    if len(reduced) >= 2 and not np.allclose(reduced[0], reduced[-1]):
        reduced.append(reduced[0])
    return reduced


def polygonize_linework(cleaned_mask):
    """Polygonize the boundary network itself."""
    lines = skeleton_to_lines(cleaned_mask)
    if not lines:
        return []

    lines = _close_open_boundaries(lines)
    merged = unary_union(lines)

    output = []
    for poly in polygonize(merged):
        if poly.is_empty or poly.area < MIN_AREA_PX:
            continue
        poly = poly.simplify(POLYGON_SIMPLIFY_TOLERANCE, preserve_topology=True)
        coords = _reduce_polygon_vertices(list(poly.exterior.coords))
        if len(coords) >= 4:
            output.append(coords)
    return output


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUTS & VISUALIZATION (Georeferencing Added)
# ─────────────────────────────────────────────────────────────────────────────

def get_pdf_geotransform_from_tiff(tiff_path, pdf_shape):
    """
    Extract the bounding box from a georeferenced TIFF and build a scaled
    GeoTransform for the PDF pixel dimensions.
    """
    ds = gdal.Open(tiff_path)
    if not ds:
        raise ValueError(f"Could not open reference TIFF: {tiff_path}")

    tiff_gt = ds.GetGeoTransform()
    scale_x = ds.RasterXSize / pdf_shape[1]
    scale_y = ds.RasterYSize / pdf_shape[0]

    pdf_gt = (
        tiff_gt[0], tiff_gt[1] * scale_x, tiff_gt[2] * scale_y,
        tiff_gt[3], tiff_gt[4] * scale_x, tiff_gt[5] * scale_y,
    )
    return pdf_gt, ds.GetProjection()


def save_geojson(path, polygons, img_shape, geotransform=None):
    h, w = img_shape[:2]

    def to_map(x, y):
        if not geotransform:
            return [float(x), float(y)]
        map_x = geotransform[0] + (x * geotransform[1]) + (y * geotransform[2])
        map_y = geotransform[3] + (x * geotransform[4]) + (y * geotransform[5])
        return [map_x, map_y]

    features = [
        {
            "type": "Feature",
            "id": idx,
            "properties": {"vertex_count": len(poly)},
            "geometry": {"type": "Polygon", "coordinates": [[to_map(x, y) for x, y in poly]]},
        }
        for idx, poly in enumerate(polygons)
    ]

    geojson_data = {
        "type": "FeatureCollection",
        "properties": {"image_width": w, "image_height": h},
        "features": features,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f, indent=2)

    print(f"  Saved {len(polygons)} polygons to {os.path.basename(path)}")
    if geotransform:
        print("  ✅ GeoJSON coordinates are fully georeferenced!")


def save_vector_overlay(path, rgb, polygons):
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [pts], True, (255, 255, 0), 2)
    cv2.imwrite(path, overlay)


def save_debug(path, rgb, edge_raw, edge_binary, cleaned):
    strip = np.hstack([
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        cv2.applyColorMap((edge_raw * 255).astype(np.uint8), cv2.COLORMAP_INFERNO),
        cv2.cvtColor(edge_binary, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR),
    ])
    scale = min(1.0, 3000 / strip.shape[1])
    if scale < 1.0:
        strip = cv2.resize(strip, None, fx=scale, fy=scale)
    cv2.imwrite(path, strip)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def process_page(rgb_image, page_num, base_name):
    print(f"\n--- Processing Page {page_num} ---")
    print(f"  Image Resolution: {rgb_image.shape[1]}×{rgb_image.shape[0]} px")

    try:
        pdf_gt, _ = get_pdf_geotransform_from_tiff(REFERENCE_TIFF_PATH, rgb_image.shape)
        print("  ✅ Extracted and scaled georeferencing math from reference TIFF.")
    except Exception as e:
        print(f"  ⚠️ Georeferencing failed: {e}")
        pdf_gt = None

    print(f"  Running DexiNed (threshold={EDGE_THRESHOLD})...")
    print("  Detecting handwritten parcel numbers...")

    rgb_clean, number_mask = remove_handwritten_numbers(rgb_image)
    print(f"  Removed {np.count_nonzero(number_mask)} masked pixels")

    edge_binary, edge_raw = run_dexined(rgb_clean, DEXINED_DIR, DEXINED_WEIGHT, EDGE_THRESHOLD)
    cleaned = close_and_clean(edge_binary)

    print("  Polygonizing boundary network...")
    polygons = polygonize_linework(cleaned)
    print(f"  Extracted {len(polygons)} polygons.")

    out_prefix = os.path.join(OUTPUT_FOLDER, f"{base_name}_page_{page_num}")
    save_geojson(f"{out_prefix}_polygons.geojson", polygons, rgb_image.shape, pdf_gt)
    cv2.imwrite(f"{out_prefix}_boundaries.png", cleaned)
    save_debug(f"{out_prefix}_debug.png", rgb_image, edge_raw, edge_binary, cleaned)
    save_vector_overlay(f"{out_prefix}_vector_overlay.png", rgb_image, polygons)
    save_number_overlay(f"{out_prefix}_numbers.png", rgb_image, number_mask)


def _read_rgb(page_ds):
    if page_ds.RasterCount >= 3:
        r, g, b = (page_ds.GetRasterBand(i).ReadAsArray() for i in (1, 2, 3))
        return np.dstack((r, g, b))
    gray = page_ds.GetRasterBand(1).ReadAsArray()
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def main():
    if not os.path.isdir(DEXINED_DIR) or not os.path.isfile(DEXINED_WEIGHT):
        print("ERROR: Check your DEXINED_DIR or DEXINED_WEIGHT paths.")
        sys.exit(1)
    if not os.path.isfile(PDF_PATH):
        print(f"ERROR: PDF file not found: {PDF_PATH}")
        sys.exit(1)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    base_name = Path(PDF_PATH).stem

    print(f"Using CONDA_PREFIX: {CONDA_PREFIX}")
    print(f"GDAL_PLUGIN_PATH: {GDAL_PLUGIN_PATH}")
    print(f"GDAL_BIN_PATH: {GDAL_BIN_PATH}")
    print(f"Opening PDF file with GDAL engine: {PDF_PATH}")

    # Tell GDAL to render the PDF internally at the exact DPI you want
    gdal.SetConfigOption('GDAL_PDF_DPI', str(PDF_DPI))

    ds = gdal.Open(PDF_PATH)
    if not ds:
        print("ERROR: GDAL could not read the PDF.")
        sys.exit(1)

    # Check if the PDF has multiple pages (GDAL treats them as Subdatasets)
    subdatasets = ds.GetSubDatasets()
    if subdatasets:
        print(f"Found {len(subdatasets)} page(s) in PDF.")
        datasets_to_process = [gdal.Open(sub[0]) for sub in subdatasets]
    else:
        print("Found 1 page in PDF.")
        datasets_to_process = [ds]

    for idx, page_ds in enumerate(datasets_to_process, start=1):
        try:
            process_page(_read_rgb(page_ds), idx, base_name)
        except Exception as e:
            print(f"\nERROR processing page {idx}: {e}")
            traceback.print_exc()

    print("\nAll pages completed successfully!")


if __name__ == "__main__":
    main()