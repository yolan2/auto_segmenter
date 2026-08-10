import os
import sys
import json
import traceback
from pathlib import Path
from shapely.geometry import LineString
from shapely.ops import unary_union, polygonize
import cv2
import numpy as np
import easyocr

try:
    from osgeo import gdal, osr
except ImportError:
    print("ERROR: GDAL is required for automatic georeferencing.")
    sys.exit(1)

OCR_READER = easyocr.Reader(
    ['en'],
    gpu=False
)
# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

PDF_PATH            = r"C:\Users\yolan_bosteels\Downloads\20260602133440 (1).pdf"
REFERENCE_TIFF_PATH = r"C:\Users\yolan_bosteels\Downloads\Rect_Schipgat7.tif"
OUTPUT_FOLDER       = r"C:\Users\yolan_bosteels\Downloads"

# Path to cloned DexiNed repo and its pretrained weights
DEXINED_DIR    = r"C:\tools\DexiNed"
DEXINED_WEIGHT = r"C:\tools\DexiNed\checkpoints\BIPED\10_model.pth"

# DexiNed confidence threshold: lower = more edges detected (more sensitive)
EDGE_THRESHOLD = 0.5

# Gap closing: larger = bridges bigger gaps between line segments
CLOSE_KERNEL_SIZE = 7

# Minimum noise area in pixels (removes isolated dust specs)
MIN_AREA_PX = 50

# PDF extraction resolution (higher = crisper edges but uses more memory)
PDF_DPI = 200

# Polygon Approximation Precision (lower value = closer to pixel layout; higher = fewer vertices)
POLY_EPSILON_FACTOR = 0.002 
POLYGON_SIMPLIFY_TOLERANCE = 2.0

def remove_handwritten_numbers(rgb):
    """
    Detect handwritten parcel numbers and remove them before DexiNed.

    Returns:
        cleaned_rgb
        number_mask
    """
    detections = OCR_READER.readtext(
        rgb,
        allowlist='0123456789',
        paragraph=False
    )

    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)

    for det in detections:
        box = np.array(det[0], dtype=np.int32)
        text = str(det[1]).strip()

        # ignore empty detections
        if not text:
            continue

        # keep only mostly numeric detections
        digit_count = sum(c.isdigit() for c in text)

        if digit_count == 0:
            continue

        cv2.fillPoly(mask, [box], 255)

    # Expand mask slightly so all strokes disappear
    mask = cv2.dilate(
        mask,
        np.ones((7, 7), np.uint8),
        iterations=2
    )

    cleaned = rgb.copy()
    cleaned[mask > 0] = (255, 255, 255)

    return cleaned, mask

def save_number_overlay(path, rgb, number_mask):
    overlay = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )
    overlay[number_mask > 0] = (0, 255, 255)
    cv2.imwrite(path, overlay)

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
    
    if pad_h > 0 or pad_w > 0:
        bgr = cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    tensor = torch.from_numpy(bgr.transpose(2, 0, 1)).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)

    edge_map = torch.sigmoid(outputs[-1]).squeeze().cpu().numpy()

    if pad_h > 0 or pad_w > 0:
        edge_map = edge_map[:orig_h, :orig_w]

    binary = (edge_map > threshold).astype(np.uint8) * 255
    return binary, edge_map

# ─────────────────────────────────────────────────────────────────────────────
# MORPHOLOGY & LINEWORK POLYGONIZATION
# ─────────────────────────────────────────────────────────────────────────────

def close_and_clean(edge_mask, close_ksize=CLOSE_KERNEL_SIZE):
    """
    Close gaps, skeletonize, remove small noise.
    Produces a 1-pixel boundary network suitable for polygonization.
    """
    if close_ksize > 1:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (close_ksize, close_ksize)
        )
        closed = cv2.morphologyEx(
            edge_mask,
            cv2.MORPH_CLOSE,
            k,
            iterations=2
        )
    else:
        closed = edge_mask.copy()

    try:
        skeleton = cv2.ximgproc.thinning(
            closed,
            thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
        )
    except AttributeError:
        print(
            "  [Warning] cv2.ximgproc not found. "
            "Install opencv-contrib-python."
        )
        skeleton = closed

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        skeleton
    )

    clean = np.zeros_like(skeleton)

    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_AREA_PX:
            clean[labels == lbl] = 255

    return clean

def skeleton_to_lines(cleaned_mask):
    """
    Convert raster skeleton into Shapely LineStrings.
    """
    contours, _ = cv2.findContours(
        cleaned_mask,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    lines = []

    for cnt in contours:
        if len(cnt) < 3:
            continue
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

def polygonize_linework(cleaned_mask):
    """
    Polygonize the boundary network itself.
    """
    lines = skeleton_to_lines(cleaned_mask)

    if not lines:
        return []

    merged = unary_union(lines)
    polys = list(polygonize(merged))
    
    output = []

    for poly in polys:
        if poly.is_empty:
            continue
        if poly.area < MIN_AREA_PX:
            continue
        poly = poly.simplify(
            POLYGON_SIMPLIFY_TOLERANCE,
            preserve_topology=True
        )
        coords = list(poly.exterior.coords)
        output.append(coords)

    return output

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUTS & VISUALIZATION (Georeferencing Added)
# ─────────────────────────────────────────────────────────────────────────────

def get_pdf_geotransform_from_tiff(tiff_path, pdf_shape):
    """
    Extracts the bounding box from a georeferenced TIFF and builds a scaled
    GeoTransform for the PDF pixel dimensions.
    """
    ds = gdal.Open(tiff_path)
    if not ds:
        raise ValueError(f"Could not open reference TIFF: {tiff_path}")
    
    tiff_gt = ds.GetGeoTransform()
    tiff_w = ds.RasterXSize
    tiff_h = ds.RasterYSize
    
    pdf_h, pdf_w = pdf_shape[:2]
    
    # Calculate scale difference
    scale_x = tiff_w / pdf_w
    scale_y = tiff_h / pdf_h
    
    # Create new scaled geotransform for the PDF
    pdf_gt = (
        tiff_gt[0],              # Top Left X
        tiff_gt[1] * scale_x,    # W-E pixel resolution
        tiff_gt[2] * scale_y,    # Rotation
        tiff_gt[3],              # Top Left Y
        tiff_gt[4] * scale_x,    # Rotation
        tiff_gt[5] * scale_y     # N-S pixel resolution
    )
    
    proj = ds.GetProjection()
    return pdf_gt, proj

def save_geojson(path, polygons, img_shape, geotransform=None):
    h, w = img_shape[:2]
    features = []

    for idx, poly in enumerate(polygons):
        geo_coords = []
        for x, y in poly:
            if geotransform:
                map_x = geotransform[0] + (x * geotransform[1]) + (y * geotransform[2])
                map_y = geotransform[3] + (x * geotransform[4]) + (y * geotransform[5])
                geo_coords.append([map_x, map_y])
            else:
                geo_coords.append([float(x), float(y)])

        features.append({
            "type": "Feature",
            "id": idx,
            "properties": {
                "vertex_count": len(poly)
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [geo_coords]
            }
        })

    geojson_data = {
        "type": "FeatureCollection",
        "properties": {
            "image_width": w,
            "image_height": h
        },
        "features": features
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f, indent=2)

    print(f"  Saved {len(polygons)} polygons to {os.path.basename(path)}")
    if geotransform:
        print("  ✅ GeoJSON coordinates are fully georeferenced!")

def save_vector_overlay(path, rgb, polygons):
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(
            overlay,
            [pts.reshape((-1, 1, 2))],
            True,
            (255, 255, 0),
            2
        )
    cv2.imwrite(path, overlay)

def save_debug(path, rgb, edge_raw, edge_binary, cleaned):
    p1 = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    p2 = cv2.applyColorMap((edge_raw * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    p3 = cv2.cvtColor(edge_binary, cv2.COLOR_GRAY2BGR)
    p4 = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

    strip = np.hstack([p1, p2, p3, p4])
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
    
    # 1. Georeferencing Check
    try:
        pdf_gt, projection = get_pdf_geotransform_from_tiff(REFERENCE_TIFF_PATH, rgb_image.shape)
        print("  ✅ Extracted and scaled georeferencing math from reference TIFF.")
    except Exception as e:
        print(f"  ⚠️ Georeferencing failed: {e}")
        pdf_gt = None

    # 2. Edge Detection & Skeletonization
    print(f"  Running DexiNed (threshold={EDGE_THRESHOLD})...")
    print("  Detecting handwritten parcel numbers...")

    rgb_clean, number_mask = remove_handwritten_numbers(rgb_image)
    print(f"  Removed {np.count_nonzero(number_mask)} masked pixels")

    edge_binary, edge_raw = run_dexined(
        rgb_clean,
        DEXINED_DIR,
        DEXINED_WEIGHT,
        EDGE_THRESHOLD
    )
    cleaned = close_and_clean(edge_binary)

    # 3. Polygonizing
    print("  Polygonizing boundary network...")
    polygons = polygonize_linework(cleaned)
    print(f"  Extracted {len(polygons)} polygons.")

    # 4. Save File Structures
    out_prefix = os.path.join(OUTPUT_FOLDER, f"{base_name}_page_{page_num}")
    
    # Save Spatial GeoJSON Text file
    save_geojson(f"{out_prefix}_polygons.geojson", polygons, rgb_image.shape, pdf_gt)
    
    # Save standard raster artifacts
    cv2.imwrite(f"{out_prefix}_boundaries.png", cleaned)
    save_debug(f"{out_prefix}_debug.png", rgb_image, edge_raw, edge_binary, cleaned)
    
    # Save overlays
    save_vector_overlay(f"{out_prefix}_vector_overlay.png", rgb_image, polygons)
    
    # Save number overlay (Restored)
    save_number_overlay(f"{out_prefix}_numbers.png", rgb_image, number_mask)

def main():
    if not os.path.isdir(DEXINED_DIR) or not os.path.isfile(DEXINED_WEIGHT):
        print("ERROR: Check your DEXINED_DIR or DEXINED_WEIGHT paths.")
        sys.exit(1)
    if not os.path.isfile(PDF_PATH):
        print(f"ERROR: PDF file not found: {PDF_PATH}")
        sys.exit(1)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    base_name = Path(PDF_PATH).stem

    print(f"Opening PDF file with GDAL engine: {PDF_PATH}")
    
    # Tell GDAL to render the PDF internally at the exact DPI you want
    gdal.SetConfigOption('GDAL_PDF_DPI', str(PDF_DPI))
    
    ds = gdal.Open(PDF_PATH)
    if not ds:
        print("ERROR: GDAL could not read the PDF.")
        sys.exit(1)

    # Check if the PDF has multiple pages (GDAL treats them as Subdatasets)
    subdatasets = ds.GetSubDatasets()
    datasets_to_process = []

    if subdatasets:
        print(f"Found {len(subdatasets)} page(s) in PDF.")
        for sub in subdatasets:
            datasets_to_process.append(gdal.Open(sub[0]))
    else:
        print("Found 1 page in PDF.")
        datasets_to_process.append(ds)

    for idx, page_ds in enumerate(datasets_to_process, start=1):
        try:
            # Read image bands into a numpy RGB array
            bands = page_ds.RasterCount
            if bands >= 3:
                r = page_ds.GetRasterBand(1).ReadAsArray()
                g = page_ds.GetRasterBand(2).ReadAsArray()
                b = page_ds.GetRasterBand(3).ReadAsArray()
                rgb = np.dstack((r, g, b))
            else:
                gray = page_ds.GetRasterBand(1).ReadAsArray()
                rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            
            process_page(rgb, idx, base_name)
            
        except Exception as e:
            print(f"\nERROR processing page {idx}: {e}")
            traceback.print_exc()

    print("\nAll pages completed successfully!")

if __name__ == "__main__":
    main()