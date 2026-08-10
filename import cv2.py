import os
import cv2
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from osgeo import gdal
import fitz  # PyMuPDF
from PIL import Image
import requests
from io import BytesIO

def extract_pdf_page_to_tiff(pdf_path, temp_tiff_path, page_index=0, dpi=300):
    """
    Extracts a specific page from a multipage PDF and saves it as a TIFF.
    """
    print(f"Opening PDF and extracting page {page_index + 1} at {dpi} DPI...")
    
    doc = fitz.open(pdf_path)
    if page_index < 0 or page_index >= len(doc):
        raise ValueError(f"Page index {page_index} is out of bounds for this {len(doc)}-page PDF.")
        
    page = doc.load_page(page_index)
    pix = page.get_pixmap(dpi=dpi)
    
    mode = "RGBA" if pix.alpha else "RGB"
    img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
    
    img.save(temp_tiff_path, format="TIFF")
    print(f"Successfully extracted page to: {temp_tiff_path}")
    
    doc.close()
    return temp_tiff_path

def create_wms_baseline(bbox, temp_tif_path, width=3000, height=3000, crs="EPSG:4326"):
    """
    Downloads a bounding box from the Flanders OMZ WMS and saves it as a georeferenced TIFF.
    """
    print(f"Downloading WMS reference imagery for bounding box: {bbox}...")
    
    wms_url = "https://geo.api.vlaanderen.be/OMZ/wms"
    
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1", 
        "REQUEST": "GetMap",
        "LAYERS": "OMZRGB21VL",
        "STYLES": "",
        "SRS": crs,
        "BBOX": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "FORMAT": "image/jpeg"
    }
    
    response = requests.get(wms_url, params=params)
    response.raise_for_status()
    
    img = Image.open(BytesIO(response.content))
    img_array = np.array(img)
    
    transform = from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], width, height)
    bands = 3 if len(img_array.shape) == 3 else 1
    
    with rasterio.open(
        temp_tif_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=bands,
        dtype=img_array.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        if bands == 3:
            dst.write(np.moveaxis(img_array, 2, 0))
        else:
            dst.write(img_array, 1)
            
    print(f"WMS baseline successfully saved to: {temp_tif_path}")
    return temp_tif_path

def auto_georeference_scan(original_geo_path, scanned_path, output_path, downsample_factor=0.2):
    """
    Automates the georeferencing of a scanned paper map by feature-matching it 
    to its original digital GeoTIFF counterpart using SIFT.
    """
    print("Loading and downsampling images for feature extraction...")
    
    with rasterio.open(original_geo_path) as ref_src:
        ref_shape = (int(ref_src.height * downsample_factor), int(ref_src.width * downsample_factor))
        ref_img = ref_src.read(1, out_shape=ref_shape) 
        ref_transform = ref_src.transform
        ref_crs = ref_src.crs.to_wkt()

    with rasterio.open(scanned_path) as scan_src:
        scan_shape = (int(scan_src.height * downsample_factor), int(scan_src.width * downsample_factor))
        scan_img = scan_src.read(1, out_shape=scan_shape)
    
    ref_img_cv = cv2.normalize(ref_img, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    scan_img_cv = cv2.normalize(scan_img, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')

    print("Detecting features with SIFT...")
    sift = cv2.SIFT_create()
    kp_ref, des_ref = sift.detectAndCompute(ref_img_cv, None)
    kp_scan, des_scan = sift.detectAndCompute(scan_img_cv, None)

    print(f"Matching features... Found {len(kp_ref)} ref and {len(kp_scan)} scan points.")
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des_ref, des_scan, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    if len(good_matches) < 10:
        raise ValueError("Not enough confident matches found to accurately warp the image.")

    pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts_scan = np.float32([kp_scan[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    M, mask = cv2.findHomography(pts_scan, pts_ref, cv2.RANSAC, 5.0)
    mask = mask.ravel() # Flattened to prevent numpy evaluation warnings
    
    print("Calculating spatial coordinates and creating Ground Control Points (GCPs)...")
    scale_back = 1.0 / downsample_factor
    gdal_gcps = []
    
    for i, is_good in enumerate(mask):
        if is_good:
            ref_px, ref_py = pts_ref[i][0] * scale_back
            scan_px, scan_py = pts_scan[i][0] * scale_back
            
            real_x, real_y = rasterio.transform.xy(ref_transform, ref_py, ref_px)
            gcp = gdal.GCP(real_x, real_y, 0, float(scan_px), float(scan_py))
            gdal_gcps.append(gcp)

    print(f"Applying {len(gdal_gcps)} validated control points to the scan...")
    
    scan_ds = gdal.Open(scanned_path, gdal.GA_ReadOnly)
    vrt_ds = gdal.Translate('', scan_ds, format='VRT', GCPs=gdal_gcps, outputSRS=ref_crs)
    
    print("Warping the image using Thin Plate Splines (this may take a moment)...")
    
    warp_options = gdal.WarpOptions(
        format='GTiff',
        tps=True,                
        resampleAlg=gdal.GRA_Cubic,
        creationOptions=['COMPRESS=LZW', 'TILED=YES'] 
    )
    
    gdal.Warp(output_path, vrt_ds, options=warp_options)
    
    vrt_ds = None
    scan_ds = None
    print(f"Success! Georeferenced map saved to: {output_path}")

# ==========================================
# Run the Script
# ==========================================
if __name__ == "__main__":
    MULTIPAGE_PDF = r"C:\Users\yolan_bosteels\Downloads\20260602133440.pdf"
    OUTPUT_MAP = r"C:\Users\yolan_bosteels\Downloads\final_georeferenced_scan.tif"
    
    TEMP_SCAN_TIFF = "temp_extracted_page.tif"
    TEMP_WMS_TIFF = "temp_wms_baseline.tif"
    
    TARGET_PAGE = 0 
    
    # Bounding Box for Koksijde-Oostduinkerke, Flanders in EPSG:4326 (Lon, Lat)
    MAP_BBOX = (2.600, 51.080, 2.720, 51.140) 
    
    try:
        # 1. Fetch dynamic baseline from Flanders WMS
        create_wms_baseline(
            bbox=MAP_BBOX, 
            temp_tif_path=TEMP_WMS_TIFF, 
            width=3000, 
            height=3000,
            crs="EPSG:4326"
        )
        
        # 2. Extract PDF Page
        extract_pdf_page_to_tiff(MULTIPAGE_PDF, TEMP_SCAN_TIFF, page_index=TARGET_PAGE, dpi=300)
        
        # 3. Run Georeferencing
        auto_georeference_scan(TEMP_WMS_TIFF, TEMP_SCAN_TIFF, OUTPUT_MAP, downsample_factor=0.5)
        
    finally:
        # 4. Clean up temporary files
        for temp_file in [TEMP_SCAN_TIFF, TEMP_WMS_TIFF]:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        print("Temporary files cleaned up.")