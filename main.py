import base64
import logging
from typing import Dict, Any, List, Tuple
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import cv2

# Configure professional logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="OhmVision API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Security Note: Change to your Netlify domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Schema
class ImageData(BaseModel):
    image: str

# ---------------------------------------------------------
# RESISTOR KNOWLEDGE BASE & COLOR CALIBRATION
# ---------------------------------------------------------
# We define standard RGB colors, but the math is done in LAB space.
COLOR_PROFILES = {
    "black":  {"rgb": (0, 0, 0),       "digit": 0, "multiplier": 1,          "hex": "#000000"},
    "brown":  {"rgb": (139, 69, 19),   "digit": 1, "multiplier": 10,         "hex": "#8B4513"},
    "red":    {"rgb": (255, 0, 0),     "digit": 2, "multiplier": 100,        "hex": "#FF0000"},
    "orange": {"rgb": (255, 140, 0),   "digit": 3, "multiplier": 1000,       "hex": "#FFA500"},
    "yellow": {"rgb": (255, 255, 0),   "digit": 4, "multiplier": 10000,      "hex": "#FFFF00"},
    "green":  {"rgb": (0, 128, 0),     "digit": 5, "multiplier": 100000,     "hex": "#008000"},
    "blue":   {"rgb": (0, 0, 255),     "digit": 6, "multiplier": 1000000,    "hex": "#0000FF"},
    "violet": {"rgb": (238, 130, 238), "digit": 7, "multiplier": 10000000,   "hex": "#EE82EE"},
    "gray":   {"rgb": (128, 128, 128), "digit": 8, "multiplier": 100000000,  "hex": "#808080"},
    "white":  {"rgb": (255, 255, 255), "digit": 9, "multiplier": 1000000000, "hex": "#FFFFFF"},
    "gold":   {"rgb": (212, 175, 55),  "tolerance": "±5%",                   "hex": "#FFD700"},
    "silver": {"rgb": (192, 192, 192), "tolerance": "±10%",                  "hex": "#C0C0C0"}
}

# Convert RGB definitions to LAB space at server startup for high-performance matching
LAB_PROFILES = {}
for name, data in COLOR_PROFILES.items():
    # OpenCV expects BGR. Format: [[[B, G, R]]]
    bgr_pixel = np.uint8([[[data["rgb"][2], data["rgb"][1], data["rgb"][0]]]])
    lab_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2LAB)
    LAB_PROFILES[name] = lab_pixel[0][0]

# ---------------------------------------------------------
# CORE COMPUTER VISION ENGINE
# ---------------------------------------------------------
def get_closest_lab_color(target_lab: np.ndarray, is_tolerance_band: bool = False) -> str:
    """
    Finds the closest matching color using the CIELAB Delta E formula.
    """
    min_dist = float('inf')
    closest_color = "black"
    
    for name, lab_val in LAB_PROFILES.items():
        data = COLOR_PROFILES[name]
        
        # Filter logic: Don't match digit colors to the tolerance band, and vice versa
        if is_tolerance_band and "tolerance" not in data: continue
        if not is_tolerance_band and "tolerance" in data: continue
        
        # Delta E Calculation (Euclidean distance in LAB space)
        # Formula: sqrt((L2-L1)^2 + (a2-a1)^2 + (b2-b1)^2)
        dist = np.linalg.norm(target_lab.astype(float) - lab_val.astype(float))
        
        if dist < min_dist:
            min_dist = dist
            closest_color = name
            
    return closest_color

def extract_dominant_color(image: np.ndarray, x: int, y: int, box_size: int = 20) -> np.ndarray:
    """
    Extracts a region of interest, applies median blurring to remove glare, 
    and returns the median LAB color.
    """
    half_box = box_size // 2
    
    # Ensure coordinates are within image boundaries
    h, w, _ = image.shape
    y1, y2 = max(0, y - half_box), min(h, y + half_box)
    x1, x2 = max(0, x - half_box), min(w, x + half_box)
    
    roi = image[y1:y2, x1:x2]
    
    if roi.size == 0:
        return np.array([0, 128, 128]) # Fallback neutral LAB
    
    # Apply Median Blur to eliminate specular highlights (white glare) and camera noise
    blurred_roi = cv2.medianBlur(roi, 5)
    
    # Calculate the median color of the blurred region
    median_bgr = np.median(blurred_roi, axis=(0, 1)).astype(np.uint8)
    
    # Convert BGR to LAB
    bgr_pixel = np.uint8([[median_bgr]])
    lab_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2LAB)
    
    return lab_pixel[0][0]

# ---------------------------------------------------------
# API ENDPOINT
# ---------------------------------------------------------
@app.post("/api/scan")
async def scan_resistor(data: ImageData) -> Dict[str, Any]:
    try:
        # 1. Decode Base64 string safely
        if "," in data.image:
            base64_str = data.image.split(",")[1]
        else:
            base64_str = data.image
            
        img_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Failed to decode image data.")

        height, width, _ = img.shape
        
        # 2. Map Frontend UI coordinates to the actual image resolution
        box_width = width * 0.75
        start_x = int((width - box_width) / 2)
        center_y = int(height / 2)
        
        # X-coordinates matching the 4 red vertical lines in the UI
        sample_points_x = [
            int(start_x + box_width * 0.15), # Band 1
            int(start_x + box_width * 0.40), # Band 2
            int(start_x + box_width * 0.65), # Multiplier
            int(start_x + box_width * 0.90)  # Tolerance
        ]
        
        detected_colors = []
        hex_colors = []
        
        # 3. Analyze each band using LAB Color Space and Median Filtering
        for i, x in enumerate(sample_points_x):
            lab_color = extract_dominant_color(img, x, center_y, box_size=24)
            is_tolerance = (i == 3)
            
            color_name = get_closest_lab_color(lab_color, is_tolerance)
            
            detected_colors.append(color_name)
            hex_colors.append(COLOR_PROFILES[color_name]["hex"])
            
        logger.info(f"Detected sequence: {detected_colors}")
        
        # 4. Calculate Mathematical Resistance
        band1 = COLOR_PROFILES[detected_colors[0]]
        band2 = COLOR_PROFILES[detected_colors[1]]
        band3 = COLOR_PROFILES[detected_colors[2]]
        band4 = COLOR_PROFILES[detected_colors[3]]
        
        ohms = ((band1["digit"] * 10) + band2["digit"]) * band3["multiplier"]
        
        return {
            "ohms": ohms,
            "tolerance": band4.get("tolerance", "--"),
            "colors": hex_colors,
            "detected_names": detected_colors # Useful for debugging
        }

    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail="Image processing failed.")

# Run statement for local testing: uvicorn main:app --reload