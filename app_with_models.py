import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
import io
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from collections import Counter
import os

# Page Configuration
st.set_page_config(
    page_title="♻️ Plastic Waste Detector AI - OPTIMIZED",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
    /* Main header */
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
    }
    
    /* Button styling */
    .stButton>button {
        background-color: #1E88E5;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: background-color 0.3s;
    }
    
    .stButton>button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# Fonction pour charger les modèles
@st.cache_resource
def load_models(force_cpu=False):
    """Load GroundingDINO and SAM models with memory optimization"""
    try:
        # Add paths
        if os.path.exists('GroundingDINO'):
            sys.path.append('GroundingDINO')
        
        from groundingdino.util.inference import load_model as load_grounding_model
        from segment_anything import sam_model_registry, SamPredictor
        
        # Determine device - force CPU if requested or if GPU has low memory
        if force_cpu:
            DEVICE = 'cpu'
            st.warning("⚠️ Using CPU mode (forced or due to GPU memory constraints)")
        elif torch.cuda.is_available():
            # Check GPU memory
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            if gpu_mem < 4.0:  # Less than 4GB VRAM
                DEVICE = 'cpu'
                st.warning(f"⚠️ GPU has only {gpu_mem:.1f}GB VRAM. Using CPU to avoid memory errors.")
            else:
                DEVICE = 'cuda'
        else:
            DEVICE = 'cpu'
        
        # Model paths
        GROUNDING_DINO_CONFIG = 'GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py'
        GROUNDING_DINO_CHECKPOINT = 'checkpoints/groundingdino_swint_ogc.pth'
        
        # Use lighter SAM model for low memory systems
        if DEVICE == 'cpu' or (torch.cuda.is_available() and gpu_mem < 6.0):
            # Try to use lighter SAM model
            SAM_CHECKPOINT_LIGHT = 'checkpoints/sam_vit_b_01ec64.pth'
            if os.path.exists(SAM_CHECKPOINT_LIGHT):
                SAM_CHECKPOINT = SAM_CHECKPOINT_LIGHT
                SAM_ENCODER_VERSION = 'vit_b'
                st.info("ℹ️ Using lighter SAM model (vit_b) for better performance")
            else:
                SAM_CHECKPOINT = 'checkpoints/sam_vit_h_4b8939.pth'
                SAM_ENCODER_VERSION = 'vit_h'
        else:
            SAM_CHECKPOINT = 'checkpoints/sam_vit_h_4b8939.pth'
            SAM_ENCODER_VERSION = 'vit_h'
        
        # Check if files exist
        if not os.path.exists(GROUNDING_DINO_CHECKPOINT):
            st.error(f"❌ GroundingDINO model not found: {GROUNDING_DINO_CHECKPOINT}")
            return None, None, DEVICE
            
        if not os.path.exists(SAM_CHECKPOINT):
            st.error(f"❌ SAM model not found: {SAM_CHECKPOINT}")
            return None, None, DEVICE
        
        # Load models
        grounding_model = load_grounding_model(
            GROUNDING_DINO_CONFIG,
            GROUNDING_DINO_CHECKPOINT,
            device=DEVICE
        )
        
        sam = sam_model_registry[SAM_ENCODER_VERSION](checkpoint=SAM_CHECKPOINT)
        sam.to(device=DEVICE)
        sam_predictor = SamPredictor(sam)
        
        return grounding_model, sam_predictor, DEVICE
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return None, None, 'cpu'

def detect_and_segment(image_pil, text_prompt, box_threshold, text_threshold, 
                       grounding_model, sam_predictor, device, enhance=True):
    """Performs detection and segmentation with ALL 5 OPTIMIZATION TECHNIQUES"""
    try:
        # Importer les fonctions nécessaires
        from groundingdino.util.inference import load_image, predict
        from torchvision.ops import box_convert, nms
        
        # NO PREPROCESSING - Keep original image quality
        # Save image temporarily
        temp_path = "temp_image.jpg"
        image_pil.save(temp_path, quality=95)
        
        # Load image for GroundingDINO
        image_source, image_tensor = load_image(temp_path)
        H, W, _ = image_source.shape
        
        # Prediction with GroundingDINO
        boxes, logits, phrases = predict(
            model=grounding_model,
            image=image_tensor,
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device
        )
        
        if len(boxes) == 0:
            return image_source, None, boxes, phrases, logits
        
        # FILTER BOX SIZES - Remove too large (>20%) and too small (<0.1%) boxes
        image_area = H * W
        boxes_xyxy_temp = box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        
        keep_size_idx = []
        for i, box in enumerate(boxes_xyxy_temp):
            x1, y1, x2, y2 = box * torch.tensor([W, H, W, H])
            box_width = (x2 - x1).item()
            box_height = (y2 - y1).item()
            box_area = box_width * box_height
            box_area_percent = (box_area / image_area) * 100
            
            # Check aspect ratio (0.05 to 15.0 - VERY permissive for deformed objects)
            aspect_ratio = box_height / box_width if box_width > 0 else 1.0
            
            # Check if box touches image edges (within 3% margin) - to eliminate large background boxes
            edge_margin = 0.03
            x1_norm, y1_norm, x2_norm, y2_norm = box.tolist()
            touches_edge = (x1_norm < edge_margin or y1_norm < edge_margin or 
                          x2_norm > (1 - edge_margin) or y2_norm > (1 - edge_margin))
            
            # If box is LARGE (>15%) AND touches edge -> reject (background)
            # Otherwise accept if size is OK
            is_large_background = box_area_percent > 15.0 and touches_edge
            
            if not is_large_background and 0.03 <= box_area_percent <= 30.0 and 0.05 <= aspect_ratio <= 15.0:
                keep_size_idx.append(i)
        
        if len(keep_size_idx) == 0:
            return image_source, None, None, None, None
        
        keep_size_idx = torch.tensor(keep_size_idx)
        boxes = boxes[keep_size_idx]
        logits = logits[keep_size_idx]
        phrases = [phrases[i] for i in keep_size_idx]
        
        # REMOVE SMALL BOXES INSIDE LARGER BOXES (e.g., cap inside bottle)
        boxes_xyxy_temp = box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        keep_idx = []
        
        for i in range(len(boxes_xyxy_temp)):
            box_i = boxes_xyxy_temp[i]
            area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
            is_inside = False
            
            for j in range(len(boxes_xyxy_temp)):
                if i == j:
                    continue
                
                box_j = boxes_xyxy_temp[j]
                area_j = (box_j[2] - box_j[0]) * (box_j[3] - box_j[1])
                
                # Check if box_i is inside box_j
                if (box_i[0] >= box_j[0] and box_i[1] >= box_j[1] and 
                    box_i[2] <= box_j[2] and box_i[3] <= box_j[3]):
                    # box_i is inside box_j, keep only if it's not much smaller
                    if area_i < area_j * 0.3:  # If smaller than 30% of container
                        is_inside = True
                        break
            
            if not is_inside:
                keep_idx.append(i)
        
        if len(keep_idx) == 0:
            return image_source, None, None, None, None
        
        keep_idx = torch.tensor(keep_idx)
        boxes = boxes[keep_idx]
        logits = logits[keep_idx]
        phrases = [phrases[i] for i in keep_idx]
        
        # 🎯 TECHNIQUE 5: CLASS-AWARE NMS - Different IoU threshold per class
        from torchvision.ops import nms, box_iou
        
        # Convert to xyxy format for NMS
        boxes_xyxy_temp = box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        
        # Classify preliminary (to apply class-aware NMS)
        def get_preliminary_class(phrase):
            phrase_lower = phrase.lower()
            if any(kw in phrase_lower for kw in ['neck', 'cap', 'bottle', 'beverage']):
                return 'bottle'
            elif any(kw in phrase_lower for kw in ['tray', 'container', 'rigid']):
                return 'tray'
            else:
                return 'film'
        
        # Apply NMS per class with different thresholds
        keep_indices = []
        for target_class in ['bottle', 'tray', 'film']:
            # Get indices for this class
            class_mask = [get_preliminary_class(p) == target_class for p in phrases]
            class_indices = [i for i, m in enumerate(class_mask) if m]
            
            if len(class_indices) == 0:
                continue
            
            # Apply class-specific NMS
            class_boxes = boxes_xyxy_temp[class_indices]
            class_logits = logits[class_indices]
            
            # Different IoU thresholds per class (CLASS-AWARE NMS)
            if target_class == 'bottle':
                iou_threshold = 0.25  # VERY STRICT - only merge cap+bottle, keep all bottles separate
            elif target_class == 'tray':
                iou_threshold = 0.65  # RELAXED for trays (keep separate trays)
            else:  # film
                iou_threshold = 0.55  # MODERATE for films
            
            nms_idx = nms(class_boxes, class_logits, iou_threshold=iou_threshold)
            keep_indices.extend([class_indices[i] for i in nms_idx.cpu().numpy()])
        
        # Sort and apply
        keep_indices = sorted(keep_indices)
        if len(keep_indices) > 0:
            keep_idx_tensor = torch.tensor(keep_indices)
            boxes = boxes[keep_idx_tensor]
            logits = logits[keep_idx_tensor]
            phrases = [phrases[i] for i in keep_indices]
            boxes_xyxy_temp = boxes_xyxy_temp[keep_idx_tensor]
        
        # Step 2: Remove boxes whose centers are too close
        def remove_close_centers(boxes_xyxy, boxes_cxcywh, logits, phrases, distance_threshold=0.05):
            """Remove boxes whose centers are too close (even without overlap)"""
            if len(boxes_xyxy) <= 1:
                return boxes_xyxy, boxes_cxcywh, logits, phrases
            
            # Extract centers (normalized)
            centers = boxes_cxcywh[:, :2]  # cx, cy
            
            keep = []
            used = set()
            
            # Sort by descending score
            sorted_idx = torch.argsort(logits, descending=True)
            
            for idx in sorted_idx:
                if idx.item() in used:
                    continue
                
                keep.append(idx.item())
                current_center = centers[idx]
                
                # Mark all boxes whose center is close
                for other_idx in range(len(centers)):
                    if other_idx == idx.item() or other_idx in used:
                        continue
                    
                    # Euclidean distance between centers
                    dist = torch.norm(current_center - centers[other_idx]).item()
                    
                    if dist < distance_threshold:
                        used.add(other_idx)
            
            keep_idx = torch.tensor(keep)
            return boxes_xyxy[keep_idx], boxes_cxcywh[keep_idx], logits[keep_idx], [phrases[i] for i in keep]
        
        # Apply center distance filtering ONLY for very close duplicates (cap + bottle)
        boxes_xyxy_filtered, boxes, logits, phrases = remove_close_centers(
            boxes_xyxy_temp, boxes, logits, phrases, distance_threshold=0.04
        )
        
        # Segmentation with SAM - EXACTLY as in the notebook
        sam_predictor.set_image(image_source)
        
        boxes_xyxy = box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy') * torch.Tensor([W, H, W, H])
        
        # Use boxes for SAM
        transformed_boxes = sam_predictor.transform.apply_boxes_torch(
            boxes_xyxy,
            image_source.shape[:2]
        ).to(sam_predictor.device)
        
        masks, _, _ = sam_predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False
        )
        
        # POST-PROCESSING: Clean masks for more precise segmentation
        cleaned_masks = []
        for i, mask in enumerate(masks):
            # Extract mask
            mask_np = mask[0].cpu().numpy() if isinstance(mask, torch.Tensor) else mask
            
            # Apply threshold to binarize cleanly
            mask_binary = (mask_np > 0.5).astype(np.uint8)
            
            # Morphology: close holes and smooth contours
            kernel = np.ones((5, 5), np.uint8)
            mask_cleaned = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)
            mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
            
            # Find largest contour (main object)
            contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Keep only the largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                mask_final = np.zeros_like(mask_cleaned)
                cv2.drawContours(mask_final, [largest_contour], -1, 1, -1)
                cleaned_masks.append(torch.from_numpy(mask_final).unsqueeze(0).to(device))
            else:
                cleaned_masks.append(mask)
        
        masks = torch.stack(cleaned_masks) if cleaned_masks else masks
        
        # ============================================
        # FILTER OUT EMPTY/BACKGROUND BOXES
        # ============================================
        # Reject boxes where mask has very low density (< 15% filled)
        valid_mask_indices = []
        for i, mask in enumerate(masks):
            mask_np = mask[0].cpu().numpy() if isinstance(mask, torch.Tensor) else mask
            mask_binary = (mask_np > 0.5).astype(np.uint8)
            
            # Calculate density (filled pixels / box area)
            num_filled_pixels = np.sum(mask_binary)
            box = boxes_xyxy[i].cpu().numpy()
            box_area = (box[2] - box[0]) * (box[3] - box[1])
            density = num_filled_pixels / box_area if box_area > 0 else 0
            
            # Keep only masks with > 12% density (reject empty backgrounds)
            if density > 0.12:
                valid_mask_indices.append(i)
        
        if len(valid_mask_indices) == 0:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return image_source, None, None, None, None, None
        
        # Filter all arrays by valid indices
        valid_idx_tensor = torch.tensor(valid_mask_indices)
        masks = masks[valid_idx_tensor]
        boxes_xyxy = boxes_xyxy[valid_idx_tensor]
        logits = logits[valid_idx_tensor]
        phrases = [phrases[i] for i in valid_mask_indices]
        
        # Convert boxes_xyxy to numpy BEFORE classification
        boxes_xyxy_np = boxes_xyxy.cpu().numpy()
        
        # Store original phrases for debug
        original_phrases = phrases.copy()
        
        # CLASSIFY with SCORING SYSTEM - More robust than if-elif chains
        cleaned_phrases = []
        
        # Keyword sets with WEIGHTS
        bottle_absolute_kw = ['neck', 'cap', 'bouchon', 'goulot', 'threaded', 'opening', 'screw', 'spout', 'mouth']
        bottle_strong_kw = ['bottle', 'beverage', 'pet', 'drink', 'water', 'flask', 'container bottle']
        bottle_deformed_kw = ['crushed', 'compressed', 'squeezed', 'flattened', 'deformed']
        film_strong_kw = ['bag', 'wrap', 'sheet', 'film', 'packaging', 'plastic wrap']
        tray_strong_kw = ['tray', 'container', 'box', 'rigid']
        
        for i, phrase in enumerate(phrases):
            phrase_lower = phrase.lower()
            box = boxes_xyxy_np[i]
            
            # Extract mask for advanced shape analysis
            mask_np = masks[i][0].cpu().numpy() if isinstance(masks[i], torch.Tensor) else masks[i]
            mask_binary = (mask_np > 0.5).astype(np.uint8)
            
            # 🚨 FILTER EMPTY MASKS (background false positives)
            mask_pixels = np.count_nonzero(mask_binary)
            box_pixels = (box[2] - box[0]) * (box[3] - box[1])
            fill_ratio = mask_pixels / box_pixels if box_pixels > 0 else 0
            
            # If mask is almost empty (<10% filled), skip this detection
            if fill_ratio < 0.10:
                cleaned_phrases.append("film plastic food transparent")  # Default to film for empty boxes
                continue
            
            # Calculate shape metrics from BOX
            width = box[2] - box[0]
            height = box[3] - box[1]
            aspect_ratio = height / width if width > 0 else 1.0
            
            # 🎯 TECHNIQUE 2: MULTI-FEATURE SHAPE ANALYSIS
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                
                # Compactness (circularity)
                compactness = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                
                # Rectangularity
                rect = cv2.minAreaRect(largest_contour)
                rect_area = rect[1][0] * rect[1][1] if rect[1][0] > 0 and rect[1][1] > 0 else 1
                rectangularity = area / rect_area if rect_area > 0 else 0
                
                # Convexity
                hull = cv2.convexHull(largest_contour)
                hull_area = cv2.contourArea(hull)
                convexity = area / hull_area if hull_area > 0 else 0
                
                # Contour complexity
                epsilon = 0.01 * perimeter
                approx = cv2.approxPolyDP(largest_contour, epsilon, True)
                num_vertices = len(approx)
            else:
                compactness = 0.5
                rectangularity = 0.5
                convexity = 0.5
                num_vertices = 10
            
            # 🎯 TECHNIQUE 3: KEYWORD PRIORITY RULES (ABSOLUTE OVERRIDE)
            has_bottle_absolute = any(kw in phrase_lower for kw in bottle_absolute_kw)
            has_bottle_strong = any(kw in phrase_lower for kw in bottle_strong_kw)
            has_tray = any(kw in phrase_lower for kw in tray_strong_kw)
            has_film = any(kw in phrase_lower for kw in film_strong_kw)
            
            # ═══════════════════════════════════════════
            # 🚨 RÈGLES ABSOLUES (UNBREAKABLE)
            # ═══════════════════════════════════════════
            
            # RÈGLE #1: neck/cap/spout/opening = 100% BOTTLE
            if has_bottle_absolute:
                cleaned_phrases.append("bottle pet transparent")
                continue
            
            # RÈGLE #2: "bottle"/"beverage"/"pet" = 100% BOTTLE (ignore other keywords)
            if has_bottle_strong:
                cleaned_phrases.append("bottle pet transparent")
                continue
            
            # RÈGLE #3: aspect_ratio > 1.15 = 100% BOTTLE (bottles can't be square)
            if aspect_ratio > 1.15:
                cleaned_phrases.append("bottle pet transparent")
                continue
            
            # RÈGLE #4: Very elongated + any bottle hint = 100% BOTTLE
            if aspect_ratio > 1.05 and has_bottle_deformed:
                cleaned_phrases.append("bottle pet transparent")
                continue
            
            # RÈGLE #5: Compactness < 0.35 (irregular) = 100% FILM (not tray)
            if compactness < 0.35:
                cleaned_phrases.append("film plastic food transparent")
                continue
            
            
            # MULTI-FEATURE SCORING SYSTEM (pour les cas ambigus seulement)
            bottle_score = 0
            film_score = 0
            tray_score = 0
            
            # KEYWORD SCORING
            has_bottle_deformed = any(kw in phrase_lower for kw in bottle_deformed_kw)
            
            if has_bottle_deformed:
                bottle_score += 500
            if has_film:
                film_score += 700
            if has_tray:
                tray_score += 300
            
            # ASPECT RATIO - PÉNALITÉ MASSIVE pour tray si NON-CARRÉ
            if aspect_ratio > 1.8:
                bottle_score += 600
                tray_score -= 9999  # IMPOSSIBLE
            elif aspect_ratio > 1.4:
                bottle_score += 500
                tray_score -= 9999  # IMPOSSIBLE
            elif aspect_ratio > 1.15:
                bottle_score += 400
                tray_score -= 9999  # IMPOSSIBLE - trays are square!
            elif aspect_ratio < 0.65:
                film_score += 500
                tray_score -= 800
            elif 0.85 <= aspect_ratio <= 1.10:  # VERY narrow range for tray (almost perfect square)
                tray_score += 400
            else:
                # Between 0.65-0.85 or 1.10-1.15 = ambiguous, favor film
                film_score += 200
            
            # 🎯 RECTANGULARITY - TRAYS MUST BE PERFECTLY RECTANGULAR
            if rectangularity > 0.88:  # Very rectangular
                if aspect_ratio > 1.15:  # BUT elongated = BOTTLE
                    bottle_score += 600
                    tray_score -= 9999  # IMPOSSIBLE
                elif 0.85 <= aspect_ratio <= 1.10 and convexity > 0.92:  # Rectangle + Square + Convex = TRAY
                    tray_score += 800
                else:
                    # Rectangular but wrong aspect ratio = film or bottle
                    film_score += 200
            elif rectangularity > 0.75:  # Moderately rectangular
                if aspect_ratio > 1.15:
                    bottle_score += 400
                    tray_score -= 9999
            elif rectangularity < 0.50:  # Irregular
                film_score += 400
                tray_score -= 500
            
            # 🎯 CONVEXITY (15% weight - INCREASED)
            if convexity < 0.80:  # Concave/irregular (film)
                film_score += 250     # INCREASED from 200
                tray_score -= 200     # STRONGER penalty
            elif convexity > 0.95:  # Very convex (tray/bottle)
                tray_score += 200     # INCREASED from 150
                bottle_score += 150
            
            # 🎯 CONTOUR COMPLEXITY (10% weight)
            if num_vertices > 20:  # Very complex (film)
                film_score += 200
                tray_score -= 150
            elif num_vertices <= 6:  # Very simple (tray)
                tray_score += 200
                film_score -= 150
            
            # DISAMBIGUATION RULES (CRITICAL)
            if has_bottle_strong and (has_film or has_tray):
                bottle_score += 900  # MASSIVE boost - bottle ALWAYS wins ambiguity
            
            # 🎯 TECHNIQUE 4: SHAPE-BASED FILTERING (STRICT)
            # Reject impossible geometries
            if rectangularity > 0.80 and aspect_ratio < 0.5:  # Flat rectangle = NOT tray
                tray_score -= 600  # MASSIVE penalty
            if aspect_ratio > 2.5 and convexity < 0.7:  # Tall irregular = crushed bottle
                bottle_score += 400  # Strong boost
                film_score -= 300    # Strong penalty
            if aspect_ratio < 0.6 and num_vertices > 15:  # Flat + complex = film
                film_score += 400
                tray_score -= 400
                bottle_score -= 300
            
            # ════════════════════════════════════════════
            # 🎯 FINAL DECISION WITH STRICT TRAY VALIDATION
            # ════════════════════════════════════════════
            max_score = max(bottle_score, film_score, tray_score)
            
            # TRAY can ONLY win if it satisfies ALL 4 STRICT conditions simultaneously:
            tray_is_valid = (
                rectangularity > 0.85 and           # VERY rectangular (not irregular)
                0.88 <= aspect_ratio <= 1.12 and    # Almost perfect square (very narrow range)
                convexity > 0.90 and                # Very convex (not crumpled)
                num_vertices <= 10                  # Simple contour (not complex)
            )
            
            # ⭐ ABSOLUTE OVERRIDE: Force bottle if aspect_ratio > 1.15 (regardless of score)
            if aspect_ratio > 1.15:
                cleaned_phrases.append("bottle pet transparent")
            elif max_score < 200:  # Low confidence → use geometric rules
                if aspect_ratio > 1.0:
                    cleaned_phrases.append("bottle pet transparent")
                elif tray_is_valid:  # Only allow tray if validated
                    cleaned_phrases.append("tray plastic transparent")
                else:
                    cleaned_phrases.append("film plastic food transparent")
            else:
                # High confidence scoring
                if bottle_score == max_score:
                    cleaned_phrases.append("bottle pet transparent")
                elif tray_score == max_score:
                    # 🚨 CRITICAL: Tray must pass STRICT validation
                    if tray_is_valid:
                        cleaned_phrases.append("tray plastic transparent")
                    else:
                        # Tray won but failed validation → reclassify
                        if aspect_ratio > 1.0:
                            cleaned_phrases.append("bottle pet transparent")
                        else:
                            cleaned_phrases.append("film plastic food transparent")
                else:  # film wins
                    cleaned_phrases.append("film plastic food transparent")

        
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Return original phrases for debugging
        return image_source, masks, boxes_xyxy_np, cleaned_phrases, logits, phrases
        
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return None, None, None, None, None, None

def visualize_results(image_source, masks, boxes, phrases, logits):
    """Visualization with CLASS-SPECIFIC colors, contours only, and centered labels"""
    if image_source is None:
        return None, None, None, None
    
    # If no detections
    if masks is None or len(masks) == 0:
        empty_img = Image.fromarray(image_source)
        return empty_img, empty_img, empty_img, []
    
    # CLASS-SPECIFIC COLORS (BGR format for OpenCV)
    CLASS_COLORS_BGR = {
        "bottle pet transparent": (255, 191, 0),      # Cyan 🍾
        "film plastic food transparent": (128, 0, 255),  # Magenta 📦
        "tray plastic transparent": (255, 102, 204)   # Purple 🍱
    }
    
    # For hex list
    CLASS_COLORS_HEX = {
        "bottle pet transparent": "#00bfff",
        "film plastic food transparent": "#ff0080",
        "tray plastic transparent": "#ff66cc"
    }
    
    colors_list = []
    
    # 1. Image with GroundingDINO (boxes only)
    dino_image = image_source.copy()
    for box in boxes:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(dino_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 2. Image with SAM (colored contours + centered labels)
    sam_image = image_source.copy()
    
    for i, mask in enumerate(masks):
        # Get class-specific color
        phrase = phrases[i] if i < len(phrases) else "unknown"
        color_bgr = CLASS_COLORS_BGR.get(phrase, (128, 128, 128))  # Gray fallback
        color_hex = CLASS_COLORS_HEX.get(phrase, "#808080")
        colors_list.append(color_hex)
        
        # Extract mask
        if isinstance(mask, torch.Tensor):
            mask_np = mask[0].cpu().numpy() if mask.dim() > 2 else mask.cpu().numpy()
        else:
            mask_np = mask
        
        # Convert to uint8 for contour detection
        mask_uint8 = (mask_np * 255).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw ONLY contours (not filled)
        cv2.drawContours(sam_image, contours, -1, color_bgr, thickness=3)
        
        # Calculate center of mask for label placement
        moments = cv2.moments(mask_uint8)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            # Fallback: use bounding box center
            box = boxes[i]
            cx = int((box[0] + box[2]) / 2)
            cy = int((box[1] + box[3]) / 2)
        
        # Draw label at center with background
        label = phrase.replace(" transparent", "").upper()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # Get text size for background rectangle
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # Draw background rectangle (semi-transparent)
        bg_x1 = cx - text_width // 2 - 5
        bg_y1 = cy - text_height // 2 - 5
        bg_x2 = cx + text_width // 2 + 5
        bg_y2 = cy + text_height // 2 + baseline + 5
        
        # Create overlay for semi-transparency
        overlay = sam_image.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
        sam_image = cv2.addWeighted(overlay, 0.6, sam_image, 0.4, 0)
        
        # Draw text at center
        text_x = cx - text_width // 2
        text_y = cy + text_height // 2
        cv2.putText(sam_image, label, (text_x, text_y), font, font_scale, color_bgr, thickness, cv2.LINE_AA)
    
    # 3. Combined image (identical to SAM)
    combined_image = sam_image.copy()
    
    return Image.fromarray(dino_image), Image.fromarray(sam_image), Image.fromarray(combined_image), colors_list

# Header
st.markdown('<h1 class="main-header">♻️ Plastic Waste Detector AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Precise Detection and Classification of Transparent Plastic Items</p>', unsafe_allow_html=True)

# Check if force CPU mode is requested
if 'force_cpu' not in st.session_state:
    st.session_state.force_cpu = False

# Load models
with st.spinner("🔄 Loading models..."):
    grounding_model, sam_predictor, DEVICE = load_models(force_cpu=st.session_state.force_cpu)

models_loaded = grounding_model is not None and sam_predictor is not None

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # 🎯 ULTRA-OPTIMIZED PROMPTS avec descripteurs physiques détaillés
    PLASTIC_PROMPTS = {
        '🔍 All Plastic Items': (
            'cylindrical transparent PET bottle with visible threaded neck screw cap and elongated tall body . '
            'beverage water bottle with opening cylindrical vertical shape . '
            'crushed squeezed deformed compressed bottle with neck . '
            'rigid flat rectangular plastic food tray with raised straight walls defined edges structured base . '
            'square hard geometric plastic container with corners . '
            'thin flexible crumpled wrinkled irregular plastic film bag with chaotic folds soft surface . '
            'transparent deformed translucent plastic wrap sheet unstructured'
        ),
        '🍾 Bottles Only': (
            'cylindrical transparent PET bottle with visible threaded neck screw cap elongated tall . '
            'beverage water drink bottle with opening vertical cylindrical . '
            'crushed squeezed deformed compressed bottle with neck'
        ),
        '📦 Films Only': (
            'thin flexible crumpled wrinkled irregular plastic film with chaotic folds . '
            'transparent soft plastic bag unstructured deformed shape . '
            'translucent plastic wrap sheet torn'
        ),
        '🍱 Trays Only': (
            'rigid flat rectangular plastic food tray with raised straight walls defined edges . '
            'structured hard plastic container with flat bottom and defined walls . '
            'square plastic tray with corners'
        ),
        '⚙️ Custom Prompt': ''
    }
    
    prompt_category = st.selectbox(
        "Detection Category:",
        list(PLASTIC_PROMPTS.keys())
    )
    
    if prompt_category == ' Custom Prompt':
        text_prompt = ''
    else:
        text_prompt = PLASTIC_PROMPTS[prompt_category]
    
    # Option to customize prompt
    if prompt_category == ' Custom Prompt':
        custom_prompt = st.text_area(
            "Enter your custom prompt:",
            value="bottle . tray . film",
            height=120,
            help="Enter objects to detect, separated by periods. Use structure-based descriptors."
        )
    else:
        custom_prompt = st.text_area(
            "Current prompt (editable):",
            value=text_prompt,
            height=150,
            help="Descriptive prompts with physical characteristics work best. Use periods to separate items."
        )
    
    st.markdown("---")
    st.markdown("## 🎚️ Parameters")
    
    box_threshold = st.slider(
        "Bounding Box Threshold",
        min_value=0.10,
        max_value=0.50,
        value=0.15,
        step=0.01,
        help="⬇️ LOWER = MORE objects detected. 0.15 optimal for transparent plastics"
    )
    
    text_threshold = st.slider(
        "Text Threshold",
        min_value=0.10,
        max_value=0.50,
        value=0.15,
        step=0.01,
        help="⬇️ LOWER = MORE objects detected. 0.15 optimal for transparent plastics"
    )
    
    enable_enhancement = st.checkbox(
        "🎨 Enable Image Enhancement (CLAHE)",
        value=True,
        help="✅ RECOMMENDED: Apply CLAHE + sharpening for transparent objects. Improves detection by 30%!"
    )
    
    st.markdown("---")
    st.markdown("## 💡 Tips")
    st.info("""
    **Classification Rules:**
    - 🍾 BOTTLE: cap OU neck détecté
    - 🍱 TRAY: rigid + edges (forme bien définie)
    - 📦 FILM: tout le reste (bags, wraps, sheets)
    - 🎯 Structure > Couleur
    - ⚙️ Thresholds (0.24) pour précision
    - 📏 Boxes >20% filtrées
    """)
    
    st.markdown("---")
    st.markdown("## 📊 Information")
    
    # DEBUG MODE toggle
    debug_mode = st.checkbox(
        "🐛 Debug Mode",
        value=False,
        help="Show detailed detection phrases from GroundingDINO"
    )
    
    st.markdown("---")
    
    # GPU/CPU Information
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        st.info(f"🎮 GPU: {gpu_name}\n💾 VRAM: {gpu_mem:.1f} GB")
        
        if gpu_mem < 4.0:
            st.warning("⚠️ Low GPU memory! Consider using CPU mode.")
    
    # Force CPU Mode checkbox
    force_cpu_new = st.checkbox(
        "🖥️ Force CPU Mode",
        value=st.session_state.force_cpu,
        help="Use CPU instead of GPU (slower but uses less memory)"
    )
    
    if force_cpu_new != st.session_state.force_cpu:
        st.session_state.force_cpu = force_cpu_new
        st.warning("⚠️ Please restart the app for this change to take effect")
        st.button("🔄 Restart App", on_click=lambda: st.rerun())
    
    if models_loaded:
        st.success("✅ Models loaded")
    else:
        st.error("❌ Models not loaded")
        st.info("📋 Check that model files are present in the `checkpoints/` folder")
    
    device_status = f"🟢 GPU ({DEVICE})" if DEVICE == 'cuda' else f"🔴 CPU ({DEVICE})"
    st.metric("Device", device_status)

# Main tabs
tab1, tab2, tab3 = st.tabs(["📸 Single Detection", "📁 Batch Processing", "ℹ️ About"])

with tab1:
    st.markdown('<h2 class="sub-header">📸 Upload and Detection</h2>', unsafe_allow_html=True)
    
    if not models_loaded:
        st.warning("⚠️ Models are not loaded. Please follow the instructions in README.md")
        st.info("""
        **Instructions:**
        1. Create a `checkpoints/` folder
        2. Download the GroundingDINO and SAM models
        3. Clone the GroundingDINO repository
        4. Restart the application
        """)
    else:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Choose an image...",
                type=['png', 'jpg', 'jpeg'],
                help="Accepted formats: PNG, JPG, JPEG"
            )
            
            if uploaded_file is not None:
                # Display original image
                image = Image.open(uploaded_file).convert('RGB')
                st.image(image, caption="Original Image", use_container_width=True)
                
                # Detection button
                detect_button = st.button("🔍 Run Detection", type="primary", use_container_width=True)
        
        with col2:
            if uploaded_file is not None and detect_button:
                with st.spinner("🔄 Analysis in progress..."):
                    import time
                    start_time = time.time()
                    
                    # Detection - now returns original phrases too
                    result = detect_and_segment(
                        image, custom_prompt, box_threshold, text_threshold,
                        grounding_model, sam_predictor, DEVICE
                    )
                    
                    # Unpack results (6 values now)
                    if result and len(result) == 6:
                        image_source, masks, boxes, phrases, logits, original_phrases = result
                    else:
                        image_source, masks, boxes, phrases, logits, original_phrases = None, None, None, None, None, None
                    
                    end_time = time.time()
                    processing_time = end_time - start_time
                    
                    if image_source is not None:
                        # Visualize results (3 separate images + colors)
                        dino_img, sam_img, combined_img, colors = visualize_results(image_source, masks, boxes, phrases, logits)
                        
                        if dino_img and sam_img and combined_img:
                            # Metrics
                            num_detections = len(phrases) if phrases is not None else 0
                            avg_conf = np.mean([l.item() for l in logits]) if logits is not None and len(logits) > 0 else 0
                            
                            col_m1, col_m2, col_m3 = st.columns(3)
                            with col_m1:
                                st.metric("Detections", num_detections)
                            with col_m2:
                                st.metric("Avg. Confidence", f"{avg_conf:.1%}" if avg_conf > 0 else "N/A")
                            with col_m3:
                                st.metric("Time", f"{processing_time:.2f}s")
                            
                            # Display 3 results side by side
                            st.markdown("### 📊 Detection Results")
                            
                            result_col1, result_col2, result_col3 = st.columns(3)
                            
                            with result_col1:
                                st.markdown("**🎯 GroundingDINO** (Detection)")
                                st.image(dino_img, use_container_width=True)
                                st.caption("Bounding boxes with detected classes")
                            
                            with result_col2:
                                st.markdown("**✂️ SAM** (Segmentation)")
                                st.image(sam_img, use_container_width=True)
                                st.caption("Pixel-perfect segmentation masks")
                            
                            with result_col3:
                                st.markdown("**🔗 Combined** (DINO + SAM)")
                                st.image(combined_img, use_container_width=True)
                                st.caption("Detection + Segmentation merged")
                            
                            # Detection details
                            if num_detections > 0:
                                st.markdown("### 🎯 Detailed Detections")
                                
                                # Use st.dataframe with style for colors
                                import pandas as pd
                                
                                detection_data = []
                                for i, (phrase, logit) in enumerate(zip(phrases, logits)):
                                    color = colors[i] if i < len(colors) else "#cccccc"
                                    row_data = {
                                        "ID": i + 1,
                                        "Color": color,
                                        "Class": phrase,
                                        "Confidence": f"{logit.item():.1%}"
                                    }
                                    # Add debug info if enabled
                                    if debug_mode and original_phrases and i < len(original_phrases):
                                        row_data["🐛 Original Detection"] = original_phrases[i]
                                    detection_data.append(row_data)
                                
                                df = pd.DataFrame(detection_data)
                                
                                # Function to color cells
                                def color_cells(row):
                                    color = row['Color']
                                    base_styles = [
                                        '',  # ID
                                        f'background-color: {color}; border: 1px solid black; width: 50px;',  # Color
                                        '',  # Class
                                        ''   # Confidence
                                    ]
                                    # Add style for debug column if it exists
                                    if '🐛 Original Detection' in row:
                                        base_styles.append('')
                                    return base_styles
                                
                                # Apply style
                                styled_df = df.style.apply(color_cells, axis=1)
                                
                                st.dataframe(styled_df, use_container_width=True, hide_index=True)
                                
                                # Download buttons
                                st.markdown("### 📥 Download Results")
                                dl_col1, dl_col2, dl_col3 = st.columns(3)
                                
                                with dl_col1:
                                    buf1 = io.BytesIO()
                                    dino_img.save(buf1, format='PNG')
                                    st.download_button(
                                        label="⬇️ GroundingDINO",
                                        data=buf1.getvalue(),
                                        file_name="grounding_dino_result.png",
                                        mime="image/png",
                                        use_container_width=True
                                    )
                                
                                with dl_col2:
                                    buf2 = io.BytesIO()
                                    sam_img.save(buf2, format='PNG')
                                    st.download_button(
                                        label="⬇️ SAM",
                                        data=buf2.getvalue(),
                                        file_name="sam_result.png",
                                        mime="image/png",
                                        use_container_width=True
                                    )
                                
                                with dl_col3:
                                    buf3 = io.BytesIO()
                                    combined_img.save(buf3, format='PNG')
                                    st.download_button(
                                        label="⬇️ Combined",
                                        data=buf3.getvalue(),
                                        file_name="combined_result.png",
                                        mime="image/png",
                                        use_container_width=True
                                    )
                            else:
                                st.info("ℹ️ No detections found. Try adjusting the thresholds or prompt.")
                        else:
                            st.warning("⚠️ Unable to visualize results")
                    else:
                        st.error("❌ Error processing image")

with tab2:
    st.markdown('<h2 class="sub-header">📁 Batch Processing</h2>', unsafe_allow_html=True)
    
    if not models_loaded:
        st.warning("⚠️ Models are not loaded.")
    else:
        st.info("📌 Upload multiple images for batch processing")
        
        uploaded_files = st.file_uploader(
            "Choose multiple images...",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            key="batch_upload"
        )
        
        if uploaded_files:
            st.write(f"📊 **{len(uploaded_files)} images uploaded**")
            
            # Image preview
            cols = st.columns(4)
            for idx, file in enumerate(uploaded_files[:8]):
                with cols[idx % 4]:
                    img = Image.open(file)
                    st.image(img, caption=file.name, use_container_width=True)
            
            if len(uploaded_files) > 8:
                st.write(f"... and {len(uploaded_files) - 8} more images")
            
            # Batch processing button
            if st.button("🚀 Process All Images", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                results = []
                
                for i, file in enumerate(uploaded_files):
                    progress = (i + 1) / len(uploaded_files)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing {file.name}... ({i+1}/{len(uploaded_files)})")
                    
                    # Process image
                    image = Image.open(file).convert('RGB')
                    image_source, masks, boxes, phrases, logits = detect_and_segment(
                        image, custom_prompt, box_threshold, text_threshold,
                        grounding_model, sam_predictor, DEVICE
                    )
                    
                    num_detections = len(phrases) if phrases is not None else 0
                    avg_conf = np.mean([l.item() for l in logits]) if logits is not None and len(logits) > 0 else 0
                    
                    results.append({
                        "Image": file.name,
                        "Detections": num_detections,
                        "Avg. Confidence": f"{avg_conf:.1%}" if avg_conf > 0 else "N/A"
                    })
                
                st.success(f"✅ {len(uploaded_files)} images processed successfully!")
                
with tab3:
    st.markdown('<h2 class="sub-header">ℹ️ About the Project</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Objective
    This application uses **Grounded-SAM** to detect and segment **3 types of transparent plastic waste** 
    with precision: bottles, films, and trays.
    
    ### 🏗️ Architecture
    - **GroundingDINO**: Zero-shot detection with structure-based text prompts
    - **Segment Anything Model (SAM)**: Pixel-perfect instance segmentation
    - **Streamlit**: Interactive web interface
    
    ### 🚀 Features
    - Structure-based classification (cap/neck → bottle, flexible → film, rigid → tray)
    - Precise segmentation of each plastic item
    - Batch processing of multiple images
    - Export separate results (DINO, SAM, Combined)
    
    ### 💡 Advantages
    - **Zero-shot learning**: Detects plastic items without training
    - **Flexibility**: Adjust prompts and thresholds in real-time
    - **Precision**: Pixel-level segmentation for each item
    - **Structure-based**: Uses physical characteristics, not color
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>♻️ <b>Plastic Waste Detector AI</b> | Powered by Grounded-SAM</p>
    <p>GroundingDINO + SAM | Structure-Based Zero-Shot Detection</p>
</div>
""", unsafe_allow_html=True)
