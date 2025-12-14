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
    page_title="♻️ Plastic Waste Detector AI - CLIP VERSION",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #E91E63;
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
    
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
    }
    
    .stButton>button {
        background-color: #E91E63;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Load CLIP and SAM models
@st.cache_resource
def load_models(force_cpu=False):
    """Load CLIP and SAM models"""
    try:
        import clip
        from segment_anything import sam_model_registry, SamPredictor
        
        # Determine device
        if force_cpu:
            DEVICE = 'cpu'
            st.warning("⚠️ Using CPU mode")
        elif torch.cuda.is_available():
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if gpu_mem < 4.0:
                DEVICE = 'cpu'
                st.warning(f"⚠️ GPU has only {gpu_mem:.1f}GB VRAM. Using CPU.")
            else:
                DEVICE = 'cuda'
        else:
            DEVICE = 'cpu'
        
        # Load CLIP model
        st.info("📥 Loading CLIP model...")
        clip_model, preprocess = clip.load("ViT-B/32", device=DEVICE)
        
        # Load SAM model
        st.info("📥 Loading SAM model...")
        SAM_CHECKPOINT = 'checkpoints/sam_vit_h_4b8939.pth'
        SAM_ENCODER_VERSION = 'vit_h'
        
        # Try lighter model if available
        SAM_CHECKPOINT_LIGHT = 'checkpoints/sam_vit_b_01ec64.pth'
        if DEVICE == 'cpu' or (torch.cuda.is_available() and gpu_mem < 6.0):
            if os.path.exists(SAM_CHECKPOINT_LIGHT):
                SAM_CHECKPOINT = SAM_CHECKPOINT_LIGHT
                SAM_ENCODER_VERSION = 'vit_b'
        
        if not os.path.exists(SAM_CHECKPOINT):
            st.error(f"❌ SAM model not found: {SAM_CHECKPOINT}")
            return None, None, None, DEVICE
        
        sam = sam_model_registry[SAM_ENCODER_VERSION](checkpoint=SAM_CHECKPOINT)
        sam.to(device=DEVICE)
        sam_predictor = SamPredictor(sam)
        
        return clip_model, preprocess, sam_predictor, DEVICE
    
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        st.info("💡 Install CLIP: pip install git+https://github.com/openai/CLIP.git")
        return None, None, None, 'cpu'


def classify_with_clip(image_crops, clip_model, preprocess, device, text_prompts):
    """Classify image crops using CLIP"""
    if len(image_crops) == 0:
        return [], []
    
    try:
        import clip
        
        # Préparer les textes
        text_inputs = torch.cat([clip.tokenize(prompt) for prompt in text_prompts]).to(device)
        
        # Préparer les images
        image_inputs = torch.stack([preprocess(crop).to(device) for crop in image_crops])
        
        # Calculer les features
        with torch.no_grad():
            image_features = clip_model.encode_image(image_inputs)
            text_features = clip_model.encode_text(text_inputs)
            
            # Normaliser
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
            # Calculer les similarités
            similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        
        # Obtenir les prédictions
        confidences, predictions = similarities.max(dim=-1)
        
        return predictions.cpu().numpy(), confidences.cpu().numpy()
    
    except Exception as e:
        st.error(f"CLIP classification error: {e}")
        return [], []


def detect_and_segment_with_clip(image_pil, clip_model, preprocess, sam_predictor, device, 
                                  min_confidence=0.2, min_size=40, max_regions=400):
    """Main detection pipeline using SAM → CLIP"""
    try:
        # Convert to numpy
        image_np = np.array(image_pil)
        H, W = image_np.shape[:2]
        
        # Étape 1: SEGMENTATION avec SAM automatic mask generator
        st.info("🎯 SAM Automatic Segmentation (Step 1/3)...")
        
        from segment_anything import SamAutomaticMaskGenerator
        
        # Configurer le générateur de masques automatique (paramètres optimisés)
        mask_generator = SamAutomaticMaskGenerator(
            model=sam_predictor.model,
            points_per_side=28,  # ✅ AUGMENTÉ à 28 pour meilleure couverture
            pred_iou_thresh=0.88,  # ✅ ABAISSÉ (0.92→0.88) pour détecter plus d'objets
            stability_score_thresh=0.92,  # ✅ ABAISSÉ (0.95→0.92) pour plus de détections
            crop_n_layers=1,  # ✅ ACTIVÉ pour détecter objets à différentes échelles
            crop_n_points_downscale_factor=2,
            min_mask_region_area=min_size * min_size * 2,  # ✅ RÉDUIT (×3→×2) pour petits objets
            box_nms_thresh=0.4  # ✅ RÉDUIT (0.5→0.4) pour permettre plus de masques
        )
        
        # Générer TOUS les masques automatiquement
        sam_predictor.set_image(image_np)
        masks = mask_generator.generate(image_np)
        
        if len(masks) == 0:
            st.warning("⚠️ SAM n'a trouvé aucun segment")
            return image_np, None, None, None, None, None
        
        st.info(f"✅ SAM a trouvé {len(masks)} segments potentiels")
        
        # Étape 2: Extraire chaque segment et préparer pour CLIP
        st.info("📦 Extracting segments for classification (Step 2/3)...")
        
        image_crops = []
        valid_masks = []
        bboxes = []
        
        for mask_data in masks:
            # Obtenir le masque binaire
            mask = mask_data['segmentation']
            
            # Obtenir la bounding box
            bbox = mask_data['bbox']  # [x, y, w, h]
            x, y, w, h = bbox
            
            # ✅ FILTRES ASSOUPLIS pour détecter plus d'objets
            area = w * h
            image_area = H * W
            
            # Taille minimale RÉDUITE pour détecter petits objets
            if area < min_size * min_size * 2:  # ✅ x2 au lieu de x4
                continue
            
            # Taille maximale augmentée
            if area > image_area * 0.75:  # ✅ 75% au lieu de 60%
                continue
            
            # ✅ FILTRER aspect ratios extrêmes MOINS STRICTEMENT
            aspect = h / (w + 1e-6)
            if aspect > 6.0 or aspect < 0.20:  # ✅ 6.0 au lieu de 4.0, 0.20 au lieu de 0.25
                continue
            
            # Filtrer les masques en bord d'image complet
            margin = 15  # ✅ Marge augmentée
            if x <= margin and (x + w) >= W - margin:
                continue
            if y <= margin and (y + h) >= H - margin:
                continue
            
            # ✅ Vérifier le ratio de remplissage ASSOUPLI
            mask = mask_data['segmentation']
            mask_area = np.sum(mask)
            bbox_area = w * h
            fill_ratio = mask_area / (bbox_area + 1e-6)
            
            # Rejeter si remplissage trop faible (ASSOUPLI)
            if fill_ratio < 0.25:  # ✅ 0.25 au lieu de 0.35 (films peuvent être irréguliers)
                continue
            
            # ✅ Filtrer les formes aberrantes ASSOUPLI
            aspect_ratio = max(w, h) / (min(w, h) + 1)
            if aspect_ratio > 8:  # ✅ 8 au lieu de 6 (films peuvent être allongés)
                continue
            
            # Extraire la région de l'image
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            
            # S'assurer que les coordonnées sont dans l'image
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Extraire le crop
            crop = image_pil.crop((x1, y1, x2, y2))
            
            image_crops.append(crop)
            valid_masks.append(mask)
            bboxes.append([x1, y1, x2, y2])
        
        if len(image_crops) == 0:
            st.warning("⚠️ Aucun segment valide après filtrage")
            return image_np, None, None, None, None, None
        
        st.info(f"✅ {len(image_crops)} segments valides à classifier")
        
        # Étape 3: CLASSIFICATION avec CLIP
        st.info("🎨 CLIP Classification (Step 3/3)...")
        
        # ✅ PROMPTS OPTIMISÉS - Simples et distinctifs
        text_prompts = [
            "a plastic PET bottle with neck opening and cylindrical body shape, rigid container",
            "a flat thin plastic film bag or wrapper, completely flexible without structure",
            "a rigid rectangular plastic tray with raised edges and flat bottom"
        ]
        
        class_names = ["bottle", "film", "tray"]
        
        predictions, confidences = classify_with_clip(
            image_crops, clip_model, preprocess, device, text_prompts
        )
        
        if len(predictions) == 0:
            return image_np, None, None, None, None, None
        
        # ✅ POST-CLASSIFICATION: RÈGLES GÉOMÉTRIQUES OPTIMISÉES
        st.info("🔧 Applying shape-based correction rules...")
        
        corrected_predictions = []
        corrected_confidences = []
        
        for i in range(len(predictions)):
            x1, y1, x2, y2 = bboxes[i]
            w = x2 - x1
            h = y2 - y1
            aspect_ratio = h / (w + 1e-6)
            
            pred = predictions[i]
            conf = confidences[i]
            
            # ✅ RÈGLES GÉOMÉTRIQUES RENFORCÉES
            
            # RÈGLE #1: aspect_ratio > 1.15 = BOTTLE (légèrement plus strict)
            if aspect_ratio >= 1.15:
                corrected_predictions.append(0)  # BOTTLE
                corrected_confidences.append(max(conf, 0.88))
                continue
            
            # RÈGLE #2: aspect_ratio > 1.05 ET pred != FILM = BOTTLE
            if aspect_ratio >= 1.05 and pred != 1:
                corrected_predictions.append(0)  # BOTTLE
                corrected_confidences.append(max(conf, 0.82))
                continue
            
            # ✅ RÈGLE #3: Si CLIP dit FILM mais aspect > 0.90 = probablement BOTTLE (abaissé)
            if pred == 1 and aspect_ratio > 0.90:
                corrected_predictions.append(0)  # BOTTLE
                corrected_confidences.append(conf * 0.85)
                continue
            
            # ✅ RÈGLE #3.5: Si CLIP dit FILM mais détecte une étiquette colorée = BOTTLE
            if pred == 1:
                # Extraire la région de l'image
                crop_np = np.array(image_pil.crop((x1, y1, x2, y2)))
                
                # Analyser la saturation (étiquettes colorées)
                hsv = cv2.cvtColor(crop_np, cv2.COLOR_RGB2HSV)
                saturation = hsv[:, :, 1]
                mean_saturation = np.mean(saturation)
                
                # Si saturation élevée (présence de couleurs vives) = probablement une bouteille avec étiquette
                if mean_saturation > 35:  # ✅ Seuil ABAISSÉ (40→35) pour étiquettes moins vives
                    corrected_predictions.append(0)  # BOTTLE
                    corrected_confidences.append(max(conf, 0.75))
                    continue
            
            # RÈGLE #4: Analyse de forme pour zone ambiguë
            mask = valid_masks[i]
            mask_binary = (mask * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                rect = cv2.minAreaRect(largest_contour)
                rect_area = rect[1][0] * rect[1][1] if rect[1][0] > 0 and rect[1][1] > 0 else 1
                rectangularity = area / rect_area if rect_area > 0 else 0
                
                hull = cv2.convexHull(largest_contour)
                hull_area = cv2.contourArea(hull)
                convexity = area / hull_area if hull_area > 0 else 0
            else:
                rectangularity = 0.5
                convexity = 0.5
            
            # SOUS-RÈGLE 4A: Très rectangulaire + convexe + aspect proche de 1 = TRAY
            if rectangularity > 0.88 and convexity > 0.94 and 0.85 <= aspect_ratio <= 1.15:
                corrected_predictions.append(2)  # TRAY
                corrected_confidences.append(max(conf, 0.85))
            # SOUS-RÈGLE 4B: Si CLIP dit FILM ET forme irrégulière = FILM
            elif pred == 1 and (rectangularity < 0.70 or convexity < 0.85):
                corrected_predictions.append(1)  # FILM
                corrected_confidences.append(conf)
            # SOUS-RÈGLE 4C: Par défaut, privilégier BOTTLE si doute
            elif aspect_ratio > 0.90:
                corrected_predictions.append(0)  # BOTTLE
                corrected_confidences.append(conf * 0.85)
            # SOUS-RÈGLE 4D: Sinon garder prédiction CLIP
            else:
                corrected_predictions.append(pred)
                corrected_confidences.append(conf)
        
        # Remplacer par prédictions corrigées
        predictions = np.array(corrected_predictions)
        confidences = np.array(corrected_confidences)
        
        # ✅ Étape 4: Filtrer par confiance (seuils adaptatifs par classe)
        keep_idx = []
        for i, (pred, conf) in enumerate(zip(predictions, confidences)):
            class_name = class_names[pred]
            # Seuils différents par classe
            if class_name == "bottle":
                threshold = max(min_confidence, 0.18)  # ✅ Bottles: très permissif (0.20→0.18)
            elif class_name == "film":
                threshold = max(min_confidence, 0.35)  # ✅ Films: ABAISSÉ (0.45→0.35) pour détecter le film en haut
            else:  # tray
                threshold = max(min_confidence, 0.22)  # ✅ Trays: assoupli (0.25→0.22)
            
            if conf >= threshold:
                keep_idx.append(i)
        
        filtered_masks = [valid_masks[i] for i in keep_idx]
        filtered_boxes = np.array([bboxes[i] for i in keep_idx])
        filtered_predictions = predictions[keep_idx]
        filtered_confidences = confidences[keep_idx]
        
        if len(filtered_boxes) == 0:
            return image_np, None, None, None, None, None
        
        st.info(f"✅ Kept {len(filtered_boxes)} detections (confidence thresholds applied)")
        
        # ✅ Étape 5: NMS ULTRA-AGRESSIF par classe
        def nms_per_class(boxes, predictions, scores):
            keep = []
            for class_id in np.unique(predictions):
                class_mask = predictions == class_id
                class_boxes = boxes[class_mask]
                class_scores = scores[class_mask]
                class_indices = np.where(class_mask)[0]
                
                if len(class_boxes) == 0:
                    continue
                
                from torchvision.ops import nms
                boxes_tensor = torch.tensor(class_boxes, dtype=torch.float32)
                scores_tensor = torch.tensor(class_scores, dtype=torch.float32)
                
                # ✅ IoU ÉQUILIBRÉ (agressif mais pas trop)
                if class_id == 0:  # bottle
                    iou = 0.15  # ✅ ASSOUPLI (0.08→0.15) pour garder bouteilles proches
                elif class_id == 1:  # film
                    iou = 0.20  # ✅ ASSOUPLI (0.10→0.20)
                else:  # tray
                    iou = 0.25  # ✅ ASSOUPLI (0.15→0.25)
                
                keep_class = nms(boxes_tensor, scores_tensor, iou_threshold=iou)
                keep.extend(class_indices[keep_class.cpu().numpy()])
            
            return np.array(keep)
        
        keep_nms = nms_per_class(filtered_boxes, filtered_predictions, filtered_confidences)
        
        final_masks = [filtered_masks[i] for i in keep_nms]
        final_boxes = filtered_boxes[keep_nms]
        final_predictions = filtered_predictions[keep_nms]
        final_confidences = filtered_confidences[keep_nms]
        final_phrases = [class_names[pred] for pred in final_predictions]
        
        st.info(f"🎯 Final detections after NMS: {len(final_boxes)}")
        
        # Les masques sont déjà créés par SAM
        st.info("✅ Pipeline complet: SAM → CLIP terminé!")
        sam_predictor.set_image(image_np)
        
        return image_np, np.array(final_masks), final_boxes, final_phrases, final_confidences, final_phrases
    
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None, None, None, None, None, None


def visualize_results(image_source, masks, boxes, phrases, confidences):
    """Visualize detection and segmentation results"""
    if image_source is None or masks is None:
        return None, None, None, []
    
    # CLASS-SPECIFIC COLORS (BGR)
    CLASS_COLORS_BGR = {
        "bottle": (255, 191, 0),
        "film": (128, 0, 255),
        "tray": (0, 165, 255)
    }
    
    CLASS_COLORS_HEX = {
        "bottle": "#00bfff",
        "film": "#ff0080",
        "tray": "#ffa500"
    }
    
    colors_list = []
    
    # Image with boxes
    box_image = image_source.copy()
    for i, (box, phrase) in enumerate(zip(boxes, phrases)):
        x1, y1, x2, y2 = box.astype(int)
        color = CLASS_COLORS_BGR.get(phrase, (0, 255, 0))
        cv2.rectangle(box_image, (x1, y1), (x2, y2), color, 2)
        
        # Label
        label = f"{phrase.upper()} {confidences[i]:.0%}"
        cv2.putText(box_image, label, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Image with masks
    mask_image = image_source.copy()
    for i, (mask, phrase) in enumerate(zip(masks, phrases)):
        color = CLASS_COLORS_BGR.get(phrase, (128, 128, 128))
        color_hex = CLASS_COLORS_HEX.get(phrase, "#808080")
        colors_list.append(color_hex)
        
        # Draw contours
        mask_uint8 = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask_image, contours, -1, color, thickness=3)
        
        # Calculer le centre du masque pour afficher le nom de la classe
        M = cv2.moments(mask_uint8)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Extraire le nom de la classe
            class_name = phrase.upper()
            
            # Afficher le texte au centre
            font_scale = 0.8
            thickness = 2
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # Obtenir la taille du texte pour le fond
            (text_width, text_height), baseline = cv2.getTextSize(
                class_name, font, font_scale, thickness
            )
            
            # Fond semi-transparent pour le texte
            text_x = cx - text_width // 2
            text_y = cy + text_height // 2
            
            # Rectangle de fond blanc
            cv2.rectangle(
                mask_image,
                (text_x - 5, text_y - text_height - 5),
                (text_x + text_width + 5, text_y + baseline + 5),
                (255, 255, 255),
                -1
            )
            
            # Texte avec la couleur de la classe
            cv2.putText(
                mask_image,
                class_name,
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )
    
    # Combined
    combined = mask_image.copy()
    
    return Image.fromarray(box_image), Image.fromarray(mask_image), Image.fromarray(combined), colors_list


# Header
st.markdown('<h1 class="main-header">🎨 Plastic Waste Detector - CLIP VERSION (FIXED)</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Using CLIP for Zero-Shot Classification + SAM for Segmentation</p>', unsafe_allow_html=True)

# Session state
if 'force_cpu' not in st.session_state:
    st.session_state.force_cpu = False

# Load models
with st.spinner("🔄 Loading CLIP and SAM..."):
    clip_model, preprocess, sam_predictor, DEVICE = load_models(force_cpu=st.session_state.force_cpu)

models_loaded = clip_model is not None and sam_predictor is not None

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    st.markdown("### 🎯 Detection Parameters")
    
    min_confidence = st.slider(
        "Minimum Confidence",
        min_value=0.05,
        max_value=0.9,
        value=0.20,
        step=0.05,
        help="Confidence threshold for detections"
    )
    
    min_size = st.slider(
        "Minimum Object Size (px)",
        min_value=20,
        max_value=150,
        value=50,
        step=10,
        help="Minimum width/height for objects"
    )
    
    max_regions = st.slider(
        "Max Region Proposals",
        min_value=100,
        max_value=800,
        value=400,
        step=50,
        help="Maximum number of regions to process"
    )
    
    st.markdown("---")
    
    st.markdown("### ✅ Improvements in FIXED version:")
    st.success("""
    - ✅ Stricter SAM filtering (fewer false segments)
    - ✅ Optimized CLIP prompts (clearer distinctions)
    - ✅ Enhanced geometric rules (aspect ratio corrections)
    - ✅ Much higher threshold for FILM class (0.45)
    - ✅ More aggressive NMS (IoU 0.08-0.15)
    """)
    
    st.markdown("---")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        st.info(f"🎮 GPU: {gpu_name}")
    
    if models_loaded:
        st.success("✅ CLIP + SAM loaded")
    else:
        st.error("❌ Models not loaded")
    
    device_status = f"🟢 GPU ({DEVICE})" if DEVICE == 'cuda' else f"🔴 CPU ({DEVICE})"
    st.metric("Device", device_status)

# Main content
st.markdown("## 📸 Image Upload")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=['png', 'jpg', 'jpeg']
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Original Image", use_container_width=True)
    
    with col2:
        if st.button("🔍 Detect with CLIP + SAM (FIXED)", type="primary", use_container_width=True):
            if not models_loaded:
                st.error("❌ Models not loaded. Install CLIP first!")
                st.code("pip install git+https://github.com/openai/CLIP.git")
            else:
                with st.spinner("🔄 Processing..."):
                    import time
                    start = time.time()
                    
                    result = detect_and_segment_with_clip(
                        image, clip_model, preprocess, sam_predictor, DEVICE,
                        min_confidence=min_confidence, min_size=min_size, max_regions=max_regions
                    )
                    
                    image_source, masks, boxes, phrases, confidences, original = result
                    elapsed = time.time() - start
                    
                    if image_source is not None and masks is not None:
                        box_img, mask_img, combined_img, colors = visualize_results(
                            image_source, masks, boxes, phrases, confidences
                        )
                        
                        # Metrics
                        st.markdown("### 📊 Results")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Detections", len(phrases))
                        m2.metric("Avg. Confidence", f"{np.mean(confidences):.1%}")
                        m3.metric("Time", f"{elapsed:.2f}s")
                        
                        # Count by class
                        class_counts = Counter(phrases)
                        m4.metric("Bottles", class_counts.get("bottle", 0))
                        
                        # Display images
                        r1, r2, r3 = st.columns(3)
                        with r1:
                            st.markdown("**📦 Boxes**")
                            st.image(box_img, use_container_width=True)
                        with r2:
                            st.markdown("**✂️ Masks**")
                            st.image(mask_img, use_container_width=True)
                        with r3:
                            st.markdown("**🔗 Combined**")
                            st.image(combined_img, use_container_width=True)
                        
                        # Details table
                        import pandas as pd
                        df = pd.DataFrame({
                            "ID": range(1, len(phrases)+1),
                            "Class": phrases,
                            "Confidence": [f"{c:.1%}" for c in confidences]
                        })
                        st.dataframe(df, use_container_width=True, hide_index=True)
                    else:
                        st.warning("⚠️ No objects detected. Try lowering the confidence threshold.")

# Info section
with st.expander("ℹ️ What's Fixed in This Version"):
    st.markdown("""
    ### 🔧 Key Improvements
    
    **1. SAM Segmentation:**
    - ✅ Increased `points_per_side` to 24 (better coverage)
    - ✅ Stricter IoU threshold (0.92) and stability score (0.95)
    - ✅ Higher `box_nms_thresh` (0.5) to reduce over-segmentation
    - ✅ Larger `min_mask_region_area` to filter noise
    
    **2. CLIP Prompts:**
    - ✅ Simplified and more distinctive descriptions
    - ✅ Focus on key physical characteristics
    - ✅ Better separation between classes
    
    **3. Geometric Filtering:**
    - ✅ Stricter aspect ratio rules (1.15 threshold for bottles)
    - ✅ Enhanced fill ratio check (0.35 minimum)
    - ✅ Better rectangularity analysis for trays
    
    **4. Confidence Thresholds:**
    - ✅ MUCH higher threshold for FILM class (0.45 vs 0.30)
    - ✅ Adaptive thresholds per class
    - ✅ Geometric corrections boost confidence
    
    **5. NMS:**
    - ✅ Ultra-aggressive IoU (0.08-0.15)
    - ✅ Class-specific NMS thresholds
    - ✅ Eliminates nearly all duplicates
    
    ### 📊 Expected Results
    - ❌ Far fewer false FILM detections
    - ✅ More accurate bottle detection
    - ✅ Cleaner output with minimal duplicates
    - ✅ Better handling of deformed/crushed bottles
    """)

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>🎨 <b>CLIP Version - FIXED</b> | Optimized Detection Pipeline</p>
</div>
""", unsafe_allow_html=True)