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
    page_title="♻️ Plastic Waste Detector AI",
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
    """Performs detection and segmentation with image enhancement and memory management"""
    try:
        # Importer les fonctions nécessaires
        from groundingdino.util.inference import load_image, predict
        from torchvision.ops import box_convert
        
        # Save image temporarily
        temp_path = "temp_image.jpg"
        image_pil.save(temp_path)
        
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
        
        # APPLY ULTRA AGGRESSIVE NMS - One box per object
        from torchvision.ops import nms, box_iou
        
        # Convert to xyxy format for NMS
        boxes_xyxy_temp = box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        
        # Step 1: VERY strict standard NMS (IoU 0.1)
        nms_idx = nms(boxes_xyxy_temp, logits, iou_threshold=0.1)
        boxes = boxes[nms_idx]
        logits = logits[nms_idx]
        phrases = [phrases[i] for i in nms_idx.cpu().numpy()]
        boxes_xyxy_temp = boxes_xyxy_temp[nms_idx]
        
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
        
        # Apply center distance filtering
        boxes_xyxy_filtered, boxes, logits, phrases = remove_close_centers(
            boxes_xyxy_temp, boxes, logits, phrases, distance_threshold=0.05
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
        
        # CLEAN PHRASES to have a single class per detection
        cleaned_phrases = []
        for phrase in phrases:
            # Extract all words
            words = phrase.strip().split()
            # Filter articles and take last valid word
            valid_words = [w for w in words if w.lower() not in ['a', 'an', 'the']]
            # Take the last valid word
            clean_word = valid_words[-1] if valid_words else 'unknown'
            cleaned_phrases.append(clean_word)
        
        # Convert boxes_xyxy to numpy for visualization
        boxes_xyxy_np = boxes_xyxy.cpu().numpy()
        
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return image_source, masks, boxes_xyxy_np, cleaned_phrases, logits
        
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return None, None, None, None, None

def visualize_results(image_source, masks, boxes, phrases, logits):
    """EXACT visualization from notebook - No text on images"""
    if image_source is None:
        return None, None, None, None
    
    # If no detections
    if masks is None or len(masks) == 0:
        empty_img = Image.fromarray(image_source)
        return empty_img, empty_img, empty_img, []
    
    # Generate reproducible colors for each object
    np.random.seed(42)
    colors_list = []
    
    # 1. Image with GroundingDINO (boxes WITHOUT text)
    dino_image = image_source.copy()
    for box in boxes:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(dino_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 2. Image with SAM (colored masks)
    sam_image = dino_image.copy()
    
    for i, mask in enumerate(masks):
        # Générer une couleur aléatoire pour chaque masque
        color_rgb = np.random.random(3)
        color = np.concatenate([color_rgb, np.array([0.8])], axis=0)
        
        # Stocker la couleur en format hex pour le tableau
        color_hex = "#{:02x}{:02x}{:02x}".format(
            int(color_rgb[0]*255), 
            int(color_rgb[1]*255), 
            int(color_rgb[2]*255)
        )
        colors_list.append(color_hex)
        
        # Extraire le masque (torch tensor vers numpy)
        if isinstance(mask, torch.Tensor):
            mask_np = mask[0].cpu().numpy() if mask.dim() > 2 else mask.cpu().numpy()
        else:
            mask_np = mask
        
        h, w = mask_np.shape[-2:]
        mask_image = mask_np.reshape(h, w, 1) * color.reshape(1, 1, -1)
        
        # Apply colored mask
        sam_image_pil = Image.fromarray(sam_image).convert("RGBA")
        mask_image_pil = Image.fromarray(
            (mask_image * 255).astype(np.uint8)
        ).convert("RGBA")
        
        sam_image = np.array(Image.alpha_composite(sam_image_pil, mask_image_pil))
    
    # 3. Combined image (identical to SAM since boxes are already drawn)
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
    
    # Transport prompt categories
    TRANSPORT_PROMPTS = {
        '🚗 All Transportation': 'a car . a truck . a bus . a motorcycle . a bicycle . a train . an airplane . a boat . a ship . a helicopter . a scooter . a van . an ambulance . a taxi . a tram',
        '🚙 Ground Vehicles': 'a car . a truck . a bus . a motorcycle . a bicycle ',
        '✈️ Air Vehicles': 'an airplane . a helicopter . a jet . an aircraft . a drone . a hot air balloon . a glider',
        '🚢 Water Vehicles': 'a boat . a ship . a yacht . a sailboat . a ferry . a cruise ship . a submarine . a kayak . a jet ski',
        '� Rail Vehicles': 'a train . a locomotive . a metro . a tram . a subway . a railway',
        '🏍️ Two/Three Wheels': 'a motorcycle . a bicycle . a scooter . a moped . a tricycle . a segway',
        '🚛 Heavy Vehicles': 'a truck . a lorry . a bus . a van . a trailer . a tanker . a cement mixer . a tow truck',
        '� Light Vehicles': 'a car . a sedan . an suv . a coupe . a convertible . a hatchback . a minivan . a taxi'
    }
    
    prompt_category = st.selectbox(
        "Detection Category:",
        list(TRANSPORT_PROMPTS.keys())
    )
    
    text_prompt = TRANSPORT_PROMPTS[prompt_category]
    
    # Option to customize prompt
    custom_prompt = st.text_area(
        "Or customize your prompt:",
        value=text_prompt,
        height=100,
        help="Enter your own objects to detect, separated by periods"
    )
    
    st.markdown("---")
    st.markdown("## 🎚️ Parameters")
    
    box_threshold = st.slider(
        "Bounding Box Threshold",
        min_value=0.15,
        max_value=0.40,
        value=0.24,
        step=0.02,
        help="Confidence threshold for detection. Higher = fewer but better detections"
    )
    
    text_threshold = st.slider(
        "Text Threshold",
        min_value=0.15,
        max_value=0.40,
        value=0.24,
        step=0.02,
        help="Text-image matching threshold. Higher = more strict matching"
    )
    
    enable_enhancement = st.checkbox(
        "Enable Image Enhancement",
        value=False,
        help="Apply contrast, sharpness, and denoising to improve detection"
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
                    
                    # Detection
                    image_source, masks, boxes, phrases, logits = detect_and_segment(
                        image, custom_prompt, box_threshold, text_threshold,
                        grounding_model, sam_predictor, DEVICE
                    )
                    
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
                                    detection_data.append({
                                        "ID": i + 1,
                                        "Color": color,
                                        "Class": phrase,
                                        "Confidence": f"{logit.item():.1%}"
                                    })
                                
                                df = pd.DataFrame(detection_data)
                                
                                # Function to color cells
                                def color_cells(row):
                                    color = row['Color']
                                    return [
                                        '',  # ID
                                        f'background-color: {color}; border: 1px solid black; width: 50px;',  # Color
                                        '',  # Class
                                        ''   # Confidence
                                    ]
                                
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
    This application uses **Grounded-SAM** to detect and segment **all types of transportation vehicles** 
    in your images: cars, trucks, buses, motorcycles, bicycles, trains, airplanes, boats, etc.
    
    ### 🏗️ Architecture
    - **GroundingDINO**: Zero-shot detection with text prompts
    - **Segment Anything Model (SAM)**: Pixel-perfect instance segmentation
    - **Streamlit**: Interactive web interface
    
    ### 🚀 Features
    - Simultaneous detection of multiple transportation types
    - Precise segmentation of each vehicle
    - Batch processing of multiple images
    - Export separate results (DINO, SAM, Combined)
    
    ### 💡 Advantages
    - **Zero-shot learning**: Detects any transport type without training
    - **Flexibility**: Change categories in real-time
    - **Precision**: Pixel-level segmentation for each vehicle
    - **Multi-modal**: Ground, air, water, and rail detection
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>🚀 <b>Transportation Detector AI</b> | Powered by Grounded-SAM</p>
    <p>GroundingDINO + SAM | Multi-Modal Zero-Shot Detection</p>
</div>
""", unsafe_allow_html=True)
