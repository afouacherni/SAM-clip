import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
import io
from pathlib import Path
import matplotlib.pyplot as plt
from collections import Counter
import os

# Page Configuration
st.set_page_config(
    page_title="🔍 CLIP Plastic Detector",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling
st.markdown("""
<style>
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
    
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
    }
    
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

# Load models
@st.cache_resource
def load_models():
    """Load CLIP and SAM models"""
    try:
        import clip
        from segment_anything import sam_model_registry, SamPredictor
        
        DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load CLIP model
        clip_model, preprocess = clip.load("ViT-B/32", device=DEVICE)
        
        # Load SAM model
        SAM_CHECKPOINT = 'checkpoints/sam_vit_h_4b8939.pth'
        SAM_ENCODER_VERSION = 'vit_h'
        
        if not os.path.exists(SAM_CHECKPOINT):
            st.error(f"❌ SAM model not found: {SAM_CHECKPOINT}")
            return None, None, None, DEVICE
        
        sam = sam_model_registry[SAM_ENCODER_VERSION](checkpoint=SAM_CHECKPOINT)
        sam.to(device=DEVICE)
        sam_predictor = SamPredictor(sam)
        
        return clip_model, preprocess, sam_predictor, DEVICE
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return None, None, None, 'cpu'

def generate_proposals(image, num_proposals=100):
    """Generate region proposals using Selective Search or sliding window"""
    height, width = image.shape[:2]
    proposals = []
    
    # Multi-scale sliding window
    scales = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    aspect_ratios = [0.8, 1.0, 1.2, 1.5]
    
    for scale in scales:
        window_h = int(height * scale)
        for aspect_ratio in aspect_ratios:
            window_w = int(window_h * aspect_ratio)
            
            # Make sure window fits in image
            if window_w > width:
                continue
            
            # Stride for sliding
            stride_h = max(1, window_h // 3)
            stride_w = max(1, window_w // 3)
            
            for y in range(0, height - window_h + 1, stride_h):
                for x in range(0, width - window_w + 1, stride_w):
                    proposals.append([x, y, x + window_w, y + window_h])
    
    # Add full image proposal
    proposals.append([0, 0, width, height])
    
    return proposals[:num_proposals]

def detect_with_clip(image_pil, class_names, clip_model, preprocess, device, threshold=0.15):
    """Detect objects using CLIP"""
    try:
        import clip
        
        # Convert PIL to numpy
        image_np = np.array(image_pil)
        height, width = image_np.shape[:2]
        
        # Generate proposals
        proposals = generate_proposals(image_np, num_proposals=150)
        
        # Prepare text prompts for CLIP
        text_prompts = [f"a photo of a {class_name}" for class_name in class_names]
        text_inputs = clip.tokenize(text_prompts).to(device)
        
        # Get text features
        with torch.no_grad():
            text_features = clip_model.encode_text(text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        detections = []
        
        # Process each proposal
        for box in proposals:
            x1, y1, x2, y2 = box
            
            # Skip tiny boxes
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                continue
            
            # Crop region
            crop = image_pil.crop((x1, y1, x2, y2))
            
            # Preprocess for CLIP
            crop_tensor = preprocess(crop).unsqueeze(0).to(device)
            
            # Get image features
            with torch.no_grad():
                image_features = clip_model.encode_image(crop_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Calculate similarity
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            max_score, max_idx = similarity[0].max(dim=0)
            
            # If above threshold, add detection
            if max_score.item() > threshold:
                detections.append({
                    'box': [x1, y1, x2, y2],
                    'score': max_score.item(),
                    'class_idx': max_idx.item(),
                    'class_name': class_names[max_idx.item()]
                })
        
        # Apply Non-Maximum Suppression
        if len(detections) > 0:
            detections = apply_nms(detections, iou_threshold=0.3)
        
        return detections
    
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return []

def apply_nms(detections, iou_threshold=0.3):
    """Apply Non-Maximum Suppression to remove duplicate detections"""
    if len(detections) == 0:
        return []
    
    # Sort by score
    detections = sorted(detections, key=lambda x: x['score'], reverse=True)
    
    keep = []
    
    while len(detections) > 0:
        # Keep the detection with highest score
        best = detections[0]
        keep.append(best)
        detections = detections[1:]
        
        # Remove detections with high IoU
        filtered = []
        for det in detections:
            iou = calculate_iou(best['box'], det['box'])
            if iou < iou_threshold:
                filtered.append(det)
        
        detections = filtered
    
    return keep

def calculate_iou(box1, box2):
    """Calculate Intersection over Union"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def segment_with_sam(image_pil, detections, sam_predictor, device):
    """Segment detected objects using SAM"""
    if len(detections) == 0:
        return []
    
    # Convert to numpy
    image_np = np.array(image_pil)
    
    # Set image for SAM
    sam_predictor.set_image(image_np)
    
    masks = []
    
    for det in detections:
        x1, y1, x2, y2 = det['box']
        
        # Create box tensor for SAM
        box_np = np.array([[x1, y1, x2, y2]])
        
        # Predict mask
        mask, scores, logits = sam_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box_np[0],
            multimask_output=False
        )
        
        # Clean mask with morphology
        mask_binary = (mask[0] > 0.5).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        mask_cleaned = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)
        mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
        
        # Find largest contour
        contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            mask_final = np.zeros_like(mask_cleaned)
            cv2.drawContours(mask_final, [largest_contour], -1, 1, -1)
            masks.append(mask_final)
        else:
            masks.append(mask_cleaned)
    
    return masks

def visualize_results(image_pil, detections, masks):
    """Visualize detection and segmentation results"""
    if len(detections) == 0:
        return image_pil, image_pil, image_pil, []
    
    image_np = np.array(image_pil)
    
    # Generate colors
    np.random.seed(42)
    colors_list = []
    
    # 1. Image with boxes (CLIP detections)
    clip_image = image_np.copy()
    for det in detections:
        x1, y1, x2, y2 = det['box']
        cv2.rectangle(clip_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Add class label
        label = f"{det['class_name']} {det['score']:.2f}"
        cv2.putText(clip_image, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # 2. Image with masks (SAM segmentation)
    sam_image = clip_image.copy()
    
    for i, (det, mask) in enumerate(zip(detections, masks)):
        # Generate color
        color_rgb = np.random.random(3)
        color_hex = "#{:02x}{:02x}{:02x}".format(
            int(color_rgb[0]*255), 
            int(color_rgb[1]*255), 
            int(color_rgb[2]*255)
        )
        colors_list.append(color_hex)
        
        # Apply colored mask
        color_mask = np.zeros_like(sam_image)
        color_mask[mask > 0] = (color_rgb * 255).astype(np.uint8)
        sam_image = cv2.addWeighted(sam_image, 1.0, color_mask, 0.5, 0)
    
    # 3. Combined image
    combined_image = sam_image.copy()
    
    return Image.fromarray(clip_image), Image.fromarray(sam_image), Image.fromarray(combined_image), colors_list

# Header
st.markdown('<h1 class="main-header">♻️ CLIP Plastic Detector</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Detection and Classification of Plastic Items using CLIP + SAM</p>', unsafe_allow_html=True)

# Load models
with st.spinner("🔄 Loading CLIP and SAM models..."):
    clip_model, preprocess, sam_predictor, DEVICE = load_models()

models_loaded = clip_model is not None and sam_predictor is not None

# Define the 3 classes
PLASTIC_CLASSES = [
    "bottle pet transparent",
    "film plastic food transparent",
    "tray plastic transparent"
]

# Sidebar
with st.sidebar:
    st.markdown("## ♻️ Detection Classes")
    
    st.info("""
    **Target Classes:**
    1. 🍾 Bottle PET Transparent
    2. 📦 Film Plastic Food Transparent
    3. 🍱 Tray Plastic Transparent
    """)
    
    st.markdown("---")
    st.markdown("## 🎚️ Parameters")
    
    detection_threshold = st.slider(
        "Detection Threshold",
        min_value=0.05,
        max_value=0.50,
        value=0.15,
        step=0.05,
        help="Minimum confidence for CLIP detection"
    )
    
    st.markdown("---")
    st.markdown("## 📊 Information")
    
    if models_loaded:
        st.success("✅ Models loaded")
        st.metric("CLIP Model", "ViT-B/32")
        st.metric("SAM Model", "ViT-H")
    else:
        st.error("❌ Models not loaded")
    
    device_status = "🟢 GPU" if torch.cuda.is_available() else "🔴 CPU"
    st.metric("Device", device_status)

# Main tabs
tab1, tab2, tab3 = st.tabs(["📸 Single Detection", "📁 Batch Processing", "ℹ️ About"])

with tab1:
    st.markdown('<h2 class="sub-header">📸 Upload and Detection</h2>', unsafe_allow_html=True)
    
    if not models_loaded:
        st.warning("⚠️ Models are not loaded. Please check the SAM checkpoint file.")
        st.info("""
        **Instructions:**
        1. Create a `checkpoints/` folder
        2. Download SAM model: `sam_vit_h_4b8939.pth`
        3. CLIP will download automatically on first use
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
                image = Image.open(uploaded_file).convert('RGB')
                st.image(image, caption="Original Image", use_container_width=True)
                
                detect_button = st.button("🔍 Run Detection", type="primary", use_container_width=True)
        
        with col2:
            if uploaded_file is not None and detect_button:
                with st.spinner("🔄 Analyzing with CLIP..."):
                    import time
                    start_time = time.time()
                    
                    # Detection with CLIP
                    detections = detect_with_clip(
                        image, PLASTIC_CLASSES, clip_model, preprocess, 
                        DEVICE, threshold=detection_threshold
                    )
                    
                    # Segmentation with SAM
                    if len(detections) > 0:
                        with st.spinner("✂️ Segmenting with SAM..."):
                            masks = segment_with_sam(image, detections, sam_predictor, DEVICE)
                    else:
                        masks = []
                    
                    end_time = time.time()
                    processing_time = end_time - start_time
                    
                    # Visualize results
                    clip_img, sam_img, combined_img, colors = visualize_results(image, detections, masks)
                    
                    # Metrics
                    num_detections = len(detections)
                    avg_conf = np.mean([d['score'] for d in detections]) if num_detections > 0 else 0
                    
                    col_m1, col_m2, col_m3 = st.columns(3)
                    with col_m1:
                        st.metric("Detections", num_detections)
                    with col_m2:
                        st.metric("Avg. Confidence", f"{avg_conf:.1%}" if avg_conf > 0 else "N/A")
                    with col_m3:
                        st.metric("Time", f"{processing_time:.2f}s")
                    
                    # Display results
                    st.markdown("### 📊 Detection Results")
                    
                    result_col1, result_col2, result_col3 = st.columns(3)
                    
                    with result_col1:
                        st.markdown("**🎯 CLIP** (Detection)")
                        st.image(clip_img, use_container_width=True)
                        st.caption("Bounding boxes with detected classes")
                    
                    with result_col2:
                        st.markdown("**✂️ SAM** (Segmentation)")
                        st.image(sam_img, use_container_width=True)
                        st.caption("Pixel-perfect segmentation masks")
                    
                    with result_col3:
                        st.markdown("**🔗 Combined** (CLIP + SAM)")
                        st.image(combined_img, use_container_width=True)
                        st.caption("Detection + Segmentation merged")
                    
                    # Detection details
                    if num_detections > 0:
                        st.markdown("### 🎯 Detailed Detections")
                        
                        import pandas as pd
                        
                        detection_data = []
                        for i, det in enumerate(detections):
                            color = colors[i] if i < len(colors) else "#cccccc"
                            detection_data.append({
                                "ID": i + 1,
                                "Color": color,
                                "Class": det['class_name'],
                                "Confidence": f"{det['score']:.1%}"
                            })
                        
                        df = pd.DataFrame(detection_data)
                        
                        def color_cells(row):
                            color = row['Color']
                            return [
                                '',
                                f'background-color: {color}; border: 1px solid black; width: 50px;',
                                '',
                                ''
                            ]
                        
                        styled_df = df.style.apply(color_cells, axis=1)
                        st.dataframe(styled_df, use_container_width=True, hide_index=True)
                        
                        # Download buttons
                        st.markdown("### 📥 Download Results")
                        dl_col1, dl_col2, dl_col3 = st.columns(3)
                        
                        with dl_col1:
                            buf1 = io.BytesIO()
                            clip_img.save(buf1, format='PNG')
                            st.download_button(
                                label="⬇️ CLIP Detection",
                                data=buf1.getvalue(),
                                file_name="clip_detection.png",
                                mime="image/png",
                                use_container_width=True
                            )
                        
                        with dl_col2:
                            buf2 = io.BytesIO()
                            sam_img.save(buf2, format='PNG')
                            st.download_button(
                                label="⬇️ SAM Segmentation",
                                data=buf2.getvalue(),
                                file_name="sam_segmentation.png",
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
                        st.info("ℹ️ No detections found. Try adjusting the detection threshold.")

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
            
            if st.button("🚀 Process All Images", type="primary", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                results = []
                
                for i, file in enumerate(uploaded_files):
                    progress = (i + 1) / len(uploaded_files)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing {file.name}... ({i+1}/{len(uploaded_files)})")
                    
                    image = Image.open(file).convert('RGB')
                    detections = detect_with_clip(
                        image, PLASTIC_CLASSES, clip_model, preprocess,
                        DEVICE, threshold=detection_threshold
                    )
                    
                    num_detections = len(detections)
                    avg_conf = np.mean([d['score'] for d in detections]) if num_detections > 0 else 0
                    
                    results.append({
                        "Image": file.name,
                        "Detections": num_detections,
                        "Avg. Confidence": f"{avg_conf:.1%}" if avg_conf > 0 else "N/A"
                    })
                
                st.success(f"✅ {len(uploaded_files)} images processed!")
                
                import pandas as pd
                df_results = pd.DataFrame(results)
                st.dataframe(df_results, use_container_width=True)

with tab3:
    st.markdown('<h2 class="sub-header">ℹ️ About the Project</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Objective
    This application uses **CLIP + SAM** to detect and segment **3 specific types of plastic items**:
    
    1. 🍾 **Bottle PET Transparent** - Transparent plastic bottles
    2. 📦 **Film Plastic Food Transparent** - Transparent plastic food wrapping
    3. 🍱 **Tray Plastic Transparent** - Transparent plastic trays
    
    ### 🏗️ Architecture
    - **CLIP (ViT-B/32)**: Zero-shot visual classification with text prompts
    - **Segment Anything Model (SAM)**: Pixel-perfect instance segmentation
    - **Streamlit**: Interactive web interface
    
    ### 🔄 Pipeline
    1. **Region Proposals**: Generate candidate bounding boxes using multi-scale sliding windows
    2. **CLIP Classification**: Classify each region using visual-language matching
    3. **Non-Maximum Suppression**: Remove duplicate detections
    4. **SAM Segmentation**: Generate precise segmentation masks
    5. **Visualization**: Display results with colored masks and bounding boxes
    
    ### 🚀 Features
    - Zero-shot detection (no training required)
    - Precise segmentation of transparent plastic items
    - Batch processing support
    - Adjustable detection threshold
    - Export results in multiple formats
    
    ### 💡 Advantages
    - **No training data required**: CLIP works with text descriptions
    - **Flexible**: Easy to add or modify classes
    - **Precise**: SAM provides pixel-level segmentation
    - **Fast**: Efficient processing pipeline
    """)
    
    st.markdown("---")
    
    st.markdown("""
    ### 📚 Models Used
    
    **CLIP (Contrastive Language-Image Pre-training)**
    - Developed by OpenAI
    - Pre-trained on 400M image-text pairs
    - Zero-shot classification capabilities
    
    **SAM (Segment Anything Model)**
    - Developed by Meta AI
    - Trained on 1 billion masks
    - State-of-the-art segmentation performance
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>♻️ <b>CLIP Plastic Detector</b> | Powered by CLIP + SAM</p>
    <p>Zero-Shot Detection | Transparent Plastic Classification</p>
</div>
""", unsafe_allow_html=True)
