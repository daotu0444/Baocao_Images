from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
import base64
from io import BytesIO
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)

# Load DeepLabV3 model
print("Loading DeepLabV3 model...")
model = models.segmentation.deeplabv3_resnet101(weights='DEFAULT')
model.eval()
if torch.cuda.is_available():
    model = model.cuda()
print("Model loaded successfully!")

# Image preprocessing
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def apply_grabcut_fallback(pil_image):
    """
    Fallback method using GrabCut algorithm to detect center object
    Works well for objects not in DeepLab's training set (fruits, etc.)
    """
    # Convert PIL to OpenCV format
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    height, width = img.shape[:2]
    
    # Initialize mask
    mask = np.zeros(img.shape[:2], np.uint8)
    
    # Define rectangle around center area (assume object is centered)
    margin_h = int(height * 0.15)
    margin_w = int(width * 0.15)
    rect = (margin_w, margin_h, width - 2*margin_w, height - 2*margin_h)
    
    # GrabCut algorithm
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    
    try:
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        
        # Create binary mask (0 and 2 are background, 1 and 3 are foreground)
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        return mask2
    except:
        # If GrabCut fails, return center rectangle
        mask[margin_h:height-margin_h, margin_w:width-margin_w] = 1
        return mask

def remove_background(image_path, model_type='deeplabv3_resnet101', threshold=0.5, background_color='transparent'):
    """
    Remove background from image using DeepLab with GrabCut fallback
    """
    # Load image
    input_image = Image.open(image_path).convert('RGB')
    original_size = input_image.size
    
    # Preprocess
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0)
    
    if torch.cuda.is_available():
        input_batch = input_batch.cuda()
    
    # Predict
    with torch.no_grad():
        output = model(input_batch)['out'][0]
    
    output_predictions = output.argmax(0).byte().cpu().numpy()
    
    # Create mask - detect all objects, keep only the largest one
    # DeepLabV3 PASCAL VOC classes (0=background, 1-20=objects)
    # Priority strategy: First try common subjects, then all objects
    
    # Priority 1: Living things (people, animals, plants)
    priority_classes = [3, 8, 10, 12, 13, 15, 16, 17]  # bird, cat, cow, dog, horse, person, plant, sheep
    mask = np.isin(output_predictions, priority_classes)
    
    # Priority 2: If no living things, try common objects (furniture, vehicles, etc.)
    if not mask.any():
        common_objects = [1, 2, 4, 5, 6, 7, 9, 11, 14, 18, 19, 20]  # aeroplane, bicycle, boat, bottle, bus, car, chair, table, motorbike, sofa, train, tv
        mask = np.isin(output_predictions, common_objects)
    
    # Priority 3: If still nothing, detect ANY non-background object
    if not mask.any():
        mask = (output_predictions > 0)
    
    # Keep only the largest connected component
    if mask.any():
        mask_uint8 = mask.astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        if num_labels > 1:
            # Find the largest component (excluding background at index 0)
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_component = np.argmax(areas) + 1
            mask = (labels == largest_component)
            
            # Check if detected area is too small (< 5% of image)
            total_pixels = output_predictions.shape[0] * output_predictions.shape[1]
            if np.sum(mask) < total_pixels * 0.05:
                # DeepLab failed, use GrabCut as fallback
                mask = apply_grabcut_fallback(input_image)
    else:
        # Fallback: Use GrabCut algorithm to detect center object
        mask = apply_grabcut_fallback(input_image)
    
    # Resize mask to original image size
    mask = cv2.resize(mask.astype(np.uint8), original_size, interpolation=cv2.INTER_NEAREST)
    
    # Apply morphological operations to smooth the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Apply Gaussian blur to soften edges
    mask = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)
    
    # Convert to PIL
    image_array = np.array(input_image)
    
    if background_color == 'transparent':
        # Create RGBA image
        result = np.dstack([image_array, (mask * 255).astype(np.uint8)])
        result_image = Image.fromarray(result, 'RGBA')
    elif background_color == 'white':
        # White background
        background = np.ones_like(image_array) * 255
        mask_3channel = np.stack([mask, mask, mask], axis=2)
        result = (image_array * mask_3channel + background * (1 - mask_3channel)).astype(np.uint8)
        result_image = Image.fromarray(result, 'RGB')
    elif background_color == 'black':
        # Black background
        mask_3channel = np.stack([mask, mask, mask], axis=2)
        result = (image_array * mask_3channel).astype(np.uint8)
        result_image = Image.fromarray(result, 'RGB')
    else:
        # Custom color (hex format)
        try:
            hex_color = background_color.lstrip('#')
            rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            background = np.ones_like(image_array) * rgb
            mask_3channel = np.stack([mask, mask, mask], axis=2)
            result = (image_array * mask_3channel + background * (1 - mask_3channel)).astype(np.uint8)
            result_image = Image.fromarray(result, 'RGB')
        except:
            # Default to transparent if color parsing fails
            result = np.dstack([image_array, (mask * 255).astype(np.uint8)])
            result_image = Image.fromarray(result, 'RGBA')
    
    return result_image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get parameters
        model_type = request.form.get('model_type', 'deeplabv3_resnet101')
        background_color = request.form.get('background_color', 'transparent')
        threshold = float(request.form.get('threshold', 0.5))
        
        # Save uploaded file
        filename = str(uuid.uuid4()) + '_' + file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process image
        result_image = remove_background(filepath, model_type, threshold, background_color)
        
        # Save result
        output_filename = 'result_' + filename.rsplit('.', 1)[0] + '.png'
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        result_image.save(output_path)
        
        # Convert to base64 for display
        buffered = BytesIO()
        result_image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'success': True,
            'image': f'data:image/png;base64,{img_str}',
            'filename': output_filename
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)

@app.route('/outputs/<filename>')
def serve_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == '__main__':
    print("Starting Background Removal Application...")
    print("Server will be available at http://localhost:8501")
    app.run(host='0.0.0.0', port=8501, debug=True)
