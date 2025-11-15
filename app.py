
import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import cv2
import os
from utils.feature_extraction import extract_line_features
from utils.classifier import load_classifier, predict_palm_type

st.set_page_config(page_title='Palm-Astro Demo (PLAM-2)', layout='centered')
st.title('Palm-Astro — Palm Line Analyzer (PLAM-2 ready)')
st.write('This demo is configured to work with the PLAM-2 dataset from Roboflow. To enable model training, download PLAM-2 into the `data/` folder using the provided notebook.')

SEG_MODEL_PATH = 'results/segmentation_model.pth'
CLASS_MODEL_PATH = 'results/palm_classifier.pkl'

clf = load_classifier(CLASS_MODEL_PATH)

uploaded = st.file_uploader('Upload a palm image (jpg/png)', type=['jpg','png','jpeg'])
if uploaded is None:
    st.image('data/images/sample_palm.png', caption='Sample palm image (included)', use_column_width=True)
    st.info('You can upload your own image or use the included sample. To train a model on PLAM-2, run train_segmentation.ipynb after downloading the dataset.')
else:
    image = Image.open(uploaded).convert('RGB')
    st.image(image, caption='Uploaded image', use_column_width=True)
    if st.button('Analyze'):
        img = ImageOps.fit(image, (512,512))
        img_np = np.array(img)
        # Load model if present, otherwise fallback to edge-based segmentation
        if os.path.exists(SEG_MODEL_PATH):
            st.success('Using segmentation model from results/segmentation_model.pth')
            try:
                import torch
                import segmentation_models_pytorch as smp
                model = smp.Unet(encoder_name='efficientnet-b0', encoder_weights=None, in_channels=3, classes=3)
                model.load_state_dict(torch.load(SEG_MODEL_PATH, map_location='cpu'))
                model.eval()
                inp = cv2.resize(img_np, (224,224)).astype('float32')/255.0
                inp = np.transpose(inp, (2,0,1))[None,...]
                import torch as _torch
                inp_t = _torch.tensor(inp, dtype=_torch.float32)
                with _torch.no_grad():
                    out = model(inp_t)
                    mask = _torch.argmax(out.squeeze(), dim=0).numpy().astype('uint8')
                mask = cv2.resize(mask.astype('uint8'), (512,512), interpolation=cv2.INTER_NEAREST)
            except Exception as e:
                st.warning('Model inference failed, falling back to edges: ' + str(e))
                mask = None
        else:
            mask = None

        if mask is None:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            kernel = np.ones((5,5), np.uint8)
            edges_d = cv2.dilate(edges, kernel, iterations=1)
            num_labels, labels_im = cv2.connectedComponents(edges_d)
            mask = np.zeros_like(labels_im, dtype=np.uint8)
            for i in range(1, num_labels):
                mask[labels_im==i] = (i % 3)
        overlay = img_np.copy()
        colors = {0:(255,0,0), 1:(0,255,0), 2:(0,0,255)}
        for cls, color in colors.items():
            overlay[mask==cls] = cv2.addWeighted(overlay, 0.7, np.full_like(overlay, color), 0.3, 0)[mask==cls]
        st.image(overlay, caption='Segmentation overlay (red=Life, green=Head, blue=Heart)', use_column_width=True)
        feats = extract_line_features(mask)
        st.write('### Extracted features:')
        for k,v in feats.items():
            st.write(f'- **{k}**: {v}')
        label = predict_palm_type(clf, feats)
        st.write('## Prediction:')
        st.success(str(label))
