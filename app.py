
import streamlit as st
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

st.title("TrOCR Streamlit Demo")

# Load model and processor
@st.cache_resource
def load_model():
	processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
	model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
	device = "cuda" if torch.cuda.is_available() else "cpu"
	model = model.to(device)
	return processor, model, device

processor, model, device = load_model()

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
	image = Image.open(uploaded_file).convert("RGB").resize((384, 384))
	st.image(image, caption="Uploaded Image", use_column_width=True)
	pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
	with torch.no_grad():
		generated_ids = model.generate(pixel_values)
	result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
	st.markdown("**Recognized Text:**")
	st.write(result)
