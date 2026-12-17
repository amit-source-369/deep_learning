import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# -------------------------
# Device
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Load Model
# -------------------------
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 1)
model.load_state_dict(torch.load("cat_dog_model.pth", map_location=device))
model = model.to(device)
model.eval()

# -------------------------
# Image Transform
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

# -------------------------
# UI
# -------------------------
st.title("🐱 Cat vs 🐶 Dog Classifier")
st.write("Upload an image and let the CNN predict!")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        prob = torch.sigmoid(output).item()

    if prob > 0.5:
        st.success(f"🐶 Dog ({prob:.2f} confidence)")
    else:
        st.success(f"🐱 Cat ({1-prob:.2f} confidence)")
