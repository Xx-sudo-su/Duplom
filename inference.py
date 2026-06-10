import cv2
import torch

from midas.model_loader import load_model

device = torch.device("cuda")

model, transform, net_w, net_h = load_model(
    device,
    "weights/midas_v21_small_256.pt",
    "midas_v21_small_256",
    False,
    None,
    False
)

img = cv2.imread("input/test.jpg")

sample = transform({"image": img})["image"]

input_batch = torch.from_numpy(sample).unsqueeze(0).to(device)

with torch.no_grad():
    prediction = model(input_batch)

print(prediction.shape)