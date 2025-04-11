
from PIL import Image
import matplotlib.pyplot as plt
import os

def demo():
    """
    Return a list of example images to showcase.
    This function returns a few sample PIL.Image objects.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(base_dir, "examples")  # <-- now points to amazing/examples
    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    return [os.path.join(img_dir, f) for f in img_files]

def view(img_path):
    img = Image.open(img_path)
    plt.imshow(img)
    plt.axis("off")
    plt.show()