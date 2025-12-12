from datasets import load_dataset
import os

#
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("HF_TOKEN", "")

script_dir = os.path.dirname(os.path.abspath(__file__))

print("downloading & loading dataset")
ds = load_dataset("cnn_dailymail", "3.0.0", token=token)
print("dataset loaded")

print("saving to ./data")
save_path = os.path.join(script_dir, "cnn_dailymail")
ds.save_to_disk("./data/cnn_dailymail")

print("dataset saved to disk")
