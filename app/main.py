import os

from fastapi import FastAPI
from app.api.recommend import router as recommend_router
from app.api.chatbot import router as chatbot_router

import torch

# Limit PyTorch threads: by default it starts one per machine core (48 on Railway) while the
# container may only use a few CPUs, and the extra threads make each recommendation much slower.
# Imported after the routers so the ML libraries load their OpenMP runtime in the usual order.
torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))

app = FastAPI()

app.include_router(recommend_router)
app.include_router(chatbot_router)
