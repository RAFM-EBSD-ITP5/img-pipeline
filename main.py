"""Dependencies"""

# FastAPI
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware

#OpenCV
import cv2 as cv

#Numpy
import numpy as np

from pipeline import dFerritePipeline

"""Initialise API"""
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"]
) #initialise CORS middleware to allow HTTP requests from internet from all domains

pipeline = dFerritePipeline("draft.classifier") # initialise pipeline once FastAPI boots to give java instance time to boot up

@app.post("/img_inbox")
#assumes a .tif image input
async def recv_img(imageofdf: UploadFile = File(...)):
    data = await imageofdf.read()
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
    """IMAGE PROCESSING OCCURS HERE"""
    output = 1
    ok, buffer = cv.imencode(".png", output)
    return Response(content=buffer.tobytes(), media_type="image/png")