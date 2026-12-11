# Dependencies
    #fastAPI
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
    #Uvicorn
#uv
    #Docker (nrq'd)
    #opencv
import cv2 as cv
    #numpy
import numpy as np

#base64
import base64

from pipeline import dFerritePipeline

pipeline = dFerritePipeline("draft.classifier")

#fastAPI
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

@app.post("/img_inbox")
#should be either .tif/.png
async def recv_img(imageofdf: UploadFile = File(...)):
    data = await imageofdf.read()
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE) #decode image from tiff/png to 8bit binary arr
    if image is None:
        raise HTTPException(400, "Could not decode image (expected .tif or .png)") # send http error if image cannot be decoded
    pipeline.api_test(image) # do pipeline
    """
    if not ok:
        raise HTTPException(500, "Failed to encode processed image.")
    """
    inp_img_base64 = _file_to_b64("outputs/overlay_API.png")
    img_props = _file_to_b64("img_properties.txt") # converts file property csv into base64 for json response
    im_pm_df = _file_to_b64("outputs/im_pm_df_API.png")
    resp_json = {
        "Image_Properties": img_props, # base 64, decode as a txt
        "Processed_Image": inp_img_base64, # base 64, decode as a png
        "d-Ferrite_Mask": im_pm_df # base 64, decode as a png
    }
    return JSONResponse(content=resp_json)#send json response containing 2 images and properties to web source

def _file_to_b64(filename):
    """reads a file in binary and converts into base64"""
    with open(filename, "rb") as file:
        doc_bytes = file.read()
    return base64.b64encode(doc_bytes).decode("utf-8")