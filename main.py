"""Dependencies"""

# FastAPI
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

#OpenCV
import cv2 as cv

#Numpy
import numpy as np

#base64
import base64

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
    if image is None:
        raise HTTPException(400, "Could not decode image (expected .tif or .png)") # send http error if image cannot be decoded
    pipeline.pipeline_production(image)
    out_img_base64 = _file_to_b64("prod_output/output_masked.png") # convert image binary array into base64 for json response
    img_props = _file_to_b64("prod_output/img_properties.txt") # converts file property csv into base64 for json response
    im_pm_df = _file_to_b64("prod_output/im_pm_df.png") # converts delta ferrite probability mask png into base64 for json response
    resp_json = {
        "Image_Properties": img_props, # base 64, decode as a txt
        "Processed_Image": out_img_base64, # base 64, decode as a png
        "d-Ferrite_Mask": im_pm_df # base 64, decode as a png
    }
    return JSONResponse(content=resp_json)#send json response containing 2 images and properties to web source


"""Initialise Helper Functions"""

def _file_to_b64(filename):
    """reads a file in binary and converts into base64"""
    with open(filename, "rb") as file:
        doc_bytes = file.read()
    return base64.b64encode(doc_bytes).decode("utf-8")