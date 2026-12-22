import logging
import os
logging.basicConfig(level=logging.INFO)

os.environ["JAVA_HOME"] = r"C:\Program Files\Zulu\zulu-21"


from pipeline import dFerritePipeline

"""
foldername = input("Give folder name: ")

files = [
    f for f in os.listdir(foldername)
    if os.path.isfile(os.path.join(foldername, f))
]

#print(files)

#image_path = input("Give Image Path: ")

pipeline = dFerritePipeline("draft.classifier")

for x in files:
    print(x)
    pipeline.pipeline_test(os.path.join(foldername, x))
#pipeline.pipeline_test(image_path)
"""
# new test pre deploy
pipeline = dFerritePipeline("draft.classifier")
#pipeline.pipeline_production_pretest('sample_16_weld.tif')
pipeline.pipeline_breakdown("sample 15 frys weld 1 top(x300).tif")

#pipeline.pipeline_test("Sample 15 HAZ image 4 bottom right x250.tif")
