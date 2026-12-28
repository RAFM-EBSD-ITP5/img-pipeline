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
pipeline = dFerritePipeline("dferrite_8.classifier")
#pipeline.pipeline_production_pretest('sample_16_weld.tif')
#pipeline._pipeline_breakdown("sample 15 frys weld 1 top(x300).tif")

#pipeline._pipeline_breakdown("sample 15 frys weld 2 middle(x300).tif")


foldername = input("Give folder name: ")

with open(f'prod_output/img_properties.txt', 'w') as f:
    f.write(f'Calculated Delta Ferrite Percentages\n')

files = [
    f for f in os.listdir(foldername)
    if os.path.isfile(os.path.join(foldername, f))
]

for x in files:
    print(x)
    pipeline.pipeline_production_pretest(os.path.join(foldername, x))
    #pipeline._preprocessing_output(os.path.join(foldername, x))
    # pipeline.pipeline_test(os.path.join(foldername, x))
