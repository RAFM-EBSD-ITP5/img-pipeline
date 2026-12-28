#OpenCV
import cv2 as cv
#Numpy
import numpy as np
#Scikit
from skimage.restoration import rolling_ball
#Imagej / Labkit integration
import imagej
import scyjava as sj
#scipy
from skimage.morphology import remove_small_holes
from skimage.filters import apply_hysteresis_threshold

import base64

import os

class dFerritePipeline:
    def __init__(self, classifier_path):
        """initialise dFerritePipeline object"""
        sj.config.set_java_constraints(fetch=True, vendor='zulu', version='21')
        self.ij = imagej.init("sc.fiji:fiji", mode="headless") # activate the headless fiji jvm
        SegmentationTool = sj.jimport("sc.fiji.labkit.ui.segmentation.SegmentationTool") # import the segmenter from labkit using scyjava
        self.segmenter = SegmentationTool() # set the java object to be instantiated within fiji
        self.segmenter.setContext(self.ij.context())
        self.segmenter.setUseGpu(False)
        self.segmenter.openModel(classifier_path) # load the .classifier file
        self.class_names = ["d-ferrite", "bakelite", "martensite"] # read the class names
        return

    def _image_path_to_np_arr(self, im_path):
        image = cv.imread(im_path, cv.IMREAD_GRAYSCALE)
        return image

    def _crop_bar_check(self, image):
        """checks if crop bar is still present"""
        return

    def _subtract_background(self, image):
        """applies rolling ball background subtraction"""
        img = image.astype(np.float32) # set img to 32 bit float for better resolution
        small = cv.resize(img, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
        bg_small = 255 - rolling_ball(255 - small, radius=100)
        bg_small = cv.GaussianBlur(bg_small, (0, 0), 10)
        bg = cv.resize(bg_small, (img.shape[1], img.shape[0]), interpolation=cv.INTER_CUBIC)
        output = img - bg
        output = output + np.median(bg)
        return np.clip(output, 0, 255).astype(np.uint8) # clip the output to 8 bit ranges (0 to 255) and then convert to 8 bit tiff

    def _apply_CLAHE(self, image):
        height, width = image.shape
        CLAHE_object = cv.createCLAHE(clipLimit=2, tileGridSize=(width//200, height//200)) # parameters derived via trial and error on Fiji
        return CLAHE_object.apply(image)

    def _pre_processing(self, image):
        """applies gaussian blur, rolling ball bg subtraction, then CLAHE"""
        img_postGauss = cv.GaussianBlur(image, (0, 0), 0.5) # parameters derived via trial and error on Fiji
        print("Gaussian Blur Applied")
        img_postRBBS = self._subtract_background(img_postGauss)
        print("Background Subtracted")
        img_postCLAHE = self. _apply_CLAHE(img_postRBBS)
        print("CLAHE Applied")
        return img_postCLAHE

    def _classification(self, image):
        """apply pretrained random forest classifier on image"""
        """classifier trained via labkit so needs to run using scyjava"""
        # headless FiJi classifier
        java_img = self.ij.py.to_dataset(image) # convert the np array image to a java image
        java_probability_map = self.segmenter.probabilityMap(java_img.getImgPlus())
        probability_arr = np.asarray(self.ij.py.from_java(java_probability_map)) # convert java probability map into a 3d array
        print("Probability Map Generated")
        pmap_dferrite = probability_arr[..., 0]
        pmap_bakelite = probability_arr[..., 1]
        pmap_martensite = probability_arr[..., 2]
        return pmap_dferrite, pmap_bakelite, pmap_martensite
    
    def _statistics_calcs(self, mask):
        """calculates the % of delta-ferrite in the overall image"""
        """concatenates image characteristics into text file"""
        df_perc = np.mean(mask)*100
        with open(f'prod_output/img_properties.txt', 'a') as f:
            f.write(f'{self.filename},Delta Ferrite Percentage,{df_perc}\n')
        return 

    def _bin_close(self, mask, radius, its):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius, radius))
        closed_mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_CLOSE, kernel, iterations=its)
        return closed_mask

    def _bin_open(self, mask):
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        opened_mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, kernel)
        return opened_mask

    def _bakelite_postprocess(self, pmap_dferrite, pmap_bakelite, image):
        """combines delta ferrite and bakelite probability maps, while excluding the darkest regions, so"""
        pm_combined = np.clip(pmap_dferrite + pmap_bakelite, 0, 1) # combines d-ferrite and bakelite maps (so dark d-ferrite isn't excluded)
        not_b = image > 30 # generates a boolean mask for very dark regions
        pm_combined = pm_combined * not_b # removes very dark regions from overall mask
        return pm_combined

    def _post_processing(self, pmap_dferrite, pmap_bakelite, pmap_martensite, raw_image):
        """process probability maps to conservatively identify delta ferrite"""
        """apply binary processes on pmap_dferrite to fully identify grains"""
        """produce binary masks for each, original png + mask overlay"""
        pm_df = self._bakelite_postprocess(pmap_dferrite, pmap_bakelite, raw_image)
        pm_df_gau = cv.GaussianBlur(pm_df, (0,0), 0.5)
        pm_df_conservative = apply_hysteresis_threshold(pm_df_gau, low=0.55, high=0.9)
        pm_df_closed = self._bin_close(pm_df_conservative, 7, 1)
        pm_df_closed = pm_df_closed.astype(bool)
        mask_filled = remove_small_holes(pm_df_closed, max_size=1500)
        pm_df_opened = self._bin_open(mask_filled)
        pm_df_closed2 = self._bin_close(pm_df_opened, 15, 3)
        pm_df_closed2 = pm_df_closed2.astype(bool)
        mask_filled2 = remove_small_holes(pm_df_closed2, max_size=3000)
        pm_df_opened = self._bin_open(mask_filled2)
        self._create_masked_image(raw_image, pm_df_opened)
        return

    def _post_processing_b64(self, pmap_dferrite, pmap_bakelite, pmap_martensite, raw_image):
        """process probability maps to conservatively identify delta ferrite"""
        """apply binary processes on pmap_dferrite to fully identify grains"""
        """produce binary masks for each, original png + mask overlay"""
        pm_df = self._bakelite_postprocess(pmap_dferrite, pmap_bakelite, raw_image)
        pm_df_gau = cv.GaussianBlur(pm_df, (0,0), 0.5)
        pm_df_conservative = apply_hysteresis_threshold(pm_df_gau, low=0.55, high=0.9)
        pm_df_closed = self._bin_close(pm_df_conservative, 7, 1)
        pm_df_closed = pm_df_closed.astype(bool)
        mask_filled = remove_small_holes(pm_df_closed, max_size=1500)
        pm_df_opened = self._bin_open(mask_filled)
        pm_df_closed2 = self._bin_close(pm_df_opened, 15, 3)
        pm_df_closed2 = pm_df_closed2.astype(bool)
        mask_filled2 = remove_small_holes(pm_df_closed2, max_size=3000)
        pm_df_opened = self._bin_open(mask_filled2)
        img_properties_b64, output_masked_b64 = self._create_masked_image_b64(raw_image, pm_df_opened)       
        return img_properties_b64, output_masked_b64 

    def _save_pmap(self, filename, pmap):
        """convert probability map into an 8 bit png"""
        img_8b = np.clip(pmap * 255, 0, 255).astype(np.uint8)
        cv.imwrite(filename, img_8b)
        return

    def _save_pmap_b64(self, pmap):
        """convert pmap into 8 bit png encoded in b64"""
        img_8b = np.clip(pmap * 255, 0, 255).astype(np.uint8)
        ok, buffer = cv.imencode(".png", img_8b)
        return base64.b64encode(buffer).decode("utf-8")

    def _create_masked_image(self, image, mask):
        """apply delta-ferrite mask over greyscale image"""
        mask = mask.astype(bool)
        """produce output properties file"""
        self._statistics_calcs(mask)
        """produce output image"""
        base = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        rgb = base.copy()
        rgb[mask] = (0, 0, 255)
        blend = cv.addWeighted(rgb, 0.4, base, 0.6, 0)
        success = cv.imwrite(f'C:/Users/William/Desktop/Processed/{self.img_name}_overlay.png', blend) # production output
        if not success:
            raise IOError("Could not save image to directory.")
        return

    def _create_masked_image_b64(self, image, mask):
        """apply delta-ferrite mask over greyscale image, export as b64"""
        mask = mask.astype(bool)
        df_perc = np.mean(mask)*100
        img_properties_b64 = base64.b64encode((f'Delta Ferrite Percentage,{df_perc}').encode("utf-8")).decode("utf-8")
        base = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        rgb = base.copy()
        rgb[mask] = (0, 0, 255)
        blend = cv.addWeighted(rgb, 0.4, base, 0.6, 0)
        ok, blend_enc = cv.imencode(".png", blend)
        output_masked_b64 = base64.b64encode(blend_enc).decode("utf-8")
        return img_properties_b64, output_masked_b64

    def pipeline_test(self, img_path):
        """testing pipeline up to _classification step"""
        img_base = os.path.basename(img_path)
        self.img_name = os.path.splitext(img_base)[0]
        self.filename = self.img_name
        print(self.img_name)
        image = self._image_path_to_np_arr(img_path)
        print("Starting Pre-Processing")
        img_postprepr = self._pre_processing(image)
        print("Starting Classification")
        pm_df, pm_b, pm_m = self._classification(img_postprepr)
        print("Classification Finished")
        self._post_processing(pm_df, pm_b, pm_m, image)
        print("Masked Image Exported")
        np.save("pmaps.npy", np.stack([pm_df, pm_b, pm_m]))   # save pmaps for testing
        self._save_pmap(f'outputs/im_pm_df_{self.img_name}.png', pm_df)
        self._save_pmap(f'outputs/im_pm_b_{self.img_name}.png', pm_b)
        self._save_pmap(f'outputs/im_pm_m_{self.img_name}.png', pm_m)
        return

    def pipeline_production(self, inp_img_arr):
        """
        production output: exports df probablility map, overlayed mask and img properties csv (as b64)
        takes numpy array of initial image as function input.
        """
        img_postprepr=self._pre_processing(inp_img_arr)
        pm_df, pm_b, pm_m = self._classification(img_postprepr)
        img_properties_b64, output_masked_b64 = self._post_processing_b64(pm_df, pm_b, pm_m, inp_img_arr)
        pm_df_b64 = self._save_pmap_b64(pm_df)
        return img_properties_b64, output_masked_b64, pm_df_b64

    def _pipeline_production_nob64(self, inp_img_arr, img_path):
        """
        converted production pipeline without base64 output
        """
        img_base = os.path.basename(img_path)
        self.img_name = os.path.splitext(img_base)[0]
        print(self.img_name)
        img_postprepr=self._pre_processing(inp_img_arr)
        pm_df, pm_b, pm_m = self._classification(img_postprepr)
        self._post_processing(pm_df, pm_b, pm_m, inp_img_arr)
        self._save_pmap(f'C:/Users/William/Desktop/Processed/{self.img_name}_df_map.png',pm_df,)        

    def pipeline_production_pretest(self, img_path):
        """testing pipeline_production's output for implementation in test.py script (non base64 implementation)"""
        self.filename = os.path.split(img_path)[1]
        inp_img_arr = self._image_path_to_np_arr(img_path)
        self._pipeline_production_nob64(inp_img_arr, img_path)
        return
    
    # debugging / image generation for report section:

    def _export_stage(self, image, stage_name, output_dir):
        """saves an image at a certain stage as a png"""
        arr = np.asarray(image)
        """normalising to 8 bit binary, depending on input datatype"""
        if arr.dtype == bool:
            img_8b = arr.astype(np.uint8) * 255 # if a boolean multiply by 255 to become 8-bit
        elif np.issubdtype(arr.dtype, np.floating): # checks if the image is a float
            if arr.max() <= 1: #checks if the image is a probability map
                scale = 255
            else:
                scale = 1
            img_8b = np.clip(arr * scale, 0, 255).astype(np.uint8) # clips to 8-bit range and converts to binary
        else:
            img_8b = np.clip(arr, 0, 255).astype(np.uint8) # clips to 8-bit range and converts to binary
        out_path = os.path.join(output_dir, f"{self.img_name}_{stage_name}.png")
        cv.imwrite(out_path, img_8b)
        return img_8b

    def _pipeline_breakdown(self, img_path):
        """Runs the pipeline and saves an image at every stage for report figures."""
        output_dir = "outputs/stages"
        img_base = os.path.basename(img_path)
        self.img_name = os.path.splitext(img_base)[0]
        """image input"""
        image = self._image_path_to_np_arr(img_path)
        self._export_stage(image, "00_raw", output_dir)
        """preprocessing"""
        img_postGauss = cv.GaussianBlur(image, (0, 0), 0.5)
        self._export_stage(img_postGauss, "01_gauss_blur", output_dir)
        img_postRBBS = self._subtract_background(img_postGauss)
        self._export_stage(img_postRBBS, "02_rolling_ball", output_dir)
        img_postCLAHE = self._apply_CLAHE(img_postRBBS)
        self._export_stage(img_postCLAHE, "03_clahe", output_dir)
        """probability maps"""
        pm_df, pm_b, pm_m = self._classification(img_postCLAHE)
        self._export_stage(pm_df, "04_pmap_dferrite", output_dir)
        self._export_stage(pm_b, "05_pmap_bakelite", output_dir)
        self._export_stage(pm_m, "06_pmap_martensite", output_dir)
        "postprocessing"
        pm_combined = self._bakelite_postprocess(pm_df, pm_b, image)
        self._export_stage(pm_combined, "07_combined_no_pores", output_dir)
        pm_df_gau = cv.GaussianBlur(pm_combined.astype(np.float32), (0, 0), 0.5)
        self._export_stage(pm_df_gau, "08_pmap_gauss", output_dir)
        pm_df_conservative = apply_hysteresis_threshold(pm_df_gau, low=0.55, high=0.9) # adjusted hysteresis threshold
        self._export_stage(pm_df_conservative, "09_hysteresis", output_dir)
        pm_df_closed = self._bin_close(pm_df_conservative, 7, 1).astype(bool)
        self._export_stage(pm_df_closed, "10_bin_close", output_dir)
        mask_filled = remove_small_holes(pm_df_closed, max_size=1500)
        self._export_stage(mask_filled, "11_fill_holes", output_dir)
        pm_df_opened = self._bin_open(mask_filled).astype(bool)        
        self._export_stage(pm_df_opened, "12_bin_open", output_dir)
        pm_df_closed2 = self._bin_close(pm_df_opened, 10, 1).astype(bool)
        mask_filled2 = remove_small_holes(pm_df_closed2, max_size=1000)
        self._export_stage(mask_filled2, "13_fill_holes_2", output_dir)
        pm_df_opened2 = self._bin_open(mask_filled2).astype(bool)
        self._export_stage(pm_df_opened2, "14_bin_open_2", output_dir)
        """final export"""
        base = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        rgb = base.copy()
        rgb[pm_df_opened2.astype(bool)] = (0, 0, 255)
        blend = cv.addWeighted(rgb, 0.4, base, 0.6, 0)
        self._export_stage(blend, "14_final_overlay", output_dir)
        return

    def _preprocessing_output(self, img_path):
        """preprocessing output for reclassification"""
        img_base = os.path.basename(img_path)
        img_name = os.path.splitext(img_base)[0]
        image = self._image_path_to_np_arr(img_path)
        img_postprepr = self._pre_processing(image)
        cv.imwrite(f'Preclassified Exp/preclassification_{img_name}.png', img_postprepr)
        return