import numpy as np
import cv2 as cv

pm_df, pm_b, pm_m = np.load("pmaps.npy")
mask = pm_df > 0.5
top = (pm_df > pm_m) & (pm_df > pm_b)
both = mask & top
np.count_nonzero(mask)

def _save_pmap(filename, pmap):
    """convert probability map into an 8 bit png"""
    img_8b = np.clip(pmap * 255, 0, 255).astype(np.uint8)
    cv.imwrite(filename, img_8b)
    return

def _create_masked_image(image, mask):
    """apply masks over greyscale image"""
    mask = mask.astype(bool)
    base = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    rgb = base.copy()
    rgb[mask] = (0, 0, 255)
    blend = cv.addWeighted(rgb, 0.4, base, 0.6, 0)
    return blend

img = cv.imread('sample_2_weld.tif', cv.IMREAD_GRAYSCALE)
cv.imwrite('mask.png', mask.astype(np.uint8) * 255)
cv.imwrite('overlay.png', _create_masked_image(img, mask))

_save_pmap('im_pm_df_new.png', mask)
#_save_pmap('im_pm_b.png', pm_b)
#_save_pmap('im_pm_m.png', pm_m)