"""Prepare QNN XSeg calibration tensors from aligned BGR face-crop images.

Usage:
    python work/device/make_xseg_calib.py /path/to/aligned-crops

The first 80% of sorted crops go to work/calib/xseg, the remainder to
work/calib/xseg_heldout. Inputs are resized exactly as FaceFusion does, then
written as float32 BGR NHWC [0,1] tensors for the XSeg ONNX graph.
"""
import glob
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SIZE = 256


def main():
	if len(sys.argv) != 2:
		raise SystemExit(__doc__)

	source = os.path.abspath(sys.argv[1])
	images = []
	for pattern in ('*.png', '*.jpg', '*.jpeg', '*.webp', '*.bmp'):
		images.extend(glob.glob(os.path.join(source, pattern)))
	images = sorted(set(images))
	if len(images) < 2:
		raise SystemExit('need at least two aligned face crops in %s' % source)

	cut = max(1, int(len(images) * 0.8))
	cut = min(cut, len(images) - 1)
	sets = (('xseg', images[:cut]), ('xseg_heldout', images[cut:]))
	for name, _ in sets:
		out_dir = os.path.join(ROOT, 'calib', name)
		if glob.glob(os.path.join(out_dir, '*.raw')):
			raise SystemExit('%s already contains raw files; move them aside before regenerating' % out_dir)
	for name, paths in sets:
		out_dir = os.path.join(ROOT, 'calib', name)
		os.makedirs(out_dir, exist_ok=True)
		for i, path in enumerate(paths):
			image = cv2.imread(path, cv2.IMREAD_COLOR)
			if image is None:
				raise SystemExit('cannot read %s' % path)
			image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
			tensor = image.astype(np.float32) / 255.0
			tensor.tofile(os.path.join(out_dir, 'xseg_%04d.raw' % i))
		print('%s: %d crops -> work/calib/%s' % (name, len(paths), name))

	print('Next: python work/qnn/make_calib_lists.py xseg')


if __name__ == '__main__':
	main()
