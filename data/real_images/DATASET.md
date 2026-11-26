# Real Image Dataset — Acquisition Notes

## Images in this directory

The 19 JPEG images (`00001.jpg` – `00062.jpg`, ~5–7 KB each, 227×227 px) are
concrete crack photographs used as an independent evaluation dataset for
CrackGauge segmentation profiles.

## Source

These images are cropped thumbnails from the publicly available
**SDNET2018** structural crack dataset:

> Dorafshan, S., Thomas, R. J., & Maguire, M. (2018).
> *SDNET2018: An annotated image dataset for non-contact
> concrete crack detection using deep convolutional neural networks*.
> Data in Brief, 21, 1664–1668.
> https://doi.org/10.1016/j.dib.2018.11.015
>
> Dataset repository: https://digitalcommons.usu.edu/all_datasets/48/

## License

SDNET2018 is published under the
**Creative Commons Attribution 4.0 International (CC BY 4.0)** license.
Full license text: https://creativecommons.org/licenses/by/4.0/

**Attribution requirement:** If you publish work using these images, cite
the Data in Brief paper above and credit the Utah State University Digital
Commons repository.

## Ground-truth mask

`data/ground_truth/00001_mask.png` is a manual binary segmentation mask
created by the CrackGauge development team for the single annotated
evaluation case (`00001.jpg`).  It is an original work and is not part of
the SDNET2018 dataset.

## Limitations

- Only 1 of 19 images has an annotated ground-truth mask.
- These thumbnails are small (227×227 px) and may not represent the full
  diversity of crack types and lighting conditions in production deployment.
- Physical crack-comparator calibration has not been performed on these images.
