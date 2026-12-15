# Manga Colorization Models

Code and notebooks from an ECS 174 team final project on grayscale-to-color manga translation. The experiments include U-Net baselines, conditional GAN training, and later ResNeXt-50 encoder runs. The [portfolio case study](https://ala-alawdi-portfolio.huedagate7.chatgpt.site/project?id=manga-colorization) lets visitors browse saved page outputs by model.

## Files

| File | Role |
| --- | --- |
| `training_baseline.ipynb` | U-Net baseline training and evaluation |
| `training_CGAN.ipynb` | Conditional GAN training |
| `training_GAN_exp5_LAB_.ipynb` | Experiment 5 LAB-space work |
| `training_GAN_exp7.ipynb` | Experiment 7 ResNeXt-50 GAN run and saved comparisons |
| `training_GAN_exp8.ipynb` | Experiment 8 run |
| [`manga_colorization_model_experiment_9.ipynb`](manga_colorization_model_experiment_9.ipynb) | Experiment 9 continuation with VGG-19 perceptual loss |
| `Color_UNet_Manga60M.ipynb`, `Manga_Colorization_V2.ipynb` | Earlier model development |
| `interference.ipynb` | Additional project notebook, named as in the source folder |
| `dataset_loader.py`, `dataset_loader1.py`, `1.py` | Supporting Python files from the source folder |

Every file from `D:\ECS174\Final_Project` is included. Experiment 9 was given a descriptive filename for publication. The source folder was not changed.

## Experiment 9 status

The Experiment 9 notebook defines a U-Net generator with an ImageNet-pretrained ResNeXt-50 encoder and a conditional discriminator. Training combines adversarial, L1 pixel, VGG-19 perceptual, and edge losses. It initializes from Experiment 7 checkpoints because Experiment 7 included VGG-19, while Experiment 8 did not. Its saved session shows three epochs of a planned five-epoch run, then an interruption; saved dataset-loading errors prevent the later test cell from reporting MAE, MSE, or PSNR.

The source notebook's large displayed comparison was byte-identical to the Experiment 7 figure. In this published copy, that stale output was removed and its plot title corrected to Experiment 9. The portfolio uses separately recorded Experiment 9 comparison images for three pages. Do not treat the removed figure or the incomplete notebook test cell as Experiment 9 evaluation evidence.

## Running the notebooks

These are research notebooks, not a packaged inference app. They were developed in Google Colab and refer to Google Drive paths. Install the packages in [requirements.txt](requirements.txt), use a compatible CUDA runtime, and update the data paths for your own environment. Experiment 9 also requires `gan_generator_exp7.pth` and `gan_discriminator_exp7.pth`. The dataset and model checkpoints are not included in this repository.

Some notebooks retain historical outputs or errors. The files have not been rerun for this publication, and different experiments may use different image resolutions or splits. Compare their saved visual results qualitatively unless a common evaluation setup has been verified.

