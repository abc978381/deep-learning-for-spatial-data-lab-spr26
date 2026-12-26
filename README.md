# Deep Learning for Spatial Data Lab (Spring 2026)

A curated collection of PyTorch lab solutions (plus Midsem and Endsem practicals) from the **Deep Learning for Spatial Data Lab (Spring 2026)**. Each folder contains a cleaned solution notebook (`.ipynb`) named after its topic and a dedicated `README.md` summarizing the concepts covered, models, datasets, key results, and any post-submission fixes applied.

## Lab Notebooks

| Topic | Dataset | Models / Techniques | Notebook |
| --- | --- | --- | --- |
| PyTorch Tensors, Broadcasting & Autograd | Synthetic tensors | Masked reduction, matrix multiplication, computational graph, gradient shapes | [pytorch_tensors_broadcasting_autograd.ipynb](pytorch-tensors-broadcasting-and-autograd/) |
| ANN Regression | UCI Wine (`id=109`) | 4 MLP architectures (`ReLU`, `Tanh`, `LeakyReLU`, `Sigmoid`), batch size sweep (16/32/64) | [ann_regression_wine.ipynb](ann-regression-wine-dataset/) |
| Custom RMSProp, Losses & Regularization | California Housing | Custom `RMSPropOptimizer`, MSE/MAE/RMSE/R², L1/L2 penalties, `ReduceLROnPlateau`, early stopping | [custom_rmsprop_california_housing.ipynb](custom-rmsprop-losses-and-regularization/) |
| CNN Classification with BatchNorm & Dropout | CIFAR-10 | Baseline CNN vs. BatchNorm vs. Dropout, confusion matrix analysis | [cnn_cifar10_batchnorm_dropout.ipynb](cnn-cifar10-batchnorm-dropout/) |
| Transfer Learning | Caltech-256 (257 classes) | Baseline CNN vs. frozen AlexNet vs. partially fine-tuned AlexNet (differential LR) | [transfer_learning_caltech256_alexnet.ipynb](transfer-learning-caltech256-alexnet/) |
| Fine-Tuning, Grad-CAM & Adversarial Attacks | Oxford-IIIT Pet | ResNet-18 (`1×1` conv head), Grad-CAM saliency maps, targeted FGSM attack | [resnet18_gradcam_fgsm_oxford_pets.ipynb](resnet18-gradcam-and-fgsm-oxford-pets/) |
| Object Detection From Scratch | HelmetViolationsV2 (Plate / No Plate) | Custom grid-based YOLO vs. Faster R-CNN (RPN, anchors, RoI Pooling, NMS) | [yolo_vs_faster_rcnn_from_scratch.ipynb](object-detection-yolo-vs-faster-rcnn/) |
| Image Segmentation & Super-Resolution | Oxford-IIIT Pet | SimpleSegNet, Mini U-Net, Deeper U-Net, Refined U-Net (U-Net++-style), SRCNN, Residual SRCNN | [unet_segmentation_and_srcnn_super_resolution.ipynb](image-segmentation-unet-and-super-resolution-srcnn/) |
| 3D CNNs for Video Classification | UCF101 Subset (10 classes) | C3D, R(2+1)D from scratch, R3D-18 zero-shot temporal corruption & frozen-backbone fine-tuning | [3d_cnn_video_classification_ucf101.ipynb](video-classification-3d-cnns-ucf101/) |
| Self-Supervised Convolutional Autoencoders | CIFAR-10 | `ConvTranspose2d` vs. `Upsample + Conv2d` denoising AEs (Gaussian noise & random masking), latent extraction | [ssl_convolutional_autoencoders_cifar10.ipynb](self-supervised-convolutional-autoencoders-cifar10/) |
| Unpaired Image-to-Image Translation | Summer2Winter Yosemite | CycleGAN (ResNet generator, PatchGAN discriminator, LSGAN + cycle + identity loss) | [cyclegan_summer2winter_translation.ipynb](cyclegan-unpaired-image-translation/) |

## Exams (Midsem & Endsem)

| Exam | Topic | Dataset | Models / Techniques | Notebook |
| --- | --- | --- | --- | --- |
| Midsem (Sec A) | Pretrained Feature Extraction | CIFAR-10 | Frozen ResNet-18 (`1×1` conv head) vs. extracted-feature linear probe | [resnet18_feature_extraction_cifar10.ipynb](midsem-resnet18-feature-extraction-cifar10/) |
| Midsem (Sec B) | Residual FCN, Grad-CAM & FGSM | FER-2013 | Custom 2-layer residual fully convolutional CNN, Grad-CAM, targeted FGSM | [residual_fcn_gradcam_fgsm_fer2013.ipynb](midsem-residual-fcn-gradcam-fgsm-fer2013/) |
| Endsem (Sec A) | VAE-GAN + Jigsaw SSL Anomaly Detection | EuroSAT (Forest as normal) | VAE-GAN with dual Jigsaw pretext heads, ablation study, ROC-AUC & threshold analysis | [vaegan_jigsaw_anomaly_detection_eurosat.ipynb](endsem-vaegan-jigsaw-ssl-anomaly-detection-eurosat/) |
| Endsem (Sec B) | YOLOv8n Layer Freezing Ablation | COCO128 | Ultralytics `yolov8n.pt` fine-tuning with `freeze=10`, `freeze=5`, and `freeze=0` | [yolov8_layer_freezing_coco128.ipynb](endsem-yolov8-layer-freezing-ablation-coco128/) |

## Notes

- All notebooks were originally executed in Google Colab (GPU/CPU) and use PyTorch.
- Post-submission code bugs discovered during repo cleanup (e.g., double-softmax/double-sigmoid losses, shared-dataset transform overwrite, `GradCAM` layer mismatch, wrong plot variable, etc.) have been fixed directly in the notebooks and documented inside each folder's `README.md`. Saved outputs from the original Colab runs are retained unless explicitly noted as cleared.
- Oversized embedded outputs were compressed where needed so every notebook renders reliably on GitHub.
