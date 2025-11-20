import os
import clip
import torch
from torchvision.datasets import ImageFolder
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import default_loader

import torchvision
from tqdm import tqdm
import numpy as np
from clip.custom_quant.quant import QAct, QLinear 
from clip.custom_quant.activation import PoT_GELU 
from clip.custom_quant.layernorm import IntLayerNorm
from clip.custom_quant.softmax import IntMAX
import argparse


class ClasswiseOneImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.classes = []
        self.transform = transform
        self.loader = default_loader

        for class_name in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            for fname in os.listdir(class_path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_path, fname)
                    self.samples.append((img_path, class_name))
                    self.classes.append(class_name)
                    break  
          
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, class_name = self.samples[idx]
        target = self.class_to_idx[class_name]
        image = self.loader(path)
        if self.transform:
            image = self.transform(image)
        return image, target



def zeroshot_classifier(model,classnames, templates):
    with torch.no_grad():
        zeroshot_weights = []
        for classname in tqdm(classnames):
            texts = [template.format(classname) for template in templates] #format with class
            texts = clip.tokenize(texts).cuda() #tokenize
            class_embeddings = model.encode_text(texts) #embed with text encoder
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights

def accuracy(output, target, topk=(1,)):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [float(correct[:k].reshape(-1).float().sum(0, keepdim=True).cpu().numpy()) for k in topk]


## Class / Prompt load
def load_class_prompt():
    def load_list_from_txt(filepath):
        with open(filepath, "r") as f:
            content = f.read()
            return eval(content)

    imagenet_class_file = "imagenet_class.txt"
    imagenet_template_file = "imagenet_template.txt"

    imagenet_classes = load_list_from_txt(imagenet_class_file)
    imagenet_templates = load_list_from_txt(imagenet_template_file)

   
   

    return imagenet_classes , imagenet_templates

def main(args):
    ## Option Parser
    is_calib = args.calib
    is_quant = args.quant
    model_name = args.model
    batch_size = args.batch_size
    calib_batch_size = args.calib_batch_size
    imagenet_val_path = args.test_set
    imagenet_train_path = args.train_set


    ## Clip Prompt / Class Infor Load
    imagenet_classes, imagenet_templates = load_class_prompt()
    print(imagenet_classes[:5])
    print(imagenet_templates[:3])
    print(f"{len(imagenet_classes)} classes, {len(imagenet_templates)} templates")

    ## Model Load
    model, preprocess = clip.load(model_name)

    ## Test Set Load
    dataset = datasets.ImageFolder(root=imagenet_val_path, transform=preprocess)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4,drop_last=True)
    print("data load done...")

    input_resolution = model.visual.input_resolution
    context_length = model.context_length
    vocab_size = model.vocab_size

    print("Model parameters:", f"{np.sum([int(np.prod(p.shape)) for p in model.parameters()]):,}")
    print("Input resolution:", input_resolution)
    print("Context length:", context_length)
    print("Vocab size:", vocab_size)

    zeroshot_weights = zeroshot_classifier(model,imagenet_classes, imagenet_templates)
    
    ## Calibration Step
    if is_calib : 
        print("Calibration Start...")
        calib_dataset = ClasswiseOneImageDataset(root_dir=imagenet_train_path, transform=preprocess)
        calib_dataloader = DataLoader(calib_dataset, batch_size=calib_batch_size, shuffle=False, num_workers=4,drop_last=True)
        
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, (QAct)):
                    module.calibrate = True

            pbar = tqdm(calib_dataloader, desc="Calibration")
            for i, (images, target) in enumerate(pbar):
                images = images.cuda()
                target = target.cuda()
                image_features = model.encode_image(images)

            for name, module in model.named_modules():
                if isinstance(module, (QAct)):
                    module.calibrate = False
    # Quant
    modules_to_check = (QLinear, QAct)

    if args.int_act: 
        modules_to_check = modules_to_check + (PoT_GELU,)
    if args.int_norm:
        modules_to_check = modules_to_check + (IntLayerNorm,)
    if args.int_softmax:
        modules_to_check = modules_to_check + (IntMAX,)
    

    if is_quant:
        print("Quant Apply...")
        for name, module in model.named_modules():
            if isinstance(module, modules_to_check):
                module.convert_quant()

        ## Approximation Coeff Make
        for name, module in model.named_modules():
            if isinstance(module, PoT_GELU):
                module.coeff_make = True

        pbar = tqdm(calib_dataloader, desc="Make Approximation Coeef")
        for i, (images, target) in enumerate(pbar):
            images = images.cuda()
            target = target.cuda()
            image_features = model.encode_image(images)
            break
        for name, module in model.named_modules():
            if isinstance(module, PoT_GELU):
                module.coeff_make = False
    
    with torch.no_grad():
        correct1, correct5, n = 0., 0., 0.
        pbar = tqdm(dataloader, desc="Evaluating")

        for i, (images, target) in enumerate(pbar):
            images = images.cuda()
            target = target.cuda()

            # prediction
            image_features = model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            logits = 100. * image_features @ zeroshot_weights

            # raw correct counts
            acc1, acc5 = accuracy(logits, target, topk=(1, 5))  # returns correct counts

            batch_size = images.size(0)
            correct1 += acc1
            correct5 += acc5
            n += batch_size

            top1_avg = correct1 / n * 100
            top5_avg = correct5 / n * 100
            pbar.set_postfix({
                "Top-1 Acc": f"{top1_avg:.2f}%",
                "Top-5 Acc": f"{top5_avg:.2f}%"
            })

    final_top1 = correct1 / n * 100
    final_top5 = correct5 / n * 100

    print(f"Final Top-1 accuracy: {final_top1:.2f}%")
    print(f"Final Top-5 accuracy: {final_top5:.2f}%")

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant", action="store_true", help="Enable quantization")
    parser.add_argument("--calib", action="store_true", help="Enable calibration")
    parser.add_argument("--int_norm", action="store_true", help="Enable LN Approximation")
    parser.add_argument("--int_act", action="store_true", help="Enable GELU Approximation")
    parser.add_argument("--int_softmax", action="store_true", help="Enable Softmax Approximation")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g. ViT-L/14, ViT-B/32)")
    
    parser.add_argument("--train_set", type=str, required=True, help="Imagenet Train Set Directory (For Calibration)")
    parser.add_argument("--test_set", type=str, required=True, help="Imagenet Test Set Directory (For Calibration)")

    parser.add_argument('--calib_batch_size', default=32, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    args = parser.parse_args()

    main(args)