"""Train a separate 74-class MobileNetV3 crop recognizer from DigiGreen.

Augmentations are applied online to training photos only. SHA-256 image IDs
remain the split unit; singleton crops are training-only and explicitly marked
unevaluated instead of being assigned fabricated test scores.
"""
from __future__ import annotations
import argparse, csv, json, random, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'data/processed/cleaned_annotations.csv'
DATA=ROOT/'data/plant_disease/digigreen'
WEIGHTS=Path(torch.hub.get_dir())/'checkpoints'/'mobilenet_v3_small-047dcff4.pth'
SIZE=160

def make_splits(rows, seed):
    grouped=defaultdict(list)
    for row in rows: grouped[row['canonical_crop']].append(row)
    rng=random.Random(seed); train=[]; val=[]; test=[]; class_split={}
    for label, items in grouped.items():
        rng.shuffle(items); n=len(items)
        if n < 4:
            ntest=1 if n==2 else 0; nval=0
        else:
            ntest=max(1,round(n*.15)); nval=max(1,round(n*.1))
            if ntest+nval>=n: ntest=1;nval=1
        tr=items[:n-ntest-nval]; va=items[n-ntest-nval:n-ntest] if nval else []; te=items[n-ntest:] if ntest else []
        train.extend(tr);val.extend(va);test.extend(te)
        class_split[label]={'unique_images':n,'train':len(tr),'validation':len(va),'test':len(te),'evaluation_status':'held_out' if te else 'training_only_insufficient_images'}
    ids=[r['image_id'] for group in (train,val,test) for r in group]
    if len(ids)!=len(set(ids)): raise ValueError('Image hash leakage across train/validation/test splits.')
    return train,val,test,class_split

class Images(Dataset):
    def __init__(self,rows,names,training):
        self.rows=rows;self.idx={n:i for i,n in enumerate(names)}
        ops=[transforms.Resize((SIZE,SIZE))]
        if training: ops += [transforms.RandomHorizontalFlip(.5),transforms.RandomVerticalFlip(.15),transforms.RandomRotation(18),transforms.ColorJitter(.2,.2,.18,.04)]
        ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.tf=transforms.Compose(ops)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]; path=DATA/row['image_path']
        with Image.open(path) as im: x=self.tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,self.idx[row['canonical_crop']]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=16);ap.add_argument('--batch-size',type=int,default=32);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--output',type=Path,default=ROOT/'models/crop_recognition_74.pt');a=ap.parse_args()
    if not WEIGHTS.is_file(): raise SystemExit(f'Cached MobileNetV3 weights missing: {WEIGHTS}; no download attempted.')
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    with MANIFEST.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    rows=[r for r in rows if r.get('image_valid','').casefold() in {'true','1'} and r.get('canonical_crop') and r.get('crop_conflict','').casefold()!='true' and (DATA/r['image_path']).is_file()]
    names=sorted({r['canonical_crop'] for r in rows},key=str.casefold)
    if len(names)!=74: raise SystemExit(f'Expected all 74 crop labels, found {len(names)}.')
    tr,va,te,stats=make_splits(rows,a.seed)
    train_ds=Images(tr,names,True);val_ds=Images(va,names,False);test_ds=Images(te,names,False)
    counts=Counter(r['canonical_crop'] for r in tr);sample_weights=torch.DoubleTensor([1/counts[r['canonical_crop']] for r in tr])
    sampler=WeightedRandomSampler(sample_weights,len(sample_weights),replacement=True)
    train_dl=DataLoader(train_ds,batch_size=a.batch_size,sampler=sampler,num_workers=0)
    val_dl=DataLoader(val_ds,batch_size=a.batch_size,shuffle=False,num_workers=0)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=models.mobilenet_v3_small(weights=None)
    pretrained=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    pretrained.pop('classifier.3.weight',None);pretrained.pop('classifier.3.bias',None)
    model.load_state_dict(pretrained,strict=False)
    model.classifier[3]=nn.Linear(model.classifier[3].in_features,len(names))
    for p in model.features.parameters(): p.requires_grad=False
    for p in model.features[-1].parameters(): p.requires_grad=True
    model.to(device);opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-3,weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss();best=-1;best_state=None;started=time.time()
    for epoch in range(a.epochs):
        model.train()
        for x,y in train_dl: opt.zero_grad(set_to_none=True);loss_fn(model(x.to(device)),y.to(device)).backward();opt.step()
        model.eval();ys=[];ps=[]
        with torch.inference_mode():
            for x,y in val_dl: ys.extend(y.tolist());ps.extend(model(x.to(device)).argmax(1).cpu().tolist())
        score=accuracy_score(ys,ps) if ys else -1
        print(json.dumps({'epoch':epoch+1,'validation_accuracy':score,'validation_images':len(ys)}),flush=True)
        if score>best: best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is not None:model.load_state_dict(best_state)
    model.eval();actual=[];pred=[]
    with torch.inference_mode():
        for x,y in test_ds: actual.append(y);pred.append(int(model(x.unsqueeze(0).to(device)).argmax(1).cpu()))
    report=classification_report(actual,pred,labels=list(range(len(names))),target_names=names,output_dict=True,zero_division=0) if actual else {}
    evaluation={'test_images':len(actual),'accuracy':float(accuracy_score(actual,pred)) if actual else None,'classification_report':report,'per_crop':{n:({'support':int(report[n]['support']),'accuracy':report[n]['recall'],'status':'held_out'} if report and report[n]['support'] else {'support':0,'accuracy':None,'status':'not_testable_insufficient_images'}) for n in names}}
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),a.output)
    metadata={'model':'MobileNetV3 Small','model_version':'digigreen-74crop-v1','classes':names,'class_counts':stats,'image_size':SIZE,'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},'split_unit':'SHA-256 unique image id, disjoint splits','augmentation':'training-only random flips/rotation/color jitter; class-balanced replacement sampler; no synthetic images written','pretrained_checkpoint':str(WEIGHTS.name),'device':str(device),'epochs':a.epochs,'best_validation_accuracy':best if best>=0 else None,'evaluation':evaluation,'trained_seconds':round(time.time()-started,2),'caveats':['Synthetic views are augmentations of original photos, not independent evidence.','Crops without held-out originals are marked not_testable.','Rare classes can be memorized; scores are not calibrated probabilities or field validation.']}
    (ROOT/'models/crop_recognition_74_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    (ROOT/'reports/crop_recognition_74_evaluation.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps({'model':str(a.output),'classes':len(names),'train':len(tr),'validation':len(va),'test':len(te),'validation_accuracy':metadata['best_validation_accuracy'],'test_accuracy':evaluation['accuracy'],'testable_crops':sum(x['status']=='held_out' for x in evaluation['per_crop'].values()),'seconds':metadata['trained_seconds']},indent=2),flush=True)
if __name__=='__main__': main()
