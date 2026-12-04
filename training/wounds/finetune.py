"""Fine-tune the tiny wound baseline; retain the frozen model unless validation improves."""
import argparse, hashlib, json, random, time
from pathlib import Path
import torch
from torch import nn
from pilot import WoundNet, tensor, metrics
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=12);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(42);random.seed(42);torch.set_num_threads(1)
report=json.loads((a.run/'manifest.json').read_text());(a.out/'manifest.json').write_text(json.dumps(report,indent=2))
model=WoundNet();checkpoint=torch.load(a.run/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(checkpoint['state_dict'])
best=checkpoint['validation']['mean_dice'];torch.save(checkpoint,a.out/'best.pt')
rows={s:[r for r in report['samples'] if r['split']==s] for s in ['train','validation']}
opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.01);history=[];started=time.time();stale=0
for epoch in range(a.epochs):
    model.train()
    # Keep pretrained running statistics fixed with this small clinical dataset.
    for module in model.modules():
        if isinstance(module,nn.BatchNorm2d): module.eval()
    order=torch.randperm(len(rows['train'])).tolist();total=0
    for i in range(0,len(order),8):
        group=[rows['train'][j] for j in order[i:i+8]]
        x=torch.stack([tensor(a.data/r['image']) for r in group]);y=torch.stack([tensor(a.data/r['label'],True) for r in group])
        if random.random()<.5: x=x.flip(-1);y=y.flip(-1)
        x=(x*random.uniform(.9,1.1)).clamp(0,1)
        logits=model(x);prob=logits.sigmoid()
        loss=nn.functional.binary_cross_entropy_with_logits(logits,y)+(1-(2*(prob*y).sum((1,2,3))+1)/(prob.sum((1,2,3))+y.sum((1,2,3))+1)).mean()
        opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach())*len(group)
    model.eval();pred=[];truth=[]
    with torch.no_grad():
        for i in range(0,len(rows['validation']),8):
            group=rows['validation'][i:i+8]
            pred.append(model(torch.stack([tensor(a.data/r['image']) for r in group])))
            truth.append(torch.stack([tensor(a.data/r['label'],True) for r in group]))
    result=metrics(torch.cat(pred),torch.cat(truth));row={'epoch':epoch+1,'validation':result,'loss':total/len(order)};history.append(row)
    print(json.dumps(row),flush=True)
    if result['mean_dice']>best:
        best=result['mean_dice'];stale=0
        torch.save({'state_dict':model.state_dict(),'epoch':epoch+1,'validation':result,'purpose':'FUSeg chronic wound localization research only'},a.out/'best.pt')
    else: stale+=1
    (a.out/'history.json').write_text(json.dumps(history,indent=2))
    if stale>=4: break
summary={'best_validation_dice':best,'baseline_validation_dice':checkpoint['validation']['mean_dice'],
    'parameters':sum(p.numel() for p in model.parameters()),'elapsed_seconds':time.time()-started,
    'checkpoint_sha256':hashlib.sha256((a.out/'best.pt').read_bytes()).hexdigest(),
    'source_checkpoint_sha256':hashlib.sha256((a.run/'best.pt').read_bytes()).hexdigest(),
    'test_status':'No independent test evaluated; all model selection uses validation.',
    'limitations':report['limitations']}
(a.out/'result.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
