from pathlib import Path
import torch
import numpy as np
from PIL import Image
from dr.models import Detector
from dr.data import crop_retina

def compare(path,root='local/demo'):
    im=Image.open(path).convert('RGB')
    im=im if im.size==(256,256) else crop_retina(im)
    x=torch.tensor(np.array(im)).permute(2,0,1)[None].float()/255
    for name in ['original','full','distill']:
        saved=torch.load(Path(root)/(name+'.pt'),map_location='cpu',weights_only=True)
        model=Detector(pretrained=False).eval()
        model.load_state_dict(saved['state_dict'])
        acts=[]
        hook=model.net.layer4.register_forward_hook(lambda m,i,o:acts.append(o))
        score=model(x)[0,0]
        hook.remove()
        grad=torch.autograd.grad(score,acts[0])[0]
        cam=(acts[0]*grad.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
        cam=torch.nn.functional.interpolate(cam,(256,256),mode='bilinear')[0,0].detach().numpy()
        yield name,float(score.detach()),saved['cut'],np.array(im),cam
