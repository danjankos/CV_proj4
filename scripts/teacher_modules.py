"""Small independently testable repair and restoration-value modules."""
import torch
from torch import nn
import torch.nn.functional as F

def block(ci,co):
    return nn.Sequential(nn.Conv2d(ci,co,3,padding=1),nn.GroupNorm(8,co),nn.SiLU(),nn.Conv2d(co,co,3,padding=1),nn.GroupNorm(8,co),nn.SiLU())

class ArtifactAdapter(nn.Module):
    def __init__(self):
        super().__init__();self.e0=block(9,32);self.e1=block(32,64);self.e2=block(64,128);self.e3=block(128,256)
        self.d2=block(384,128);self.d1=block(192,64);self.d0=block(96,32);self.out=nn.Conv2d(32,3,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def forward(self,image,ref0,ref1):
        x0=self.e0(torch.cat([image,ref0,ref1],1));x1=self.e1(F.avg_pool2d(x0,2));x2=self.e2(F.avg_pool2d(x1,2));x3=self.e3(F.avg_pool2d(x2,2))
        x=self.d2(torch.cat([F.interpolate(x3,size=x2.shape[-2:],mode='bilinear',align_corners=False),x2],1))
        x=self.d1(torch.cat([F.interpolate(x,size=x1.shape[-2:],mode='bilinear',align_corners=False),x1],1))
        x=self.d0(torch.cat([F.interpolate(x,size=x0.shape[-2:],mode='bilinear',align_corners=False),x0],1))
        return (image+.25*torch.tanh(self.out(x))).clamp(0,1)

class ReliabilityHead(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(16,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(32,1,3,padding=4,dilation=4))
    def forward(self,x):return self.net(x)

class FusionHead(ReliabilityHead):
    """Predict a bounded mixture of two frozen restoration experts."""

def fusion_features(p,depth_denominator=None):
    depth=p['depth'];valid=depth>0
    den=depth_denominator if depth_denominator is not None else (depth[valid].median() if valid.any() else depth.new_tensor(1.))
    den=torch.as_tensor(den,device=depth.device,dtype=depth.dtype)
    depth=torch.log1p(depth.clamp_min(0)/den.clamp_min(1e-6)).clamp(max=5)/5
    features=torch.cat([p['render'],p['difix'],p['syncfix'],(p['syncfix']-p['difix']).abs(),
        p['confidence'][:,None],p['seen'][:,None].float(),p['alpha'][:,None],depth[:,None]],1)
    assert features.shape[1]==16 and torch.isfinite(features).all()
    return features

def value_features(p):
    depth=p['depth'];valid=depth>0;den=depth[valid].median() if valid.any() else depth.new_tensor(1.)
    depth=torch.log1p(depth.clamp_min(0)/den.clamp_min(1e-6)).clamp(max=5)/5
    features=torch.cat([p['render'],p['restored'],(p['restored']-p['render']).abs(),(p['cand0']-p['cand1']).abs(),
        p['confidence'][:,None],p['seen'][:,None].float(),p['alpha'][:,None],depth[:,None]],1)
    assert features.shape[1]==16 and torch.isfinite(features).all()
    return features

def value_labels(p):
    improvement=(p['render']-p['target']).abs().mean(1,keepdim=True)-(p['restored']-p['target']).abs().mean(1,keepdim=True)
    return torch.sigmoid(F.avg_pool2d(improvement,9,stride=1,padding=4)/.02)
