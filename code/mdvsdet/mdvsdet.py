"""MDVSDet (manuscript v1.3, III and Table X). Paddle RT-DETR R50-vd port.
Uses Apache-2.0 RT-DETR layers, local DAFDet's paired-source supervision idea.
None of the old calibration logic or geometric priors are used.
"""
from pathlib import Path
import types,sys,hashlib
import numpy as np
import paddle as P
from paddle import nn
from paddle.nn import functional as F

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'vendor/rt/ppdet'
# Avoid PaddleDetection's eager optional imports. Import exactly this pinned checkout.
for pkg in ('ppdet','ppdet.core','ppdet.modeling','ppdet.modeling.backbones',
            'ppdet.modeling.transformers','ppdet.modeling.heads','ppdet.modeling.losses','ppdet.utils'):
    directory=SRC.joinpath(*pkg.split('.')[1:])
    if pkg not in sys.modules:
        mod=types.ModuleType(pkg)
        mod.__path__=[str(directory)]
        mod.__file__=str(directory/'__init__.py')
        sys.modules[pkg]=mod
    elif Path(sys.modules[pkg].__file__).parent!=directory:
        raise RuntimeError('Mixed PaddleDetection checkouts')
from ppdet.modeling.backbones.resnet import ResNet
from ppdet.modeling.transformers.hybrid_encoder import HybridEncoder,TransformerLayer
from ppdet.modeling.transformers.rtdetr_transformer import RTDETRTransformer,PPMSDeformableAttention
from ppdet.modeling.transformers import utils as U
import ppdet.modeling.transformers as TF
for symbol in ['bbox_cxcywh_to_xyxy','sigmoid_focal_loss','varifocal_loss_with_logits']:
    setattr(TF,symbol,getattr(U,symbol))
from ppdet.modeling.transformers.matchers import HungarianMatcher
from ppdet.modeling.losses.detr_loss import DINOLoss,DETRLoss

# Visual, sonar, VSAQS, MADFD
ROWS={'optical':(1,0,0,0),'sonar':(0,1,0,0),'sum':(1,1,0,0),
      'vsaqs':(1,1,1,0),'madfd':(1,1,0,1),'mdvsdet':(1,1,1,1)}
WEIGHTS=ROOT/'weights/rtdetr_r50vd_6x_coco.pdparams'
WEIGHT_SHA='7aa04c92cd55e2d1dcc4e4f9a1d329018091dee75a5de619d0e3f6afdf954749'

def take(x,idx):
    return P.take_along_axis(x,idx.unsqueeze(-1).expand([-1,-1,x.shape[-1]]),axis=1)

def rank_candidates(logits,valid,k=300):
    # Eq. 1. Exclude invalid grid anchors before top-k.
    scores=F.sigmoid(logits).max(-1)
    return P.topk(P.where(valid,scores,P.full_like(scores,-1.0)),k,axis=1)[1]

class SampleAttention(PPMSDeformableAttention):
    """Modal-major levels. A single per-head softmax spans M x 3 x 4."""
    capture=False
    trace=None
    def forward(self,query,reference_points,value,value_spatial_shapes,value_level_start_index,value_mask=None):
        b,q=query.shape[:2]
        H,L,K=self.num_heads,self.num_levels,self.num_points
        assert L==len(value_spatial_shapes) and reference_points.shape[-1]==4 and value_mask is None
        v=self.value_proj(value).reshape([b,-1,H,self.head_dim])
        offset=self.sampling_offsets(query).reshape([b,q,H,L,K,2])
        w=F.softmax(self.attention_weights(query).reshape([b,q,H,L*K]),axis=-1).reshape([b,q,H,L,K])
        ref=reference_points.unsqueeze(2).unsqueeze(4)
        xy=ref[...,:2]+offset*ref[...,2:]*(.5/K)
        # Run Paddle's native bilinear kernel with Python spatial shapes.
        z=U.deformable_attention_core_func(v,value_spatial_shapes,value_level_start_index,xy,w)
        if self.capture:
            self.trace=(xy.detach(),w.detach())
        return self.output_proj(z)

def backbone():
    return ResNet(depth=50,variant='d',norm_type='bn',freeze_at=0,freeze_stem_only=True,
                  return_idx=[1,2,3],lr_mult_list=[1.]*4,num_stages=4)
def encoder():
    return HybridEncoder(hidden_dim=256,use_encoder_idx=[2],num_encoder_layers=1,
        encoder_layer=TransformerLayer(d_model=256,nhead=8,dim_feedforward=1024,dropout=0.,activation='gelu'),
        expansion=1.,eval_size=[640,640])

class MDVSDet(nn.Layer):
    def __init__(self,variant='mdvsdet'):
        super().__init__()
        self.variant=variant
        vis,son,self.vsaqs,self.madfd=ROWS[variant]
        self.sides=[side for side,enabled in zip(['visual','sonar'],[vis,son]) if enabled]
        self.backbones=nn.LayerList([backbone() for _ in self.sides])
        self.encoders=nn.LayerList([encoder() for _ in self.sides])
        self.transformer=RTDETRTransformer(num_classes=4,num_queries=300,hidden_dim=256,
            backbone_feat_channels=[256]*3,feat_strides=[8,16,32],num_levels=3,num_decoder_points=4,
            nhead=8,num_decoder_layers=6,dim_feedforward=1024,dropout=0.,activation='relu',
            num_denoising=100,label_noise_ratio=.5,box_noise_scale=1.,learnt_init_query=False,eval_size=[640,640])
        for layer in self.transformer.decoder.layers:
            layer.cross_attn=SampleAttention(256,8,6 if self.madfd else 3,4,1.0)
        # Use independent normalization and projection for the second branch.
        if len(self.sides)>1:
            import copy
            self.proj_s=copy.deepcopy(self.transformer.input_proj)
    def initialize(self):
        assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()==WEIGHT_SHA
        src=P.load(str(WEIGHTS),return_numpy=True)
        mapped={}; expanded=[]; skipped=[]
        for name,par in self.state_dict().items():
            key=name
            if name.startswith(('backbones.','encoders.')):
                key=('backbone.' if name.startswith('backbones.') else 'neck.')+name.split('.',2)[-1]
            if name.startswith('proj_s.'):key='transformer.input_proj.'+name.split('.',1)[-1]
            val=src.get(key)
            if val is not None and self.madfd and ('.cross_attn.sampling_offsets.' in key or '.cross_attn.attention_weights.' in key):
                # Repeat within each head, not across the head dimension.
                val=np.repeat(val.reshape(*val.shape[:-1],8,1,-1),2,axis=-2).reshape(par.shape)
                expanded.append(name)
            if val is None or list(val.shape)!=list(par.shape):
                skipped.append(name)
            else:
                par.set_value(val)
                mapped[name]=key
        assert all(('score_head' in k or 'denoising_class_embed' in k) for k in skipped),skipped
        return dict(source_sha256=WEIGHT_SHA,loaded=mapped,expanded=expanded,reinitialized=skipped)
    def forward(self,images,targets=None,diagnostics=False):
        assert set(images)==set(self.sides)
        t=self.transformer
        streams=[]
        for i,side in enumerate(self.sides):
            features=self.encoders[i](self.backbones[i]({'image':images[side]}))
            proj=t.input_proj if i==0 else self.proj_s
            streams.append(P.concat([proj[j](f).flatten(2).transpose([0,2,1]) for j,f in enumerate(features)],1))
        # Addition on corresponding levels commutes with flattening. No cross-view projection.
        fused=streams[0] if len(streams)==1 else (streams[0]+streams[1] if not (self.madfd and self.vsaqs) else None)
        both=P.concat(streams,1) if (self.madfd or self.vsaqs) else None
        memory=both if self.madfd else fused
        candidates=both if self.vsaqs else fused
        shapes=[[80,80],[40,40],[20,20]]*(2 if self.madfd else 1)
        starts=[0,6400,8000,8400,14800,16400][:len(shapes)]
        anchor=t.anchors
        valid=t.valid_mask.squeeze(-1)
        if self.vsaqs:
            anchor=anchor.tile([1,2,1]);valid=valid.tile([1,2])
        encoded=t.enc_output(candidates)
        logits=t.enc_score_head(encoded)
        raw=t.enc_bbox_head(encoded)+anchor
        idx=rank_candidates(logits,valid)
        q=take(encoded,idx).detach()
        ref=take(raw,idx).detach()
        dn=None;mask=None;enc={}
        if self.training:
            assert targets is not None
            # Per-source auxiliary matching only. These local indices never constrain the global query pool.
            for i,side in enumerate(self.sides if self.vsaqs else [self.sides[0]]):
                local=rank_candidates(logits[:,8400*i:8400*(i+1)],valid[:,:8400])+8400*i if self.vsaqs else idx
                enc[side]=(F.sigmoid(take(raw,local)),take(logits,local))
            dnq,dnb,mask,dn=U.get_contrastive_denoising_training_group(
                targets,4,300,t.denoising_class_embed.weight,100,.5,1.)
            if dn is not None:
                q=P.concat([dnq,q],1);ref=P.concat([dnb,ref],1).detach()
        for layer in t.decoder.layers:layer.cross_attn.capture=diagnostics
        boxes,scores=t.decoder(q,ref,memory,shapes,starts,t.dec_bbox_head,t.dec_score_head,t.query_pos_head,attn_mask=mask)
        n=dn['dn_num_split'][0] if dn else 0
        result={'boxes':boxes[:,:,n:],'scores':scores[:,:,n:],'enc':enc,'dn':dn,
                'dn_boxes':boxes[:,:,:n] if n else None,'dn_scores':scores[:,:,:n] if n else None}
        if diagnostics:
            traces=[]
            for layer in t.decoder.layers:
                xy,w=layer.cross_attn.trace
                traces.append((xy[:,n:],w[:,n:]))
                layer.cross_attn.trace=None
            result['trace']={'idx':idx,'reference':F.sigmoid(take(raw,idx)),
                'rank_score':take(F.sigmoid(logits),idx).max(-1),'layers':traces}
        return result

class Objective(nn.Layer):
    def __init__(self):
        super().__init__()
        matcher=HungarianMatcher(matcher_coeff={'class':2,'bbox':5,'giou':2},use_focal_loss=True)
        kw=dict(num_classes=4,matcher=matcher,loss_coeff={'class':1,'bbox':5,'giou':2},use_focal_loss=True,use_vfl=True)
        self.main=DINOLoss(aux_loss=True,**kw)
        self.local=DETRLoss(aux_loss=False,**kw)
    def forward(self,o,y):
        losses=self.main(o['boxes'],o['scores'],y['gt_bbox'],y['gt_class'],
            dn_out_bboxes=o['dn_boxes'],dn_out_logits=o['dn_scores'],dn_meta=o['dn'])
        for side,(boxes,scores) in o['enc'].items():
            gt=y['sonar_bbox' if side=='sonar' else 'gt_bbox']
            losses.update(self.local(boxes.unsqueeze(0),scores.unsqueeze(0),gt,y['gt_class'],postfix='_enc_'+side))
        return losses

def tensors(images,targets=None):
    imgs={k:P.to_tensor(a).transpose([0,3,1,2]).astype('float32')*(1./255.) for k,a in images.items()}
    if targets is None:return imgs,None
    return imgs,{'gt_class':[P.to_tensor(a[:,0:1].astype('int64')) for a in targets],
                 'gt_bbox':[P.to_tensor(a[:,1:5].copy()) for a in targets],
                 'sonar_bbox':[P.to_tensor(a[:,5:9].copy()) for a in targets]}

def decode(out):
    scores,flat=P.topk(F.sigmoid(out['scores'][-1]).flatten(1),100,axis=1)
    bb=take(out['boxes'][-1],flat//4)
    tl=bb[...,:2]-bb[...,2:]*.5
    xyxy=P.clip(P.concat([tl,tl+bb[...,2:]],-1),0,1)
    return P.concat([xyxy,scores.unsqueeze(-1),(flat%4).astype('float32').unsqueeze(-1)],-1)

