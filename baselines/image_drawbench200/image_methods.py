"""Isolated DrawBench image adapters. No changes to the frozen source trees."""
from __future__ import annotations
import sys, types
from pathlib import Path
import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

ROOT=Path(__file__).resolve().parent
VDE_SOURCE=ROOT/'SOURCE/VDE/VDE4FLUX'
TAYLOR_SOURCE=ROOT/'SOURCE/TaylorSeer/TaylorSeers-Diffusers/taylorseer_flux'
sys.path.insert(0,str(VDE_SOURCE))
sys.path.insert(0,str(TAYLOR_SOURCE))
from inference_flux1 import decompose_velocity,predict_alpha_beta
from cache_functions import cal_type
import importlib.util
def _load_forward(filename,funcname):
    spec=importlib.util.spec_from_file_location('_official_'+filename,TAYLOR_SOURCE/'forwards'/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return getattr(module,funcname)
taylorseer_flux_double_block_forward=_load_forward('double_transformer_forward.py','taylorseer_flux_double_block_forward')
taylorseer_flux_single_block_forward=_load_forward('single_transformer_forward.py','taylorseer_flux_single_block_forward')
from taylorseer_utils import derivative_approximation,taylor_formula,taylor_cache_init

ANCHORS={50:list(range(50)),10:[0,1,2,3,4,6,11,19,30,44],14:[0,1,2,3,4,6,8,11,15,20,25,31,38,46]}

def _output_like(sample,return_dict):
    return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)

class VDEController:
    """Only substitutes transformer velocity; original 50-step pipeline remains intact."""
    def __init__(self,transformer,nfe):
        self.transformer=transformer;self.anchors=ANCHORS[nfe];self.original=transformer.forward
        self.reset()
        def wrapped(model,*args,**kwargs):
            i=self.step
            if i>=50:raise RuntimeError('VDE transformer called more than 50 times')
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            if hidden is None:raise RuntimeError('VDE missing latent')
            t=kwargs.get('timestep')
            if t is None:raise RuntimeError('VDE missing timestep')
            if i in self.anchors:
                out=self.original(*args,**kwargs)
                pred=out.sample if hasattr(out,'sample') else out[0]
                if hidden.shape[0]==1:
                    alpha,beta,direction=decompose_velocity(hidden,pred)
                else:
                    dims=tuple(range(1,hidden.ndim))
                    norms=torch.linalg.vector_norm(hidden.float(),dim=dims).to(hidden.dtype)
                    expand=(hidden.shape[0],)+(1,)*(hidden.ndim-1)
                    unit=hidden/(norms.reshape(expand)+1e-6)
                    tangent=(pred*unit).sum(dim=dims)
                    normal=pred-tangent.reshape(expand)*unit
                    normal_norm=torch.linalg.vector_norm(normal.float(),dim=dims).to(hidden.dtype)
                    direction=normal/(normal_norm.reshape(expand)+1e-6)
                    alpha=tangent/(norms+1e-6)
                    beta=normal_norm/(norms+1e-6)
                self.ts.append(t.detach().float().flatten()[0]);self.alphas.append(alpha);self.betas.append(beta)
                self.direction=direction
                self.actual.append(i)
            else:
                if self.direction is None or len(self.ts)<2:raise RuntimeError('VDE no direction history')
                alpha,beta=predict_alpha_beta(self.ts,self.alphas,self.betas,t.float().flatten()[0])
                if hidden.shape[0]==1:
                    pred=alpha*hidden+beta*torch.norm(hidden)*self.direction
                else:
                    dims=tuple(range(1,hidden.ndim));norms=torch.linalg.vector_norm(hidden.float(),dim=dims).to(hidden.dtype)
                    shape=(hidden.shape[0],)+(1,)*(hidden.ndim-1)
                    pred=alpha.reshape(shape)*hidden+beta.reshape(shape)*norms.reshape(shape)*self.direction
                out=_output_like(pred,kwargs.get('return_dict',True))
            self.step+=1
            return out
        transformer.forward=types.MethodType(wrapped,transformer)
    def restore(self):self.transformer.forward=self.original
    def reset(self):
        self.step=0;self.actual=[];self.ts=[];self.alphas=[];self.betas=[];self.direction=None
    def audit(self):
        if self.step!=50 or self.actual!=self.anchors:raise RuntimeError(f'VDE trace {self.step} {self.actual}')
        return {'outer_transformer_calls':50,'full_refresh_indices':self.actual,'full_refresh_count':len(self.actual),'cached_predictions':50-len(self.actual),'physical_transformer_forwards':len(self.actual)}

class FluxTaylorController:
    """Uses official TaylorSeer FLUX block forwards and original derivative/prediction."""
    def __init__(self,transformer,n):
        self.transformer=transformer;self.n=n;self.original=transformer.forward
        self.original_blocks=[];self.reset()
        transformer.num_steps=50
        for stream,blocks,fn in [('double_stream',transformer.transformer_blocks,taylorseer_flux_double_block_forward),('single_stream',transformer.single_transformer_blocks,taylorseer_flux_single_block_forward)]:
            for idx,block in enumerate(blocks):
                self.original_blocks.append((block,block.forward))
                def block_forward(model,*args,_stream=stream,_idx=idx,_fn=fn,**kwargs):
                    if self.current is None:raise RuntimeError('Taylor state absent')
                    self.current['stream']=_stream;self.current['layer']=_idx
                    return _fn(model,*args,**kwargs)
                block.forward=types.MethodType(block_forward,block)
        def wrapped(model,*args,**kwargs):
            if self.current is None:
                from cache_functions import cache_init
                self.cache,self.current=cache_init(model)
                self.cache['fresh_threshold']=self.n;self.cache['first_enhance']=5;self.cache['max_order']=1
            i=self.current['step']
            if i>=50:raise RuntimeError('Taylor transformer called more than 50 times')
            cal_type(self.cache,self.current)
            if self.current['type']=='full':self.actual.append(i)
            attn=dict(kwargs.get('joint_attention_kwargs') or {})
            attn.update({'cache_dic':self.cache,'current':self.current})
            kwargs['joint_attention_kwargs']=attn
            out=self.original(*args,**kwargs)
            self.current['step']+=1
            return out
        transformer.forward=types.MethodType(wrapped,transformer)
    def restore(self):
        self.transformer.forward=self.original
        for block,forward in self.original_blocks:block.forward=forward
    def reset(self):self.cache=None;self.current=None;self.actual=[]
    def audit(self):
        expected=list(range(5))+list(range(4+self.n,50,self.n))
        if self.current is None or self.current['step']!=50 or self.actual!=expected:raise RuntimeError(f'Taylor FLUX trace {self.actual} != {expected}')
        return {'outer_transformer_calls':50,'full_refresh_indices':self.actual,'full_refresh_count':len(self.actual),'cached_predictions':50-len(self.actual),'physical_transformer_forwards':50,'full_transformer_block_computations':len(self.actual),'feature_prediction_order':1,'warmup':5,'interval':self.n}

class SD3TaylorController:
    """Interface adapter for SD3 blocks; raw TaylorSeer FLUX feature formula is reused."""
    def __init__(self,transformer,n):
        self.transformer=transformer;self.n=n;self.original=transformer.forward
        self.original_blocks=[];self.reset()
        for idx,block in enumerate(transformer.transformer_blocks):
            self.original_blocks.append((block,block.forward))
            def block_forward(model,hidden_states,encoder_hidden_states,temb,joint_attention_kwargs=None,_idx=idx):
                c=self.current;d=self.cache
                c['stream']='sd3_stream';c['layer']=_idx
                kw=joint_attention_kwargs or {}
                if model.use_dual_attention:
                    norm_h,gate,shift,scale,gate_ff,norm_h2,gate2=model.norm1(hidden_states,emb=temb)
                else:norm_h,gate,shift,scale,gate_ff=model.norm1(hidden_states,emb=temb)
                if model.context_pre_only:norm_e=model.norm1_context(encoder_hidden_states,temb)
                else:norm_e,cgate,cshift,cscale,cgate_ff=model.norm1_context(encoder_hidden_states,emb=temb)
                def feature(name,compute):
                    c['module']=name
                    if c['type']=='full':
                        taylor_cache_init(d,c)
                        value=compute()
                        derivative_approximation(d,c,value)
                        return value
                    return taylor_formula(d,c)
                if c['type']=='full':
                    attn,context=model.attn(hidden_states=norm_h,encoder_hidden_states=norm_e,**kw)
                    a=feature('img_attn',lambda:attn)
                    if not model.context_pre_only:ce=feature('txt_attn',lambda:context)
                else:
                    a=feature('img_attn',lambda:None)
                    if not model.context_pre_only:ce=feature('txt_attn',lambda:None)
                hidden_states=hidden_states+gate.unsqueeze(1)*a
                if model.use_dual_attention:
                    a2=feature('img_attn2',lambda:model.attn2(hidden_states=norm_h2,**kw))
                    hidden_states=hidden_states+gate2.unsqueeze(1)*a2
                norm_h=model.norm2(hidden_states)
                norm_h=norm_h*(1+scale[:,None])+shift[:,None]
                if model._chunk_size is not None:raise RuntimeError('Taylor SD3 chunked FF unsupported')
                ff=feature('img_mlp',lambda:model.ff(norm_h))
                hidden_states=hidden_states+gate_ff.unsqueeze(1)*ff
                if model.context_pre_only:encoder_hidden_states=None
                else:
                    encoder_hidden_states=encoder_hidden_states+cgate.unsqueeze(1)*ce
                    norm_e=model.norm2_context(encoder_hidden_states)
                    norm_e=norm_e*(1+cscale[:,None])+cshift[:,None]
                    cff=feature('txt_mlp',lambda:model.ff_context(norm_e))
                    encoder_hidden_states=encoder_hidden_states+cgate_ff.unsqueeze(1)*cff
                return encoder_hidden_states,hidden_states
            block.forward=types.MethodType(block_forward,block)
        def wrapped(model,*args,**kwargs):
            if self.current is None:
                self.cache={'fresh_ratio':0.0,'taylor_cache':True,'fresh_threshold':self.n,'first_enhance':5,'cache_counter':0,'force_fresh':'global','max_order':1,'cache':{-1:{'sd3_stream':{j:{} for j in range(len(model.transformer_blocks))}}}}
                self.current={'activated_steps':[0],'step':0,'num_steps':50}
            i=self.current['step']
            if i>=50:raise RuntimeError('Taylor SD3 transformer called more than 50 times')
            cal_type(self.cache,self.current)
            if self.current['type']=='full':self.actual.append(i)
            out=self.original(*args,**kwargs)
            self.current['step']+=1
            return out
        transformer.forward=types.MethodType(wrapped,transformer)
    def restore(self):
        self.transformer.forward=self.original
        for block,forward in self.original_blocks:block.forward=forward
    def reset(self):self.cache=None;self.current=None;self.actual=[]
    def audit(self):
        expected=list(range(5))+list(range(4+self.n,50,self.n))
        if self.current is None or self.current['step']!=50 or self.actual!=expected:raise RuntimeError(f'Taylor SD3 trace {self.actual} != {expected}')
        return {'outer_transformer_calls':50,'full_refresh_indices':self.actual,'full_refresh_count':len(self.actual),'cached_predictions':50-len(self.actual),'physical_transformer_forwards':50,'full_transformer_block_computations':len(self.actual),'feature_prediction_order':1,'warmup':5,'interval':self.n,'implementation_identity':'TaylorSeer-adapted SD3.5 interface'}
