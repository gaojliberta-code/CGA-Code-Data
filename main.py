"""Run the complete mineral inversion example."""
import argparse
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import numpy as np
import pandas as pd
import importlib.util
from weak_subspace import correct
from local_transition import local_transition_correction


import ast,hashlib,json,time,sys,argparse,os

import numpy as np

from scipy.optimize import minimize, linprog

CHANNELS=['GR','AC','DEN','CNL']

V_NAMES=['V1','V2','V3','V4','VTOC','FAI']

def read_constants():
    """Frozen original physical bounds """
    lb=np.array([.10,.10,.10,.003,.02,.03],dtype=float)
    ub=np.array([.60,.80,.40,.12,.12,.20],dtype=float)
    endpoints=np.array([
        [[70.,104.],[60.,80.],[90.,100.],[400.,450.],[2512.,2600.],[0.,10.]],
        [[282.15,295.276],[260.90,260.86],[300.,320.],[123.39,130.],[140.,150.],[197.,205.]],
        [[2.48,2.55],[2.67,2.76],[2.34,2.45],[4.987,5.0],[1.3,1.4],[.85,.9]],
        [[14.,20.],[12.,25.],[30.,40.],[-1.9,0.],[50.,60.],[.94,1.]],
    ],dtype=float)
    return lb,ub,endpoints

LB,UB,ENDPOINTS=read_constants()

A_LO=ENDPOINTS.min(2);A_HI=ENDPOINTS.max(2)

A_LO=ENDPOINTS.min(2);A_HI=ENDPOINTS.max(2)

def project(x):
    """Exact piecewise-linear threshold via 12 sorted breakpoints per six-V row.

    At tau=x-ub a component leaves its upper bound (slope -1); at tau=x-lb
    it reaches its lower bound (slope +1). Locate sum(clip(x-tau))=1 exactly.
    This replaces iterative bisection, with the same Euclidean projection.
    """
    x=np.asarray(x,float)
    knots=np.concatenate([x-UB,x-LB],axis=-1)
    order=np.argsort(knots,axis=-1,kind='stable')
    knots=np.take_along_axis(knots,order,axis=-1)
    events=np.where(order<6,-1.,1.)
    slope=np.cumsum(events,axis=-1)
    values=np.concatenate([np.full(x.shape[:-1]+(1,),UB.sum()),
                           UB.sum()+np.cumsum(slope[...,:-1]*np.diff(knots,axis=-1),axis=-1)],axis=-1)
    i=np.clip(np.sum(values>1.,axis=-1)-1,0,10)[...,None]
    t=np.take_along_axis(knots,i,axis=-1)
    f=np.take_along_axis(values,i,axis=-1)
    m=np.take_along_axis(slope,i,axis=-1)
    if (m==0).any(): raise AssertionError('Projection bracket has zero slope')
    tau=t+(1-f)/m
    return np.clip(x-tau,LB,UB)

def huber(x):
    a=np.abs(x); return np.where(a<=1,.5*a*a,a-.5)

def solid(v): return v[...,:4]/v[...,:4].sum(-1,keepdims=True)

class Streams:
    """Vectorized counter PRNG (SplitMix64); stream keyed to stable depth ID.

    No Python loop over depth; batching and additional samples cannot consume
    another depth's draws. Arithmetic overflow is intentional uint64 arithmetic.
    """
    def __init__(self,seed,ids):
        self.keys=np.asarray(ids,dtype=np.uint64)^np.uint64(seed)*np.uint64(0x9E3779B1)
        self.counter=0
    def random(self,shape):
        count=int(np.prod(shape)); c=np.arange(self.counter,self.counter+count,dtype=np.uint64)
        self.counter+=count
        with np.errstate(over='ignore'):
            z=self.keys[:,None]+(c[None]+np.uint64(1))*np.uint64(0x9E3779B97F4A7C15)
            z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
            z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
            z=z^(z>>np.uint64(31))
        return ((z>>np.uint64(11)).astype(float)*(1./9007199254740992.)).reshape((len(self.keys),)+tuple(shape))

def sbx(selected,rng,pc,eta=15.):
    """Standard distribution-index SBX; parents are always at the same depth."""
    s,n,g=selected.shape
    order=np.argsort(rng.random((n,)),axis=1)
    parents=selected[np.arange(s)[:,None],order]
    p1=parents[:,0::2]; p2=parents[:,1::2]
    u=rng.random((n//2,g)); beta=np.where(u<=.5,(2*u)**(1/(eta+1)),(1/(2*(1-u)))**(1/(eta+1)))
    beta=np.where(rng.random((n//2,g))<.5,beta,1.)
    cross=rng.random((n//2,1))<pc
    children=parents.copy()
    children[:,0::2]=np.where(cross,.5*((1+beta)*p1+(1-beta)*p2),p1)
    children[:,1::2]=np.where(cross,.5*((1-beta)*p1+(1+beta)*p2),p2)
    return children

def rank_crowding(f, violation=None):
    """Depth-vectorized NSGA-II fronts + crowding.
    Pairwise dominance costs O(depth*population^2*M); front crowding sorts
    candidates per front. Each dominance row is removed exactly once.
    Constant objectives contribute no crowding. Feasible dominates infeasible;
    unequal violations rank by violation, ties by Pareto dominance.
    """
    f=np.asarray(f,float)
    if f.ndim!=3 or not np.isfinite(f).all():raise ValueError('Finite (depth,pop,objectives) required')
    s,n,m=f.shape
    cv=np.zeros((s,n)) if violation is None else np.asarray(violation)
    better=(f[:,:,None]<=f[:,None,:]).all(-1)&(f[:,:,None]<f[:,None,:]).any(-1)
    dom=(cv[:,:,None]<cv[:,None,:])|((cv[:,:,None]==cv[:,None,:])&better)
    degree=dom.sum(1);remain=np.ones((s,n),bool);rank=np.full((s,n),-1,int);crowd=np.zeros((s,n))
    level=0;ii=np.arange(s)[:,None]
    while remain.any():
        front=remain&(degree==0)
        if not front.any():raise AssertionError('Dominance cycle')
        rank[front]=level;size=front.sum(1)
        for j in range(m):
            order=np.argsort(np.where(front,f[:,:,j],np.inf),axis=1,kind='stable')
            vals=np.take_along_axis(f[:,:,j],order,axis=1)
            last=np.maximum(size-1,0)
            span=vals[np.arange(s),last]-vals[:,0];active=(size>1)&(span>0)
            contribution=np.zeros((s,n))
            if n>2:
                delta=(vals[:,2:]-vals[:,:-2])/np.where(active,span,1)[:,None]
                valid=active[:,None]&(np.arange(1,n-1)[None,:]<size[:,None]-1)
                contribution[:,1:-1]=np.where(valid,delta,0)
            contribution[active,0]=np.inf;contribution[np.flatnonzero(active),last[active]]=np.inf
            crowd[ii,order]+=contribution
        crowd[front&(size[:,None]<=2)]=np.inf
        remain[front]=False
        front_depth,front_index=np.nonzero(front)
        np.add.at(degree,front_depth,-dom[front_depth,front_index].astype(np.int64))
        level+=1
    return rank,crowd

def environmental_select(pop,f,cv,n):
    rank,crowd=rank_crowding(f,cv)
    order=np.lexsort((-crowd,rank),axis=1)[:,:n]
    ix=np.arange(len(pop))[:,None]
    return pop[ix,order].copy(),order

def tournament(pop,f,cv,rng):
    rank,crowd=rank_crowding(f,cv);s,n,_=pop.shape
    ab=(rng.random((n,2))*n).astype(int);a,b=ab[...,0],ab[...,1];i=np.arange(s)[:,None]
    choose=(rank[i,a]<rank[i,b])|((rank[i,a]==rank[i,b])&(crowd[i,a]>=crowd[i,b]))
    return pop[i,np.where(choose,a,b)]

def hybrid_offspring(pop,f,cv,rng,pm,de_share=.5,F=.5,CR=.8):
    """SBX plus DE/rand/1/bin; all donor indices are within the same depth.
    Distinct donors exclude target. Equal independent mutation chances for 6 V.
    NSGA-II parent/offspring union, not forced child slots, implements elitism.
    """
    s,n,g=pop.shape
    if n<4 or n%2 or g!=6:raise ValueError('Even population >=4 with six volume genes required')
    selected=tournament(pop,f,cv,rng)
    ga=project(sbx(selected,rng,.85))
    mask=rng.random((n,g))<np.asarray(pm)[:,None,None]/6
    steps=np.array([.1,.1,.1,.1,.05,.05])*(UB-LB)
    perturb=(rng.random((n,g,12)).sum(-1)-6)*steps
    mutated=project(ga+np.where(mask,perturb,0))
    keys=rng.random((n,n));keys[:,np.arange(n),np.arange(n)]=np.inf
    donors=np.argsort(keys,axis=-1)[...,:3];ix=np.arange(s)[:,None]
    donor=pop[ix,donors[...,0]]+F*(pop[ix,donors[...,1]]-pop[ix,donors[...,2]])
    crossed=rng.random((n,g))<CR;jrand=(rng.random((n,))*g).astype(int)
    crossed[ix,np.arange(n)[None,:],jrand]=True
    de=project(np.where(crossed,donor,pop));use_de=rng.random((n,))<de_share
    child=np.where(use_de[...,None],de,mutated)
    selected_mask=mask&~use_de[...,None]
    stats=dict(GA_selected=selected_mask.sum((0,1)),GA_effective=(selected_mask&(abs(mutated-ga)>1e-12)).sum((0,1)),
               DE_selected=(crossed&use_de[...,None]).sum((0,1)),DE_effective=((abs(de-pop)>1e-12)&use_de[...,None]).sum((0,1)),
               Effective_abs_step=np.abs(child-np.where(use_de[...,None],pop,ga)).sum((0,1)),DE_individuals=int(use_de.sum()))
    assert (donors!=np.arange(n)[None,:,None]).all()
    assert (np.diff(np.sort(donors,axis=-1),axis=-1)>0).all()
    return child,stats,donors

def geometry(depth,logs,edge_scale,edge_threshold,gap_factor=1.5,hard_edge_factor=3.):
    depth=np.asarray(depth,float);h=np.diff(depth)
    if len(depth)<3 or (h<=0).any():raise ValueError('Need >=3 ordered distinct depths')
    step=np.median(h);z=np.sqrt(np.mean((np.diff(logs,axis=0)/edge_scale)**2,axis=1))
    links=(h<=gap_factor*step)&np.isfinite(z)&(z<=hard_edge_factor*edge_threshold)
    valid=np.zeros(len(depth),bool);valid[1:-1]=links[:-1]&links[1:]
    coeff=np.zeros((len(depth),3))
    coeff[1:-1]=2*step*step/(h[:-1]+h[1:])[:,None]*np.c_[1/h[:-1],-1/h[:-1]-1/h[1:],1/h[1:]]
    coeff[~valid]=0;edge=np.zeros(len(depth));edge[1:-1]=np.maximum(z[:-1],z[1:])
    weights=np.exp(-.5*(edge/edge_threshold)**2)*valid
    edge_weight=np.where(links,np.exp(-.5*(np.nan_to_num(z,nan=np.inf)/edge_threshold)**2),0.)
    weights[:]=0.;weights[1:-1]=np.minimum(edge_weight[:-1],edge_weight[1:])*valid[1:-1]
    return dict(coeff=coeff,weight=weights,valid=valid,links=links,edge_weight=edge_weight,
                step=step,edge_factor=step/h,node_valid=np.isfinite(logs).all(1))

def choose_pareto(f,cv,smooth,aspiration,log_cap):
    """Predetermined normalized Chebyshev rule; no dynamic frontier min-max.
    Field output requires a feasible front member below the calibrated log cap.
    If absent, return search incumbent + explicit false usability, never silently
    label it a physical prediction.
    """
    rank,_=rank_crowding(f,cv);front=rank==0
    eligible=front&(cv<=1e-12)&(f[...,0]<=log_cap)
    valid=eligible.any(1);pool=np.where(valid[:,None],eligible,front)
    normalized=f/np.asarray(aspiration)
    score=normalized.max(-1)+1e-6*normalized.sum(-1)+1e-10*smooth
    index=np.argmin(np.where(pool,score,np.inf),axis=1)
    return index,valid

CONFIG=dict(population=32,generations=20,smooth_cap=5.,edge_threshold=2.,
            aspiration=[1.,1.],de_share=.5,DE_F=.5,DE_CR=.8,
            shared_A_regularization=.01,shared_A_interval=5,shared_A_steps=20,
            lambda_MN=0.,lambda_delta=0.,lambda_smooth=.3,gr_weight=1.,
            first_scale=.02,second_scale=.02,
            fluid_response=[0.,620.,1.,100.],mn_density_guard=.05,
            mn_scale_floor=.001,whitening_shrinkage=.2,
            morphology_enabled=False,bprime_trend_enabled=False,
            morphology_threshold=1.5,morphology_second_ratio=.25,
            trend_weights=[0.,0.,0.],trend_window_m=1.,trend_scale_floor=.002,
            adaptation_enabled=False,adaptation_regularization=1.,
            profile_search_enabled=False,profile_population=10,profile_generations=8,
            profile_hof=2,profile_macro_m=8.,profile_meso_m=2.,profile_micro_m=.5,
            profile_mutation_scales=[.018,.018,.014,.004,.006,.007],
            profile_lp_block_m=2.,profile_lp_trust=[.035,.035,.025,.008,.010,.012],
            profile_lp_tv_scale=.02,profile_lp_tv_weight=.035,
            profile_weak_mode_weight=.05,profile_weak_mode_floor=.10,
            profile_lp_target_weak_weight=.25,profile_lp_target_top_k=3)

CONFIG.update(profile_micro_m=.75,profile_slp_steps=2,profile_lp_max_blocks=6,
              profile_lp_budget_m=16.,profile_context_m=.25,profile_ipv_floor=.20,
              profile_ipv_weights=[.35,.25,.20,.20],profile_ipvs_enabled=True,
              profile_correlated_mutation=True,profile_ring_enabled=True,
              profile_lp_multiscale=True,profile_lp_enabled=True,
              profile_lp_objective_guard=.02,profile_lp_time_limit=15.,
              profile_weak_mode_floor=.10)

SCALES=dict(log=[15.,20.,.03,4.],edge=[3.,3.,.02,1.],smooth=[.01,.01,.01])

def array_sha(a):return hashlib.sha256(np.asarray(a,dtype='<f8').tobytes(order='C')).hexdigest()

def validate_A(A,fluid=None):
    A=np.array(A,float,copy=True)
    fluid=np.array(CONFIG['fluid_response'] if fluid is None else fluid,float)
    if A.shape!=(4,6) or not np.isfinite(A).all():raise ValueError('Finite 4x6 A required')
    if not np.array_equal(A[:,5],fluid):raise ValueError('Sixth column must equal fixed reference fluid')
    if (A[:,:5]<A_LO[:,:5]-1e-10).any() or (A[:,:5]>A_HI[:,:5]+1e-10).any():raise ValueError('Matrix endmembers outside original first-five-column ranges')
    return A

def lhs_population(rng,n):
    """Independent Latin-hypercube box proposals, then original bounded projection.
    Projection does NOT make the samples uniform on the bounded simplex.
    """
    ranks=np.argsort(np.argsort(rng.random((n,6)),axis=1),axis=1)
    unit=(ranks+rng.random((n,6)))/n
    return project(LB+unit*(UB-LB))

def forward(v,A,cal=(1.,0.)):
    """Five non-pore bulk volumes plus a separate reference-fluid pore term."""
    result=v[...,:5]@A[:,:5].T+v[...,5,None]*A[:,5]
    result[...,0]=cal[0]*result[...,0]+cal[1]
    return result

def mn_coordinates(logs,cfg):
    fluid=np.array(cfg['fluid_response']);den=logs[...,2]-fluid[2]
    valid=np.isfinite(logs[...,1:]).all(-1)&(abs(den)>cfg['mn_density_guard'])
    safe=np.where(valid,den,1.)
    out=np.stack([.003*(fluid[1]-logs[...,1])/safe,(fluid[3]-logs[...,3])/100/safe],axis=-1)
    return np.where(valid[...,None],out,np.nan),valid

_FEATURE_CACHE={}

def morphology_features(depth,logs):
    """Robust actual-depth windows (0.5, 1, 2 m each side), no gap crossing."""
    key=array_sha(np.c_[depth,logs])
    if key in _FEATURE_CACHE:return _FEATURE_CACHE[key]
    h=np.diff(depth);links=h<=1.5*np.median(h);segment=np.r_[0,np.cumsum(~links)]
    centers=(depth[:-1]+depth[1:])/2;first=np.zeros((len(h),3,4));second=np.zeros_like(first);valid=np.zeros((len(h),3),bool)
    for seg in np.unique(segment):
        ids=np.flatnonzero(segment==seg);d=depth[ids];x=logs[ids]
        if len(ids)<4:continue
        edges=ids[:-1]
        for k,w in enumerate([.5,1.,2.]):
            for e in edges:
                z=centers[e]
                # Three disjoint physical-depth bands, not fixed point counts.
                a=x[(d>=z-w)&(d<z-w/3)];b=x[(d>=z-w/3)&(d<=z+w/3)];c=x[(d>z+w/3)&(d<=z+w)]
                if min(len(a),len(b),len(c))<2:continue
                ma,mb,mc=np.median(a,axis=0),np.median(b,axis=0),np.median(c,axis=0)
                first[e,k]=(mc-ma)/(4*w/3);second[e,k]=(ma-2*mb+mc)/(2*w/3)**2;valid[e,k]=True
    result=(first,second,valid,links)
    if len(_FEATURE_CACHE)>=24:_FEATURE_CACHE.pop(next(iter(_FEATURE_CACHE)))
    _FEATURE_CACHE[key]=result;return result

def morphology_geometry(depth,logs,cfg,transform):
    first,second,valid,gaplinks=morphology_features(depth,logs)
    f=np.where(valid[...,None],abs(first)/transform['Morph_first_scale'],0.)
    s=np.where(valid[...,None],abs(second)/transform['Morph_second_scale'],0.)
    # Require cross-channel support or persistent support of the SAME channel
    # across three scales. A single isolated spike is median-suppressed.
    multichannel=np.median(np.sort(f+.25*s,axis=-1)[...,-2],axis=1)
    persistent=.5*np.max(np.median(f,axis=1),axis=1)
    strength=np.maximum(multichannel,persistent);threshold=cfg['morphology_threshold']
    cut=(strength>=2*threshold)&(valid.sum(1)>=2)
    links=gaplinks&~cut;weight=1/(1+(strength/threshold)**4)*links
    geo=geometry(depth,np.zeros_like(logs),np.ones(4),1.)
    geo['links']=links;geo['valid'][1:-1]=links[:-1]&links[1:];geo['coeff'][~geo['valid']]=0
    geo['weight'][:]=0;geo['weight'][1:-1]=np.minimum(weight[:-1],weight[1:])*geo['valid'][1:-1]
    geo.update(edge_weight=weight,boundary_strength=strength,hard_boundary=cut,gap_links=gaplinks)
    return geo

class Stage67Objective:
    """Physical logs and solid continuity, with an optional derivative plugin.
     The default path ignores the plugin.
    """
    def __init__(self,depth,logs,geo,config,gr_calibration,transform,optional_trend=None):
        self.depth=np.asarray(depth);self.logs=np.asarray(logs);self.geo=geo;self.cfg=config
        self.scale=np.array(SCALES['log']);self.gr_calibration=gr_calibration;self.evaluations=0
        self.transform=transform;self.mn_obs,self.mn_valid=mn_coordinates(logs,config)
        z=np.sqrt(np.mean((np.diff(logs,axis=0)/np.array(SCALES['edge']))**2,axis=1))
        self.link_weight=geo.get('edge_weight',np.exp(-.5*(z/config['edge_threshold'])**2)*geo['links'])
        if config.get('morphology_enabled'):self.link_weight=geo['edge_weight']
        self.optional_trend=optional_trend if config.get('bprime_trend_enabled') else None
    def curvature(self,v):
        c=self.geo['coeff'];q=solid(v);out=np.zeros((len(v),4))
        out[1:-1]=c[1:-1,0,None]*q[:-2]+c[1:-1,1,None]*q[1:-1]+c[1:-1,2,None]*q[2:]
        return out
    def penalties(self,p,ids,context):
        q=solid(context);pq=solid(p);delta=pq-q[ids,None]
        first=np.zeros(p.shape[:2]);second=np.zeros_like(first)
        for side in [-1,1]:
            nei=np.clip(ids+side,0,len(context)-1);edge=np.clip(np.minimum(ids,ids+side),0,len(context)-2)
            ok=(ids+side>=0)&(ids+side<len(context));weight=self.link_weight[edge]*ok
            dq=(q[nei,None]-pq)*side*self.geo['edge_factor'][edge,None,None]
            first+=.5*weight[:,None]*huber(dq/self.cfg['first_scale']).mean(-1)
        curvature=self.curvature(context)
        for off in [-1,0,1]:
            ci=np.clip(ids+off,0,len(context)-1);ok=(ids+off>=0)&(ids+off<len(context))
            cur=curvature[ci,None]+self.geo['coeff'][ci,1-off,None,None]*delta
            second+=huber(cur/self.cfg['second_scale']).mean(-1)*self.geo['weight'][ci,None]*ok[:,None]/3
        if self.cfg.get('morphology_enabled'):second*=self.cfg['morphology_second_ratio']
        return first,second
    def optional_trend_loss(self,p,ids,context):
        if self.optional_trend is None:return np.zeros(p.shape[:2])
        state=self.optional_trend;q=solid(context);pq=solid(p)[...,:3];loss=np.zeros(p.shape[:2])
        for side in [-1,1]:
            nei=np.clip(ids+side,0,len(context)-1);edge=np.clip(np.minimum(ids,ids+side),0,len(context)-2)
            ok=(ids+side>=0)&(ids+side<len(context))
            dq=(q[nei,None,:3]-pq)*side
            residual=(dq-state['increment'][edge,None])/state['scale'][edge,None]
            loss+=.5*(huber(residual)*state['weights']).mean(-1)*state['edge_weight'][edge,None]*ok[:,None]
        return loss
    def mn_loss(self,predicted,ids):
        mn,valid=mn_coordinates(predicted,self.cfg)
        obs=self.mn_obs[ids];ov=self.mn_valid[ids]
        if predicted.ndim==3:obs=obs[:,None];ov=ov[:,None]
        residual=(np.nan_to_num(mn)-np.nan_to_num(obs))/self.transform['MN_scale']
        # Missing measured M-N has no constraint. A singular prediction cannot
        # evade the constraint by being labeled missing when measured M-N is valid.
        return np.where(ov,np.where(valid,huber(residual).sum(-1),1e6),0.)
    def delta_loss(self,predicted,ids,A,context):
        neighbors=forward(context,A,self.gr_calibration);loss=np.zeros(predicted.shape[:2])
        for side in [-1,1]:
            nei=np.clip(ids+side,0,len(context)-1);edge=np.clip(np.minimum(ids,ids+side),0,len(context)-2)
            ok=(ids+side>=0)&(ids+side<len(context));weight=self.link_weight[edge]*ok
            err=((neighbors[nei,None]-predicted)-(self.logs[nei,None]-self.logs[ids,None]))/self.scale*self.geo['edge_factor'][edge,None,None]
            loss+=.5*weight[:,None]*huber(err).mean(-1)
        return loss
    def evaluate(self,p,ids,A,context):
        predicted=forward(p,A,self.gr_calibration)
        residual=(predicted-self.logs[ids,None])/self.scale
        other=huber(residual[...,1:]@self.transform['W']).mean(-1)
        first,second=self.penalties(p,ids,context);smooth=first+second
        mn=self.mn_loss(predicted,ids) if self.cfg['lambda_MN'] else 0.
        delta=self.delta_loss(predicted,ids,A,context) if self.cfg['lambda_delta'] else 0.
        reg=self.cfg.get('lambda_smooth',.3)*smooth+self.cfg['lambda_delta']*delta
        if self.optional_trend is not None:reg=reg+self.optional_trend_loss(p,ids,context)
        objectives=np.stack([huber(residual[...,0])+reg,other+self.cfg['lambda_MN']*mn+reg],axis=-1)
        self.evaluations+=p.shape[0]*p.shape[1]
        return objectives,np.maximum(smooth-self.cfg['smooth_cap'],0.),smooth,predicted

def update_training_A(v,logs,A,anchor,regularization=.01,steps=20,transform=None,cfg=None):
    """Same bounded projected-gradient A update, restricted to five columns.
    Train-only whitening matches the logging residual part of the GA objective.
    The pore column is fixed throughout and receives no gradient update.
    """
    if transform is None:raise ValueError('Frozen training transform required')
    cfg=CONFIG if cfg is None else cfg;span=A_HI[:,:5]-A_LO[:,:5]
    z=(A[:,:5]-A_LO[:,:5])/span;z0=(anchor[:,:5]-A_LO[:,:5])/span
    scale=np.array(SCALES['log']);W=transform['W']
    def unpack(q):return np.column_stack([A_LO[:,:5]+q*span,np.array(cfg['fluid_response'])])
    def loss(q):
        r=(forward(v,unpack(q))-logs)/scale
        return .5*np.mean(huber(r[:,0]))+.5*np.mean(huber(r[:,1:]@W))+regularization*np.mean((q-z0)**2)
    before=loss(z);accepted=0
    for _ in range(steps):
        r=(forward(v,unpack(z))-logs)/scale
        dr=np.empty_like(r);dr[:,0]=.5*np.clip(r[:,0],-1,1)
        dr[:,1:]=(np.clip(r[:,1:]@W,-1,1)@W.T)/6
        grad=(dr.T@v[:,:5])/len(v)/scale[:,None]*span+2*regularization*(z-z0)/20
        old=loss(z);step=1.
        for _ in range(25):
            proposal=np.clip(z-step*grad,0,1)
            if loss(proposal)<=old+1e-14:break
            step*=.5
        else:break
        if np.max(abs(proposal-z))<1e-10:break
        z=proposal;accepted+=1
    after=loss(z);assert after<=before+1e-10
    return unpack(z),dict(Before=before,After=after,Accepted_steps=accepted)

def _continuous_segments(links, n_points):
    """Node ranges separated by a forbidden depth edge; end is exclusive."""
    starts=[0]
    for k,ok in enumerate(np.asarray(links,bool)):
        if not ok: starts.append(k+1)
    ends=starts[1:]+[n_points]
    return [(a,b) for a,b in zip(starts,ends) if b-a>=4]

def _solid_jacobian(v):
    """Jacobian of q=v[:4]/sum(v[:4]) with respect to all six volumes."""
    m=float(np.sum(v[:4]))
    if m<=1e-12:raise ValueError('Solid volume denominator is zero')
    J=np.zeros((4,6),float)
    J[:,:4]=np.eye(4)/m-v[:4,None]/(m*m)
    # q depends only on the first four entries in the unconstrained six-variable
    # coordinates. Closure is a separate LP equality, not a second denominator.
    J[:,4:]=0.
    return J

def _effective_closure_matrix(A,cal):
    """Return the actual calibrated response matrix and closure-reduced Jacobian."""
    Aeff=np.asarray(A,float).copy()
    Aeff[0]*=float(cal[0])
    J=(Aeff[:,:5]-Aeff[:,[5]])/np.asarray(SCALES['log'],float)[:,None]
    return Aeff,J

def _closure_null_mode(A,cal):
    """Exact closure-compatible null mode of the calibrated four-log/five-free-volume map."""
    Aeff,J=_effective_closure_matrix(A,cal)
    _,singular,Vt=np.linalg.svd(J,full_matrices=True)
    n=Vt[-1].copy()
    # Stable sign convention: positive coordinate decreases V1 and increases V2.
    if n[0]>0:n=-n
    n6=np.r_[n,-np.sum(n)]
    n6=n6/max(np.linalg.norm(n6),1e-12)
    return Aeff,J,singular,n6

def weak_mode_state(A,cal,depth,base_profile,links,cfg):
    """Identify the exact closure-compatible null mode using the calibrated forward model."""
    Aeff,J,singular,n6=_closure_null_mode(A,cal)
    z=np.asarray(base_profile)@n6
    h=np.diff(np.asarray(depth,float));d1=np.diff(z)/h
    d2=2*(d1[1:]-d1[:-1])/(h[1:]+h[:-1])
    valid=np.asarray(links,bool)[:-1]&np.asarray(links,bool)[1:]
    x=d2[valid]
    if len(x):
        med=np.median(x);scale=1.4826*np.median(abs(x-med))
    else:scale=0.
    scale=max(float(scale),float(cfg['profile_weak_mode_floor']))
    return dict(vector=n6,scale=scale,valid=valid,smallest_singular=float(singular[-1]),
                null_response_max=float(np.max(np.abs(Aeff@n6))),
                closure_reduced_rank=int(np.linalg.matrix_rank(J)))

def weak_mode_loss(profile,depth,state):
    z=np.asarray(profile)@state['vector']
    h=np.diff(np.asarray(depth,float));d1=np.diff(z)/h
    d2=2*(d1[1:]-d1[:-1])/(h[1:]+h[:-1])
    valid=state['valid']
    weight=state.get('edge_curvature_weight',np.ones(len(d2)))
    return float(np.sum(huber(d2[valid]/state['scale'])*weight[valid])/len(profile)) if valid.any() else 0.

def _evaluate_profiles(profiles,obj,A,weak_state=None):
    n=len(obj.depth);ids=np.arange(n);F=np.zeros((len(profiles),2));CV=np.zeros(len(profiles));SM=np.zeros(len(profiles))
    for k,profile in enumerate(profiles):
        f,cv,sm,_=obj.evaluate(profile[:,None,:],ids,A,profile)
        F[k]=f[:,0,:].mean(0);CV[k]=float(np.max(cv[:,0]));SM[k]=float(sm[:,0].mean())
        if weak_state is not None:
            weak=float(obj.cfg['profile_weak_mode_weight'])*weak_mode_loss(profile,obj.depth,weak_state)
            F[k]+=weak
    return F,CV,SM

def _profile_order(F,CV,SM,aspiration=(1.,1.)):
    rank,crowd=rank_crowding(F[None,:,:],CV[None,:]);rank=rank[0];crowd=crowd[0]
    z=F/np.asarray(aspiration,float)
    score=np.max(z,axis=1)+1e-6*np.sum(z,axis=1)+1e-10*SM
    order=np.lexsort((score,-crowd,rank))
    return order,rank,crowd,score

def _select_profile_hof(pool,F,CV,SM,H,aspiration=(1.,1.)):
    """Keep the best scalarized feasible elite plus a Pareto-diverse elite."""
    order,rank,crowd,score=_profile_order(F,CV,SM,aspiration)
    feasible=np.flatnonzero((rank==0)&(CV<=1e-12))
    if len(feasible)==0:feasible=np.flatnonzero(rank==rank.min())
    best=int(feasible[np.argmin(score[feasible])])
    chosen=[best]
    if H>1 and len(feasible)>1:
        rest=np.array([i for i in feasible if i!=best],int)
        diverse=int(rest[np.argmax(crowd[rest])])
        chosen.append(diverse)
    if len(chosen)<H:
        for i in order:
            if int(i) not in chosen:chosen.append(int(i))
            if len(chosen)>=H:break
    return pool[np.asarray(chosen[:H],int)].copy()

def solve(depth,logs,A,seed,config=None,gr_calibration=(1.,0.),sample_ids=None,synthetic=False,train_shared_A=False,transform=None,optional_trend=None):
    """Six genes; shared A trained per interval.
    Optional precomputed derivative constraints are off by default.
    Chebyshev uses fixed [1,1] scales. No asymmetric GR threshold selects a point;
    inherited log_cap is infinity, so only front/smooth feasibility enters pool.
    """
    t0=time.perf_counter();cfg=dict(CONFIG);cfg.update(config or {})
    A=validate_A(A,cfg['fluid_response']);depth=np.asarray(depth,float);logs=np.asarray(logs,float)
    if train_shared_A and tuple(gr_calibration)!=(1.,0.):raise ValueError('Fit shared A on raw training responses before GR calibration')
    s=len(depth);n=cfg['population'];gens=cfg['generations']
    if logs.shape!=(s,4) or not np.isfinite(logs).all() or not np.isfinite(depth).all():raise ValueError('Input shape/finiteness')
    if n<4 or n%2 or gens<1:raise ValueError('Even population >=4, positive generations')
    if gr_calibration[0]<=0 or not np.isfinite(gr_calibration).all():raise ValueError('Positive finite GR affine scale required')
    if cfg['aspiration']!=[1.,1.]:raise ValueError('Equal fixed Chebyshev objective scales required')
    ids=np.arange(s) if sample_ids is None else np.asarray(sample_ids)
    if len(ids)!=s or len(np.unique(ids))!=s:raise ValueError('Distinct depth IDs required')
    rng=Streams(seed,ids);geo=geometry(depth,logs,np.array(SCALES['edge']),cfg['edge_threshold'])
    if transform is None:raise ValueError('Frozen training-only transform required')
    if cfg.get('morphology_enabled'):geo=morphology_geometry(depth,logs,cfg,transform)
    obj=Objective(depth,logs,geo,cfg,gr_calibration,transform,optional_trend)
    pop=lhs_population(rng,n);context=pop[:,0].copy();initial=pop.copy();history=[];stats=[];anchor=A.copy();A_updates=[]
    for generation in range(gens):
        if train_shared_A and generation%cfg['shared_A_interval']==0:
            A,rec=update_training_A(context,logs,A,anchor,cfg['shared_A_regularization'],cfg['shared_A_steps'],transform,cfg)
            rec['Generation']=generation;A_updates.append(rec)
        for color in range(3):
            group=np.arange(color,s,3)
            if not len(group):continue
            op=Streams(seed+1000003*(generation+1),ids[group]);current=pop[group]
            f,cv,_,_=obj.evaluate(current,group,A,context)
            diversity=np.mean(np.std(current,axis=1)/(UB-LB),axis=1)
            pm=np.clip(.05+.3*(1-np.minimum(diversity/.15,1)),.05,.35)
            child,record,_=hybrid_offspring(current,f,cv,op,pm,cfg['de_share'],cfg['DE_F'],cfg['DE_CR'])
            record.update(Generation=generation,Color=color);stats.append(record)
            combined=np.concatenate([current,child],axis=1);ff,vv,_,_=obj.evaluate(combined,group,A,context)
            assert np.allclose(ff[:,:n],f,rtol=0,atol=1e-12)
            chosen,_=environmental_select(combined,ff,vv,n);pop[group]=chosen
            fs,vs,cs,_=obj.evaluate(chosen,group,A,context)
            best,_=choose_pareto(fs,vs,cs,[1.,1.],np.inf)
            context[group]=chosen[np.arange(len(group)),best]
        f,v,sm,_=obj.evaluate(context[:,None],np.arange(s),A,context)
        history.append(dict(Generation=generation,J_GR=f[...,0].mean(),J_other=f[...,1].mean(),Smooth=sm.mean(),Smooth_violation_N=int((v>1e-12).sum())))
    f,cv,sm,pred=obj.evaluate(context[:,None],np.arange(s),A,context)
    pf,pc,_,_=obj.evaluate(pop,np.arange(s),A,context);rank,_=rank_crowding(pf,pc)
    at=np.argmin(np.max(abs(pop-context[:,None]),axis=-1),axis=1);onfront=rank[np.arange(s),at]==0
    assert np.max(abs(context.sum(1)-1))<1e-8 and (context>=LB-1e-10).all() and (context<=UB+1e-10).all()
    first,second=obj.penalties(context[:,None],np.arange(s),context)
    loss=huber((pred[:,0]-logs)/np.array(SCALES['log']))
    whitened=((pred[:,0,1:]-logs[:,1:])/np.array(SCALES['log'])[1:])@transform['W']
    mn,valid=mn_coordinates(pred[:,0],cfg);mn_obs,valid_obs=mn_coordinates(logs,cfg)
    return dict(V=context,A=A,response=pred[:,0],raw_response=forward(context,A),J_GR=loss[:,0],J_other=huber(whitened).mean(-1),
                J_MN=obj.mn_loss(pred[:,0],np.arange(s)),J_delta=obj.delta_loss(pred,np.arange(s),A,context)[:,0],MN=mn,MN_observed=mn_obs,MN_valid=valid&valid_obs,
                objective_GR=f[:,0,0],objective_other=f[:,0,1],first_penalty=first[:,0],second_penalty=second[:,0],
                smooth=sm[:,0],violation=cv[:,0],usable=(cv[:,0]<=1e-12)&onfront,on_front=onfront,
                population=pop,initial_population=initial,objectives=pf,rank=rank,history=history,stats=stats,
                seconds=time.perf_counter()-t0,evaluations=obj.evaluations,gr_calibration=gr_calibration,synthetic=synthetic,
                initial_A=anchor,A_updates=A_updates,train_shared_A=train_shared_A,A_array_SHA256=array_sha(A),transform=transform,
                trend_loss=obj.optional_trend_loss(context[:,None],np.arange(s),context)[:,0],
                boundary_strength=geo.get('boundary_strength',np.zeros(s-1)),
                bprime_trend_enabled=bool(obj.optional_trend is not None and obj.optional_trend.get('available')))

def deserialize_model(s):
    x=json.loads(s);x['A']=np.array(x['A']);x['cal']=tuple(x['cal'])
    for k in ['W','Correlation','Shrunk','MN_scale','Morph_first_scale','Morph_second_scale','Morph_log_scale']:
        if k in x['transform']:x['transform'][k]=np.array(x['transform'][k])
    return x

def build_nested_blocks(depth,links,cfg,generation=0):
    """Physical-depth partitions; children are strict subsets of their parent.
    A small predetermined phase shift prevents permanent bin-boundary locking.
    """
    blocks=[];counter=0
    lengths=[cfg['profile_macro_m'],cfg['profile_meso_m'],cfg['profile_micro_m']]
    def partition(lo,hi,level,parent,segment):
        nonlocal counter
        width=lengths[level];start=lo
        phase=(generation%4)*width/8 if level==0 else 0.
        while start<hi:
            end=min(hi,int(np.searchsorted(depth,depth[start]+width-(phase if start==lo else 0.),side='left')))
            end=max(start+1,end)
            if end-start>=3:
                key=counter;counter+=1
                rec=dict(ID=key,Parent=parent,Level=['Macro','Meso','Micro'][level],a=start,b=end,
                         Segment_start=segment[0],Segment_end=segment[1],N=end-start,
                         Start=float(depth[start]),End=float(depth[end-1]))
                blocks.append(rec)
                if level<2:partition(start,end,level+1,key,segment)
            start=end
    for segment in _continuous_segments(links,len(depth)):partition(*segment,0,-1,segment)
    return blocks

def _point_indicators(profile,logs,A,cal,geo,cfg,state):
    response=forward(profile,A,cal);res=(response-logs)/np.asarray(SCALES['log'])
    residual=res.copy();residual[:,1:]=residual[:,1:]@state['W']
    R=huber(residual).mean(1);G=np.zeros(len(profile));C=np.zeros(len(profile));H=np.zeros(len(profile))
    dg=np.diff(res,axis=0)*geo['edge_factor'][:,None]
    ge=huber(dg).mean(1)*geo['edge_weight'];G[:-1]+=.5*ge;G[1:]+=.5*ge
    h=np.diff(state['depth']);null=profile@state['vector'];d1=np.diff(null)/h
    d2=2*np.diff(d1)/(h[:-1]+h[1:]);C[1:-1]=huber(d2/state['scale'])*geo['weight'][1:-1]
    cv=(geo['coeff'][1:-1,0,None]*profile[:-2]+geo['coeff'][1:-1,1,None]*profile[1:-1]+geo['coeff'][1:-1,2,None]*profile[2:])
    observable=cv-(cv@state['vector'])[:,None]*state['vector']
    H[1:-1]=huber(observable/cfg['second_scale']).mean(1)*geo['weight'][1:-1]
    return np.c_[R,G,C,H]

def make_search_state(profile,depth,logs,A,cal,geo,cfg,transform):
    state=weak_mode_state(A,cal,depth,profile,geo['links'],cfg)
    state.update(depth=np.asarray(depth),W=transform['W'],edge_curvature_weight=geo['weight'][1:-1])
    if cfg.get('direction_split'):
        state['direction']=direction_state(A,cal,transform,cfg);state['shape_ops']=shape_operators(depth,geo['links'],cfg['shape_windows_m'])
    raw=_point_indicators(profile,logs,A,cal,geo,cfg,state)
    state['IPV_scales']=np.maximum(np.quantile(raw,.75,axis=0),1e-6)
    state['cooldown']={};return state

def score_blocks(profile,depth,logs,A,cal,geo,cfg,state,generation=0):
    raw=_point_indicators(profile,logs,A,cal,geo,cfg,state)
    t=raw/state['IPV_scales'];normal=t/(1.+t)
    blocks=build_nested_blocks(depth,geo['links'],cfg,generation)
    guide,amplitude=guided_state(profile,logs,A,cal,cfg,state) if cfg.get('guided_enabled') else (None,None)
    for b in blocks:
        r=normal[b['a']:b['b']].mean(0)
        b.update(dict(zip(['R','G','C','H'],map(float,r))))
        b['IPV']=float(r@np.asarray(cfg['profile_ipv_weights']))
        if guide is not None:
            b['Guide']=guide[b['a']:b['b']];b['Amplitude_deficit']=float(amplitude[b['a']:b['b']].mean());b['IPV']+=cfg['ipv_amplitude_weight']*b['Amplitude_deficit']
        b['Cost']=float(b['N']+2*np.ceil(cfg['profile_context_m']/geo['step']))
    return blocks

def capture_blocks(blocks,cfg,geo,state,generation):
    """First derive K from node-cost budget, then rank by label-free IPV.
    Near-top active scales get one representative before remaining slots.
    No pass over all blocks; good blocks and cooled-down blocks remain untouched.
    """
    budget=max(4,int(cfg['profile_lp_budget_m']/geo['step']))
    eligible=[b for b in blocks if b['IPV']>=cfg['profile_ipv_floor'] and
              state['cooldown'].get((b['Level'],b['a'],b['b']),-1)<=generation]
    if not cfg['profile_lp_multiscale']:eligible=[b for b in eligible if b['Level']=='Meso']
    if not eligible:return [],dict(K=0,Node_budget=budget,Eligible=0)
    K=min(cfg['profile_lp_max_blocks'],len(eligible),max(1,int(budget/np.mean([b['Cost'] for b in eligible]))))
    ranked=sorted(eligible,key=lambda b:(-b['IPV'],b['Cost'],b['a']))
    if cfg.get('enhanced_lp'):
        # Reserve scale coverage before filling the remaining IPV-ranked budget.
        K=min(cfg['profile_lp_max_blocks'],len(eligible));selected=[];spent=0
        def take(b):
            nonlocal spent
            if len(selected)>=K or spent+b['Cost']>budget:return False
            if any(not(b['b']<=x['a'] or b['a']>=x['b']) for x in selected):return False
            selected.append(b);spent+=b['Cost'];return True
        for level,quota in [('Macro',1),('Meso',2)]:
            count=0
            for b in ranked:
                if b['Level']==level and take(b):
                    count+=1
                    if count>=quota:break
        for b in ranked:take(b)
    else:
        leaders=[]
        for level in ['Macro','Meso','Micro']:
            group=[b for b in ranked if b['Level']==level]
            if group and group[0]['IPV']>=.75*ranked[0]['IPV']:leaders.append(group[0])
        leaders.sort(key=lambda b:-b['IPV']);selected=[];spent=0
        for b in leaders+ranked:
            if len(selected)>=K:break
            if spent+b['Cost']>budget:continue
            if any(not(b['b']<=x['a'] or b['a']>=x['b']) for x in selected):continue
            selected.append(b);spent+=b['Cost']
    return selected,dict(K=K,Captured=len(selected),Node_budget=budget,Node_cost=spent,Eligible=len(eligible))

def _taper(depth,a,b):
    if b-a<3:return np.zeros(b-a)
    t=(depth[a:b]-depth[a])/max(depth[b-1]-depth[a],1e-12)
    return np.sin(np.pi*t)**2

def nested_block_mutation(profile,depth,links,cfg,rng,blocks=None,return_record=False):
    if blocks is None:blocks=build_nested_blocks(depth,links,cfg)
    if not blocks:return (profile.copy(),dict(Status='NO_BLOCK')) if return_record else profile.copy()
    weights=np.array([max(b.get('IPV',.5),.01) for b in blocks]);weights/=weights.sum()
    block=blocks[int(rng.choice(len(blocks),p=weights))];a,b=block['a'],block['b'];n=b-a
    child=profile.copy();scales=np.asarray(cfg['profile_mutation_scales']);t=(depth[a:b]-depth[a])/max(depth[b-1]-depth[a],1e-12)
    if cfg.get('guided_enabled') and 'Guide' in block and rng.random()<cfg['guided_probability']:
        perturb=cfg['guided_strength']*_taper(depth,a,b)[:,None]*np.asarray(block['Guide'])
        child[a:b]=project(profile[a:b]+perturb)
        record=dict(Status='OK',Mode='log_guided_observable',Level=block['Level'],Start=float(depth[a]),End=float(depth[b-1]),IPV=block['IPV'],Max_step=float(abs(child[a:b]-profile[a:b]).max()),Effective_N=int((np.max(abs(child[a:b]-profile[a:b]),axis=1)>1e-12).sum()))
        return (child,record) if return_record else child
    if not cfg['profile_correlated_mutation']:
        mode='independent_ablation';noise=rng.normal(size=(n,6))
    elif block['Level']=='Macro':
        mode='block_level';noise=np.ones((n,1))*rng.normal(size=(1,6))
    elif block['Level']=='Meso' or rng.random()<.8:
        mode='low_frequency';basis=np.c_[np.ones(n),np.sin(np.pi*t),np.sin(2*np.pi*t)]
        noise=basis@rng.normal(size=(3,6))/np.sqrt(3.)
    else:
        mode='micro_limited';noise=.2*rng.normal(size=(n,6))
    perturb=_taper(depth,a,b)[:,None]*noise*scales
    perturb-=perturb.sum(1,keepdims=True)/6.
    child[a:b]=project(profile[a:b]+perturb)
    record=dict(Status='OK',Mode=mode,Level=block['Level'],Start=float(depth[a]),End=float(depth[b-1]),
                IPV=block.get('IPV',np.nan),Effective_N=int(np.sum(np.max(abs(child[a:b]-profile[a:b]),axis=1)>1e-12)),
                Max_step=float(np.max(abs(child[a:b]-profile[a:b]))))
    return (child,record) if return_record else child

def nested_block_crossover(parent_a,parent_b,depth,links,cfg,rng,blocks=None,return_record=False):
    """Mid-ranked blocks from distinct macro parents form a ring.
    Transfer whole six-component patterns by convex depth interpolation and a
    tapered convex blend. Full target-depth fitness, not donor fitness, is used.
    """
    if blocks is None:blocks=build_nested_blocks(depth,links,cfg)
    meso=sorted([b for b in blocks if b['Level']=='Meso'],key=lambda b:b.get('IPV',0))
    aout=parent_a.copy();bout=parent_b.copy();chosen=[]
    middle=meso[len(meso)//4:max(len(meso)//4+1,3*len(meso)//4)]
    if len(middle)<2:middle=meso
    for k in rng.permutation(len(middle)):
        rec=middle[k]
        if all(rec['Parent']!=b['Parent'] for b in chosen):chosen.append(rec)
        if len(chosen)==3:break
    if len(chosen)<2 and len(meso)>=2:chosen=meso[:2]
    if not cfg['profile_ring_enabled']:chosen=chosen[:1]
    pairs=[]
    for k,target in enumerate(chosen):
        donor=chosen[(k+1)%len(chosen)] if len(chosen)>1 else target
        a,b=target['a'],target['b'];c,d=donor['a'],donor['b']
        tx=(depth[a:b]-depth[a])/max(depth[b-1]-depth[a],1e-12)
        dx=(depth[c:d]-depth[c])/max(depth[d-1]-depth[c],1e-12)
        va=np.column_stack([np.interp(tx,dx,parent_a[c:d,j]) for j in range(6)])
        vb=np.column_stack([np.interp(tx,dx,parent_b[c:d,j]) for j in range(6)])
        blend=.5*_taper(depth,a,b)[:,None]
        aout[a:b]=(1-blend)*parent_a[a:b]+blend*vb
        bout[a:b]=(1-blend)*parent_b[a:b]+blend*va
        pairs.append([target['ID'],donor['ID']])
    record=dict(Status='OK' if chosen else 'NO_BLOCK',Pairs=json.dumps(pairs),Cross_macro=any(b['Parent']!=chosen[0]['Parent'] for b in chosen) if chosen else False)
    return (aout,bout,record) if return_record else (aout,bout)

def _mn_jacobian(response,A,cfg):
    fluid=np.asarray(cfg['fluid_response']);den=response[2]-fluid[2]
    if abs(den)<=cfg['mn_density_guard']:return None
    jm=.003*(-A[1]*den-(fluid[1]-response[1])*A[2])/(den*den)
    jn=(-A[3]/100.*den-(fluid[3]-response[3])/100.*A[2])/(den*den)
    return np.vstack([jm,jn])

def _profile_merit(profile,obj,A,state):
    F,CV,SM=_evaluate_profiles(np.asarray([profile]),obj,A,state)
    score=float(np.max(F[0])+1e-6*np.sum(F[0])+1e-10*SM[0])
    return F[0],float(CV[0]),float(SM[0]),score

def _assemble_local_slp(profile,origin,depth,logs,A,cal,transform,geo,cfg,state,block,trust_factor=1.):
    """Sparse LP for a PWL-Huber surrogate of linearized C-GA residuals.
    Huber is approximated by chords on |r| in [0,.5,1], exact linear tails.
    q and M-N are sequentially linearized; this is not a quadratic program.
    """
    from scipy.sparse import coo_matrix
    n=len(depth);a=max(block['Segment_start'],int(np.searchsorted(depth,block['Start']-cfg['profile_context_m'],side='left')))
    b=min(block['Segment_end'],int(np.searchsorted(depth,block['End']+cfg['profile_context_m'],side='right')))
    ids=np.arange(a,b);m=len(ids);nd=6*m;pred=forward(profile,A,cal);q=solid(profile)
    J={int(k):_solid_jacobian(profile[k]) for k in ids};terms=[]
    def coefficients(nodes,vectors):
        out={}
        for k,vec in zip(nodes,vectors):
            if a<=k<b:
                for j,val in enumerate(vec):
                    if val:out[6*(k-a)+j]=out.get(6*(k-a)+j,0.)+float(val)
        return out
    def add(r,jac,weight,kind):
        if weight>0:terms.append((float(r),jac,float(weight),kind))
    scale=np.asarray(SCALES['log']);W=np.asarray(transform['W']);B=A/scale[:,None];B=B.copy();B[0]*=cal[0]
    Bw=B.copy();Bw[1:]=(B[1:].T@W).T
    residual=(pred-logs)/scale;rw=residual.copy();rw[:,1:]=rw[:,1:]@W
    for k in ids:
        for ch in range(4):add(rw[k,ch],coefficients([k],[Bw[ch]]),(.5 if ch==0 else 1./6.)/n,'log')
    lam_mn=float(cfg['lambda_MN']);mn_obs,ov=mn_coordinates(logs,cfg);mn_pre,pv=mn_coordinates(pred,cfg)
    if lam_mn:
        for k in ids:
            jac=_mn_jacobian(pred[k],A,cfg)
            if jac is not None and ov[k] and pv[k]:
                for j in range(2):add((mn_pre[k,j]-mn_obs[k,j])/transform['MN_scale'][j],coefficients([k],[jac[j]/transform['MN_scale'][j]]),.5*lam_mn/n,'MN')
    pairs=[k for k in range(max(0,a-1),min(n-1,b)) if geo['links'][k]]
    for left in pairs:
        right=left+1;ef=geo['edge_factor'][left];w=geo['edge_weight'][left]
        if cfg['lambda_delta']:
            dr=(residual[right]-residual[left])*ef
            for ch in range(4):add(dr[ch],coefficients([left,right],[-ef*B[ch],ef*B[ch]]),cfg['lambda_delta']*w/(4*n),'delta')
        basis=state['direction']['obs'];null=state['direction']['null']
        for j in range(4):
            vec=basis[:,j]*ef/cfg['profile_lp_tv_scale']
            add((profile[right]-profile[left])@vec,coefficients([left,right],[-vec,vec]),cfg['profile_lp_tv_weight']*w/(4*n),'observable_TV')
        vec=null*ef/cfg['null_tv_scale']
        add((profile[right]-profile[left])@vec,coefficients([left,right],[-vec,vec]),cfg['null_tv_weight']*w/n,'null_TV')
    centers=[k for k in range(max(1,a-1),min(n-1,b+1)) if geo['valid'][k]]
    weakz=profile@state['vector']
    for k in centers:
        nodes=[k-1,k,k+1];c=geo['coeff'][k];w=geo['weight'][k]
        for j in range(4):
            vec=state['direction']['obs'][:,j]/cfg['profile_lp_curvature_scale']
            add(c@(profile[nodes]@vec),coefficients(nodes,[cc*vec for cc in c]),cfg['profile_lp_curvature_weight']*w/(4*n),'observable_curvature')
        hm=depth[k]-depth[k-1];hp=depth[k+1]-depth[k]
        cw=np.array([2/(hm*(hm+hp)),-2/(hm*hp),2/(hp*(hm+hp))])/state['scale']
        add(cw@weakz[nodes],coefficients(nodes,[t*state['vector'] for t in cw]),cfg['profile_weak_mode_weight']*w/n,'weak')
    if cfg.get('lambda_shape',0):
        for D in state['shape_ops']:
            centers=np.unique(D[:,ids].nonzero()[0]);contrast=D@residual
            for k in centers:
                row=D.getrow(k);nodes=row.indices;weights=row.data
                for ch in range(4):add(contrast[k,ch],coefficients(nodes,[w*B[ch] for w in weights]),cfg['lambda_shape']/(4*n*len(state['shape_ops'])),'log_shape')
    # Each epigraph u >= +/-slope * (r0 + J*dV) + intercept is linear.
    rows=[];cols=[];data=[];rhs=[];row=0;cobj=np.zeros(nd+len(terms))
    slopes=[.25,.75,1.];intercepts=[0.,-.25,-.5]
    for i,(r,jac,weight,kind) in enumerate(terms):
        cobj[nd+i]=weight
        for slope,intercept in zip(slopes,intercepts):
            for sign in [1.,-1.]:
                for col,val in jac.items():rows.append(row);cols.append(col);data.append(sign*slope*val)
                rows.append(row);cols.append(nd+i);data.append(-1.)
                rhs.append(-sign*slope*r-intercept);row+=1
    aub=coo_matrix((data,(rows,cols)),shape=(row,len(cobj))).tocsr()
    er=np.repeat(np.arange(m),6);ec=np.arange(nd);aeq=coo_matrix((np.ones(nd),(er,ec)),shape=(m,len(cobj))).tocsr()
    trust=np.asarray(cfg['profile_lp_trust'])*{'Macro':1.5,'Meso':1.,'Micro':.6}[block['Level']]
    taper=np.ones(m)
    if a>block['Segment_start']:taper=np.minimum(taper,(depth[ids]-depth[a])/max(cfg['profile_context_m'],geo['step']))
    if b<block['Segment_end']:taper=np.minimum(taper,(depth[b-1]-depth[ids])/max(cfg['profile_context_m'],geo['step']))
    taper=np.clip(taper,0,1);bounds=[]
    for ii,k in enumerate(ids):
        for j in range(6):
            radius=trust[j]*taper[ii]
            lo=max(LB[j],origin[k,j]-radius,profile[k,j]-radius*trust_factor)-profile[k,j]
            hi=min(UB[j],origin[k,j]+radius,profile[k,j]+radius*trust_factor)-profile[k,j]
            if hi<lo and lo-hi<1e-10:lo=hi=0.
            bounds.append((float(lo),float(hi)))
    bounds +=[(0.,None)]*len(terms)
    return dict(c=cobj,A_ub=aub,b_ub=np.asarray(rhs),A_eq=aeq,b_eq=1.-profile[ids].sum(1),bounds=bounds,
                ids=ids,terms=terms,nd=nd,trust=trust,taper=taper,a=a,b=b)

def block_lp_mutation(profile,depth,logs,A,cal,transform,geo,cfg,rng,weak_state=None,block=None,obj=None,generation=0):
    """Real HiGHS SLP with explicit acceptance and immutable exterior values."""
    started=time.perf_counter();origin=profile.copy();current=profile.copy()
    if weak_state is None:weak_state=make_search_state(profile,depth,logs,A,cal,geo,cfg,transform)
    state=weak_state
    if obj is None:obj=Objective(depth,logs,geo,cfg,cal,transform)
    if block is None:
        candidates=score_blocks(profile,depth,logs,A,cal,geo,cfg,state,generation);selected,_=capture_blocks(candidates,cfg,geo,state,generation)
        if not selected:return current,dict(Status='SKIP_GOOD_OR_NO_BLOCK',N=0,steps=[])
        block=selected[0]
    initial=_profile_merit(profile,obj,A,state);steps=[];factor=1.;accepted=0;consecutive_rejects=0
    for iteration in range(cfg['profile_slp_steps']):
        before=_profile_merit(current,obj,A,state);spec=_assemble_local_slp(current,origin,depth,logs,A,cal,transform,geo,cfg,state,block,factor)
        rec=dict(Iteration=iteration+1,Level=block['Level'],Block_ID=block['ID'],Parent=block['Parent'],
                 Start=block['Start'],End=block['End'],Context_start=float(depth[spec['a']]),Context_end=float(depth[spec['b']-1]),
                 IPV=block['IPV'],R=block['R'],G=block['G'],C=block['C'],H=block['H'],N=len(spec['ids']),
                 Variables=len(spec['c']),Inequalities=spec['A_ub'].shape[0],Trust_factor=factor,
                 Before_F1=before[0][0],Before_F2=before[0][1],Before_score=before[3],Before_CV=before[1],Accepted=False)
        t=time.perf_counter()
        try:
            fit=linprog(spec['c'],A_ub=spec['A_ub'],b_ub=spec['b_ub'],A_eq=spec['A_eq'],b_eq=spec['b_eq'],bounds=spec['bounds'],method='highs',options={'time_limit':cfg['profile_lp_time_limit'],'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8})
            rec.update(Solver_status=int(fit.status),Solver_message=fit.message,Iterations=int(getattr(fit,'nit',0)),Solve_seconds=time.perf_counter()-t)
            if not fit.success or fit.x is None or not np.isfinite(fit.x).all():
                rec['Status']='LP_FAILED';steps.append(rec);factor*=.5;continue
            child=current.copy();child[spec['ids']]+=fit.x[:spec['nd']].reshape(-1,6)
            rec.update(LP_objective=float(fit.fun),Closure=float(np.max(abs(child.sum(1)-1))),Bound=float(max(np.maximum(LB-child,0).max(),np.maximum(child-UB,0).max())))
            exterior=np.ones(len(depth),bool);exterior[spec['ids']]=False
            rec['Exterior_change']=float(np.max(abs(child[exterior]-origin[exterior]))) if exterior.any() else 0.
            dv=child-current;active=spec['ids'];rec['Candidate_SHA256']=array_sha(child)
            rec['Delta_max']=float(abs(dv).max());rec['Delta_RMS']=float(np.sqrt(np.mean(dv[active]**2)))
            rec['Null_delta_RMS']=float(np.sqrt(np.mean((dv[active]@state['vector'])**2)))
            for jj,name in enumerate(V_NAMES):
                rec['Delta_'+name+'_max']=float(abs(dv[active,jj]).max());rec['Delta_'+name+'_mean']=float(dv[active,jj].mean())
            rec['Active_lower']=int(np.isclose(child[active],LB,atol=1e-8,rtol=0).sum());rec['Active_upper']=int(np.isclose(child[active],UB,atol=1e-8,rtol=0).sum())
            rec['Active_trust']=int((abs(child[active]-origin[active])>=spec['taper'][:,None]*spec['trust']-1e-8).sum())
            for label,vv in [('Before',current),('After',child)]:
                terms=objective_terms(vv,obj,A,state)
                for key,value in terms.items():rec[label+'_'+key]=value
            rec['Trust_violation']=float(np.maximum(abs(child[spec['ids']]-origin[spec['ids']])-spec['taper'][:,None]*spec['trust'],0).max())
            boundary_nodes=[]
            if spec['a']>block['Segment_start']:boundary_nodes.append(spec['a'])
            if spec['b']<block['Segment_end']:boundary_nodes.append(spec['b']-1)
            rec['Boundary_change']=float(np.max(abs(child[boundary_nodes]-origin[boundary_nodes]))) if boundary_nodes else 0.
            valid=rec['Closure']<=1e-8 and rec['Bound']<=1e-8 and rec['Exterior_change']==0 and rec['Boundary_change']<=1e-8 and rec['Trust_violation']<=1e-8
            after=_profile_merit(child,obj,A,state)
            rec.update(After_F1=after[0][0],After_F2=after[0][1],After_score=after[3],After_CV=after[1])
            guard=bool(np.all(after[0]<=before[0]+cfg['profile_lp_objective_guard']*np.maximum(abs(before[0]),1e-6)+1e-10))
            improve=(after[1]<before[1]-1e-9) or (after[1]<=before[1]+1e-10 and after[3]<before[3]-1e-10 and guard)
            if valid and improve:
                current=child;accepted+=1;consecutive_rejects=0;rec.update(Status='ACCEPTED',Accepted=True);factor=min(1.,factor*1.25)
            else:rec['Status']='REJECTED_FULL_OBJECTIVE' if valid else 'REJECTED_CONSTRAINT';factor*=.5;consecutive_rejects+=1
            steps.append(rec)
            if cfg.get('enhanced_lp'):
                relative=(before[3]-after[3])/max(abs(before[3]),1e-12)
                if (rec['Accepted'] and 0<=relative<1e-4) or consecutive_rejects>=2:
                    rec['Early_stop']='small_gain' if rec['Accepted'] else 'two_rejections';break
        except Exception as exc:
            rec.update(Status='LP_EXCEPTION_SAFE_FALLBACK',Error=repr(exc),Solve_seconds=time.perf_counter()-t);steps.append(rec);factor*=.5
    final=_profile_merit(current,obj,A,state)
    return current,dict(Status='LP_ACCEPTED' if accepted else 'LP_NO_ACCEPTED_UPDATE',N=len(steps) and steps[-1]['N'],
                        Accepted_steps=accepted,Steps=len(steps),steps=steps,Seconds=time.perf_counter()-started,
                        Before_score=initial[3],After_score=final[3])

def profile_level_search(base_profile,depth,logs,A,cal,transform,cfg,seed):
    """Inherited whole-profile NSGA-II/HOF, with IPV-directed nested operators."""
    depth=np.asarray(depth,float);logs=np.asarray(logs,float);base_profile=np.asarray(base_profile,float)
    if not np.isfinite(depth).all() or np.any(np.diff(depth)<=0):raise ValueError('Ordered distinct finite depths required')
    if not np.isfinite(logs).all():raise ValueError('Split invalid logging rows before profile search; no filling is allowed')
    if cfg.get('bprime_trend_enabled'):raise ValueError('Main Stage6.6 does not accept prior input; optional trend API is separate')
    rng=np.random.default_rng(int(seed)+650013);n=len(depth);P=int(cfg['profile_population']);G=int(cfg['profile_generations']);H=int(cfg['profile_hof'])
    if P<6 or H<1 or H>=P:raise ValueError('Invalid profile population or HOF size')
    geo=geometry(depth,logs,np.asarray(SCALES['edge']),cfg['edge_threshold']);obj=Objective(depth,logs,geo,cfg,cal,transform)
    state=make_search_state(base_profile,depth,logs,A,cal,geo,cfg,transform)
    profiles=np.empty((P,n,6));profiles[0]=base_profile.copy();operators=[]
    blocks=score_blocks(base_profile,depth,logs,A,cal,geo,cfg,state)
    for k in range(1,P):profiles[k]=nested_block_mutation(base_profile,depth,geo['links'],cfg,rng,blocks)
    F,CV,SM=_evaluate_profiles(profiles,obj,A,state);hall=_select_profile_hof(profiles,F,CV,SM,H,cfg['aspiration'])
    history=[];lp_records=[];capture_records=[];allblocks=[]
    for gen in range(G):
        order,rank,crowd,score=_profile_order(F,CV,SM,cfg['aspiration'])
        eligible=np.flatnonzero((rank==0)&(CV<=1e-12));eligible=eligible if len(eligible) else np.flatnonzero(rank==rank.min())
        best=int(eligible[np.argmin(score[eligible])]);blocks=score_blocks(profiles[best],depth,logs,A,cal,geo,cfg,state,gen)
        allblocks.extend([dict(Generation=gen+1,**{k:v for k,v in b.items() if k!='Guide'}) for b in blocks]);children=np.empty_like(profiles)
        def tournament_pick():
            a,b=rng.integers(0,P,size=2)
            if rank[a]!=rank[b]:return int(a if rank[a]<rank[b] else b)
            if crowd[a]!=crowd[b]:return int(a if crowd[a]>crowd[b] else b)
            return int(a if score[a]<=score[b] else b)
        for k in range(0,P,2):
            ca,cb,rec=nested_block_crossover(profiles[tournament_pick()],profiles[tournament_pick()],depth,geo['links'],cfg,rng,blocks,True)
            operators.append(dict(Generation=gen+1,Operator='crossover',Child=k,**rec))
            children[k],rec=nested_block_mutation(ca,depth,geo['links'],cfg,rng,blocks,True);operators.append(dict(Generation=gen+1,Operator='mutation',Child=k,**rec))
            if k+1<P:
                children[k+1],rec=nested_block_mutation(cb,depth,geo['links'],cfg,rng,blocks,True);operators.append(dict(Generation=gen+1,Operator='mutation',Child=k+1,**rec))
        selected,capture=capture_blocks(blocks,cfg,geo,state,gen)
        if not cfg['profile_lp_enabled']:selected=[]
        capture_records.append(dict(Generation=gen+1,**capture))
        refined=profiles[best].copy()
        for b in selected:
            refined,rec=block_lp_mutation(refined,depth,logs,A,cal,transform,geo,cfg,rng,state,b,obj,gen)
            for step in rec['steps']:lp_records.append(dict(Generation=gen+1,**step))
            if not rec['Accepted_steps'] or rec['Before_score']-rec['After_score']<1e-6:
                state['cooldown'][(b['Level'],b['a'],b['b'])]=gen+3
        union=np.concatenate([profiles,children,hall,refined[None]],axis=0)
        Fu,Cu,Su=_evaluate_profiles(union,obj,A,state);uorder,urank,ucrowd,uscore=_profile_order(Fu,Cu,Su,cfg['aspiration'])
        keep=uorder[:P];profiles=union[keep].copy();F=Fu[keep];CV=Cu[keep];SM=Su[keep]
        hall=_select_profile_hof(union,Fu,Cu,Su,H,cfg['aspiration'])
        pop_hash={array_sha(v) for v in profiles};hall_hash={array_sha(v) for v in hall}
        for rec in lp_records:
            if rec['Generation']==gen+1:
                rec['Entered_population_exact']=rec.get('Candidate_SHA256') in pop_hash
                rec['Entered_HOF_exact']=rec.get('Candidate_SHA256') in hall_hash
                rec['Submitted_as_refined_exact']=rec.get('Candidate_SHA256')==array_sha(refined)
        hf,hc,hs=_evaluate_profiles(hall,obj,A,state);ho,hr,hcrowd,hscore=_profile_order(hf,hc,hs,cfg['aspiration'])
        ib=int(np.argmin(hscore));history.append(dict(Generation=gen+1,Best_J_GR=float(hf[ib,0]),Best_J_other=float(hf[ib,1]),Best_score=float(hscore[ib]),Best_smooth=float(hs[ib]),Best_smooth_violation=float(hc[ib]),Hall_of_Fame=len(hall),Captured_blocks=len(selected),LP_solves=sum(r['Generation']==gen+1 for r in lp_records),LP_accepted=sum(r['Generation']==gen+1 and r['Accepted'] for r in lp_records)))
    final_pool=np.concatenate([profiles,hall],axis=0);FF,CC,SS=_evaluate_profiles(final_pool,obj,A,state)
    order,rank,crowd,score=_profile_order(FF,CC,SS,cfg['aspiration']);choices=np.flatnonzero((rank==0)&(CC<=1e-12))
    if not len(choices):choices=np.flatnonzero(rank==rank.min())
    best=int(choices[np.argmin(score[choices])]);result=final_pool[best].copy()
    assert np.max(abs(result.sum(1)-1))<1e-8 and (result>=LB-1e-8).all() and (result<=UB+1e-8).all()
    for rec in lp_records:rec['Final_profile_exact']=rec.get('Candidate_SHA256')==array_sha(result)
    return result,dict(history=history,lp_records=lp_records,operators=operators,capture=capture_records,blocks=allblocks,
                       final_objectives=FF[best].tolist(),final_score=float(score[best]),final_smooth=float(SS[best]),final_smooth_violation=float(CC[best]),
                       profile_feasible=bool(CC[best]<=1e-12),evaluations=obj.evaluations,
                       weak_mode_vector=state['vector'].tolist(),weak_mode_scale=state['scale'],IPV_scales=state['IPV_scales'].tolist(),
                       base_weak_mode_loss=weak_mode_loss(base_profile,depth,state),final_weak_mode_loss=weak_mode_loss(result,depth,state))

def objective_terms(v,obj,A,state):
    pred=forward(v,A,obj.gr_calibration);r=(pred-obj.logs)/np.asarray(SCALES['log']);ids=np.arange(len(v))
    first,second=obj.penalties(v[:,None],ids,v)
    out=dict(J_GR=float(huber(r[:,0]).mean()),J_other=float(huber(r[:,1:]@obj.transform['W']).mean()),
             J_first=float(first.mean()),J_second=float(second.mean()),
             J_delta=float(obj.delta_loss(pred[:,None],ids,A,v).mean()),J_MN=float(obj.mn_loss(pred,ids).mean()),J_weak=weak_mode_loss(v,obj.depth,state))
    for k,ch in enumerate(CHANNELS):out[ch+'_MAE']=float(abs(pred[:,k]-obj.logs[:,k]).mean())
    return out

def config_for(model,method):
    cfg=dict(CONFIG);cfg.update(model['cfg'])
    cfg.update(bprime_trend_enabled=False,trend_weights=[0.,0.,0.],adaptation_enabled=False,morphology_enabled=False,
               enhanced_lp=method in ['C1','C3'])
    if cfg['enhanced_lp']:
        trust=np.array(cfg['profile_lp_trust'],float);trust[:2]*=1.25
        cfg.update(profile_lp_budget_m=24.,profile_lp_max_blocks=8,profile_slp_steps=4,profile_context_m=.5,profile_lp_trust=trust.tolist())
    return cfg

NEW_DEFAULTS=dict(direction_split=True,profile_lp_tv_weight=.035,profile_lp_tv_scale=.02,
                  profile_lp_curvature_weight=.01,profile_lp_curvature_scale=.02,
                  null_tv_weight=.05,null_tv_scale=.02,shape_windows_m=[.5,1.,2.],
                  guided_probability=.65,guided_strength=.5,guidance_damping=.02,
                  ipv_amplitude_weight=.2,lambda_shape=.1,guided_enabled=True)

CONFIG.update(NEW_DEFAULTS)

def direction_state(A,cal,transform,cfg):
    Q=np.linalg.svd(np.ones((1,6)),full_matrices=True)[2][1:].T
    eff=np.asarray(A,float).copy();eff[0]*=cal[0]
    B=eff/np.asarray(SCALES['log'])[:,None];B[1:]=transform['W'].T@B[1:]/np.sqrt(3.)
    U,s,Vh=np.linalg.svd(B@Q,full_matrices=True);obs=Q@Vh[:4].T;null=Q@Vh[-1]
    if null[0]>0:null=-null
    gain=s/(s*s+(cfg['guidance_damping']*s[0])**2)
    pinv=obs@np.diag(gain)@U.T
    return dict(Q=Q,obs=obs,null=null,singular=s,pinv=pinv,B=B,
                null_response=float(np.linalg.norm(eff@null)))

def shape_operators(depth,links,widths):
    """Depth-unit triangular local contrasts, never crossing a forbidden edge.
    These operators act inside objectives/proposals, never on final outputs.
    """
    from scipy.sparse import csr_matrix
    depth=np.asarray(depth);N=len(depth);operators=[]
    starts=np.r_[0,np.flatnonzero(~np.asarray(links))+1];ends=np.r_[starts[1:],N]
    for width in widths:
        rr=[];cc=[];vv=[]
        for start,end in zip(starts,ends):
            z=depth[start:end]
            if len(z)<2:continue
            cells=np.r_[np.diff(z)[0]/2,(z[2:]-z[:-2])/2,np.diff(z)[-1]/2]
            for local,i in enumerate(range(start,end)):
                lo=np.searchsorted(z,depth[i]-width/2,side='left');hi=np.searchsorted(z,depth[i]+width/2,side='right')
                ids=np.arange(lo,hi);weight=np.maximum(1-abs(z[ids]-depth[i])/(width/2),0)*cells[ids]
                if weight.sum()<=0:continue
                weight/=weight.sum();coeff=-weight;coeff[ids==local]+=1
                use=abs(coeff)>1e-14
                rr.extend([i]*int(use.sum()));cc.extend((ids[use]+start).tolist());vv.extend(coeff[use].tolist())
        operators.append(csr_matrix((vv,(rr,cc)),shape=(N,N)))
    return operators

def guided_state(profile,logs,A,cal,cfg,state):
    pred=forward(profile,A,cal);scale=np.asarray(SCALES['log']);res=(logs-pred)/scale
    contrasts=[D@res for D in state['shape_ops']]
    residual=.25*res+.75*np.mean(contrasts,axis=0)
    residual=np.clip(residual,-3.,3.);residual[:,1:]=residual[:,1:]@state['W']/np.sqrt(3.)
    dv=residual@state['direction']['pinv'].T
    # A single scalar per depth preserves the observable direction and closure.
    ratio=np.max(abs(dv)/np.asarray(cfg['profile_lp_trust']),axis=1)
    dv/=np.maximum(1.,ratio)[:,None]
    deficiencies=[]
    for D in state['shape_ops']:
        measured=D@(logs/scale);estimated=D@(pred/scale);norm=np.linalg.norm(measured,axis=1)
        deficit=np.maximum(norm-(measured*estimated).sum(1)/np.maximum(norm,1e-12),0.)
        deficiencies.append(deficit/(1+deficit)*np.minimum(1,norm/.2))
    return dv,np.mean(deficiencies,axis=0)

class Objective(Stage67Objective):
    def __init__(self,depth,logs,geo,config,gr_calibration,transform,optional_trend=None):
        super().__init__(depth,logs,geo,config,gr_calibration,transform,None)
        self.direction=None;self.ops=shape_operators(depth,geo['links'],config['shape_windows_m'])
    def bind_A(self,A):
        if self.direction is None:self.direction=direction_state(A,self.gr_calibration,self.transform,self.cfg)
    def direction_terms(self,p,ids,context):
        basis=self.direction['obs'];null=self.direction['null'];obs=context@basis;po=p@basis
        zn=context@null;pz=p@null;first=np.zeros(p.shape[:2]);second=np.zeros_like(first);nulltv=np.zeros_like(first)
        for side in [-1,1]:
            neighbor=np.clip(ids+side,0,len(context)-1);edge=np.clip(np.minimum(ids,ids+side),0,len(context)-2)
            ok=(ids+side>=0)&(ids+side<len(context));w=self.link_weight[edge]*ok;factor=self.geo['edge_factor'][edge]
            first+=.5*w[:,None]*huber((obs[neighbor,None]-po)*factor[:,None,None]/self.cfg['profile_lp_tv_scale']).mean(-1)
            nulltv+=.5*w[:,None]*huber((zn[neighbor,None]-pz)*factor[:,None]/self.cfg['null_tv_scale'])
        curvature=np.zeros_like(obs);c=self.geo['coeff'];curvature[1:-1]=c[1:-1,0,None]*obs[:-2]+c[1:-1,1,None]*obs[1:-1]+c[1:-1,2,None]*obs[2:]
        change=po-obs[ids,None]
        for offset in [-1,0,1]:
            centers=np.clip(ids+offset,0,len(context)-1);ok=(ids+offset>=0)&(ids+offset<len(context))
            cur=curvature[centers,None]+self.geo['coeff'][centers,1-offset,None,None]*change
            second+=huber(cur/self.cfg['profile_lp_curvature_scale']).mean(-1)*self.geo['weight'][centers,None]*ok[:,None]/3
        return first,second,nulltv
    def penalties(self,p,ids,context):
        first,second,nulltv=self.direction_terms(p,ids,context)
        return self.cfg['profile_lp_tv_weight']*first+self.cfg['null_tv_weight']*nulltv,self.cfg['profile_lp_curvature_weight']*second
    def shape_loss(self,predicted,ids,A,context):
        baseline=forward(context,A,self.gr_calibration);scale=np.asarray(SCALES['log']);res=(baseline-self.logs)/scale
        if predicted.shape[1]==1 and len(ids)==len(context) and np.array_equal(ids,np.arange(len(context))) and np.allclose(predicted[:,0],baseline,rtol=0,atol=1e-12):
            return np.mean([huber(D@res).mean(-1) for D in self.ops],axis=0)[:,None]
        change=(predicted-baseline[ids,None])/scale;loss=np.zeros(predicted.shape[:2]);lookup=np.full(len(context),-1,int);lookup[ids]=np.arange(len(ids))
        for D in self.ops:
            coo=D.tocoo();take=lookup[coo.col]>=0;rows=coo.row[take];cols=lookup[coo.col[take]];values=coo.data[take]
            denom=np.asarray(abs(D).sum(axis=1)).ravel();weight=abs(values)/np.maximum(denom[rows],1e-12)
            e=(D@res)[rows,None]+values[:,None,None]*change[cols]
            np.add.at(loss,cols,weight[:,None]*huber(e).mean(-1)/len(self.ops))
        return loss
    def evaluate(self,p,ids,A,context):
        self.bind_A(A);pred=forward(p,A,self.gr_calibration);res=(pred-self.logs[ids,None])/self.scale
        first,second,nulltv=self.direction_terms(p,ids,context);smooth=first+second+nulltv
        reg=self.cfg['profile_lp_tv_weight']*first+self.cfg['profile_lp_curvature_weight']*second+self.cfg['null_tv_weight']*nulltv
        delta=self.delta_loss(pred,ids,A,context) if self.cfg['lambda_delta'] else 0.
        shape=self.shape_loss(pred,ids,A,context) if self.cfg['lambda_shape'] else 0.
        reg+=self.cfg['lambda_delta']*delta+self.cfg['lambda_shape']*shape
        mn=self.mn_loss(pred,ids) if self.cfg['lambda_MN'] else 0.
        F=np.stack([huber(res[...,0])+reg,huber(res[...,1:]@self.transform['W']).mean(-1)+self.cfg['lambda_MN']*mn+reg],axis=-1)
        self.evaluations+=p.shape[0]*p.shape[1]
        return F,np.maximum(smooth-self.cfg['smooth_cap'],0.),smooth,pred

def objective_terms(v,obj,A,state):
    obj.bind_A(A);ids=np.arange(len(v));pred=forward(v,A,obj.gr_calibration);res=(pred-obj.logs)/np.array(SCALES['log'])
    tv,curv,ntv=obj.direction_terms(v[:,None],ids,v)
    out=dict(J_GR=float(huber(res[:,0]).mean()),J_other=float(huber(res[:,1:]@obj.transform['W']).mean()),
             R_obs_TV=float(cfg_value(obj,'profile_lp_tv_weight')*tv.mean()),R_obs_curvature=float(cfg_value(obj,'profile_lp_curvature_weight')*curv.mean()),
             R_null_TV=float(cfg_value(obj,'null_tv_weight')*ntv.mean()),R_null_curvature=float(cfg_value(obj,'profile_weak_mode_weight')*weak_mode_loss(v,obj.depth,state)),
             J_delta=float(obj.delta_loss(pred[:,None],ids,A,v).mean()),J_MN=float(obj.mn_loss(pred,ids).mean()),J_shape=float(obj.shape_loss(pred[:,None],ids,A,v).mean()))
    for k,ch in enumerate(CHANNELS):out[ch+'_MAE']=float(abs(pred[:,k]-obj.logs[:,k]).mean())
    return out

def cfg_value(obj,key):return obj.cfg[key]

def config68(model,method):
    cfg=config_for(model,'C1');cfg.update(NEW_DEFAULTS)
    cfg['lambda_smooth_legacy_unused']=cfg.pop('lambda_smooth',.3)
    cfg.update(guided_enabled=method=='S68_G',lambda_shape=.1 if method=='S68_G' else 0.)
    return cfg

MORE_CONSTRAINT = False
HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=1729)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--more-constraint", action="store_true", default=MORE_CONSTRAINT)
    args=parser.parse_args()
    data=HERE/"data"
    frame = pd.read_csv(data / "logs.csv", float_precision="round_trip")
    depth = frame["depth_m"].to_numpy()
    with np.load(data / "prior", allow_pickle=False) as prior:
        if not np.array_equal(depth, prior["depth_m"]):
            raise ValueError("Prior and log depths must match exactly.")
        reference = prior["b_prime_pct"]
    if reference.shape != (len(depth), 3) or not np.isfinite(reference).all():
        raise ValueError("Expected three finite mineral prior percentages per depth.")
    logs = frame[CHANNELS].to_numpy()
    transform = json.loads((data / "log_transform.json").read_text())
    transform["W"] = np.asarray(transform["W"])
    transform["MN_scale"] = np.asarray(transform["MN_scale"])
    cfg = config68({"cfg": {}}, "S68_G")
    a = (A_LO + A_HI) / 2
    a[:, 5] = cfg["fluid_response"]
    cal = (1., 0.)
    base = solve(depth, logs, a, args.seed, config=cfg, transform=transform)["V"]
    v, _ = profile_level_search(base, depth, logs, a, cal, transform, cfg, args.seed)
    pure = 100 * v[:, :3] / v[:, :4].sum(1)[:, None]
    if args.more_constraint:
        spec = importlib.util.spec_from_file_location("more_constraint", HERE / "more constraint.py")
        plugin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)
        end = plugin.apply(depth, logs, reference, pure, v, a, cal, data)
    else:
        inputs = (depth, logs, reference, pure, v, a, cal)
        try:
            q,v=correct(*inputs)
        except RuntimeError as exc:
            if "infeasible" not in str(exc).lower():
                raise
            q,v=correct(*inputs,repair=True)
        end=local_transition_correction(depth,logs,reference,q,100-q.sum(1),v,v[:,:4].sum(1),a,cal)
    vol=end["v_new"]
    assert np.isfinite(vol).all() and np.max(abs(vol.sum(1)-1))<1e-7
    assert np.all(vol>=LB-1e-7) and np.all(vol<=UB+1e-7)
    values=np.column_stack([depth,vol,end["q_new"],end["pred_new"]])
    columns=["depth_m","fel_bulk","cal_bulk","clay_bulk","other_bulk","organic_bulk","pore_bulk",
             "fel_solid_pct","cal_solid_pct","clay_solid_pct","GR_pred","AC_pred","DEN_pred","CNL_pred"]
    args.out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(values,columns=columns).to_csv(args.out/"profile.csv",index=False)
    print("Saved",len(depth),"depths to",args.out)
if __name__=="__main__":
    main()
