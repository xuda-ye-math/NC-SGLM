"""Exact posterior, original CC integrators and fixed observables.

The final reference-only functions may use a fixed MAP-Hessian Stein operator.
batch_step never uses any reference-only quantity or control variate.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from scipy.fft import dctn,idctn
from scipy.special import erfcx

def dct2(x): return dctn(x,type=2,norm='ortho',axes=(-2,-1))
def idct2(x): return idctn(x,type=2,norm='ortho',axes=(-2,-1))
def load_model(path='results/model.npz'):
    with np.load(path) as f: m={k:f[k] for k in f.files}
    if 'e' in m and 'delta' in m:m['rho_e_sum']=rho(m['e'],m['delta']).sum()
    return m
def rho(r,delta): return r*r/(np.sqrt(1+(r/delta)**2)+1)

def full_ug(m,z):
    prediction=idct2(m['K']*z)
    r=m['e']-np.expand_dims(prediction,-4)
    val=.5*np.sum(z*z*m['nu'],axis=(-3,-2,-1))+np.sum(z*m['q'],axis=(-3,-2,-1))
    denominator=np.sqrt(1+(r/m['delta'])**2)
    val+=np.sum(r*r/(denominator+1),axis=(-4,-3,-2,-1))-m['rho_e_sum']
    force=np.sum(r/denominator,axis=-4)
    grad=m['nu']*z+m['q']-m['K']*dct2(force)
    return val,grad

def probe_values(m,z,dx=None):
    if dx is None: dx=idct2(m['t']*z).reshape(z.shape[:-3]+(-1,))
    local=dx[...,m['probe_axes']]/m['preconditioner_sd'].ravel()[m['probe_axes']]
    global_=z.reshape(z.shape[:-3]+(-1,))[...,m['mode_axes']]
    return np.concatenate([local,global_],axis=-1)

def stats(m,z):
    dx=idct2(m['t']*z).reshape(z.shape[:-3]+(-1,))
    u=probe_values(m,z,dx)
    return np.concatenate([dx,dx*dx,np.cos(u),np.exp(-u*u/2)],axis=-1)

def stein_h(u):
    """Gaussian Stein solutions h'-u*h=f-E_N(0,1)f, stable in both tails."""
    v=np.abs(u)
    hc=np.sqrt(np.pi/2)*(np.exp(-.5)*erfcx(v/np.sqrt(2))-
         np.real(np.exp(1j*v)*erfcx((v-1j)/np.sqrt(2))))
    hb=np.sqrt(np.pi)/2*(erfcx(v/np.sqrt(2))-np.exp(-v*v/2)*erfcx(v))
    return np.sign(u)*hc,np.sign(u)*hb

def reference_stats(m,z,g):
    """Raw and unbiased Stein-adjusted integrands, for reference work only.

    E[Tg]=0 and E[dx_j (Tg)_j]=diag(T T^T)_j.
    For each normalized linear probe u=a^T z, ||a||=1:
    E[h'(u)-(a^T g)h(u)]=0. All coefficients are frozen model quantities.
    These identities change reference estimators, not the target or CC updates.
    """
    lead=z.shape[:-3];dx=idct2(m['t']*z).reshape(lead+(-1,))
    bg=reference_B(m,g) if 'reference_B_iterations' in m else g
    tg=idct2(m['t']*bg).reshape(lead+(-1,))
    u=probe_values(m,z,dx)
    b=np.concatenate([tg[...,m['probe_axes']]/m['preconditioner_sd'].ravel()[m['probe_axes']],
                      bg.reshape(lead+(-1,))[...,m['mode_axes']]],axis=-1)
    hc,hb=stein_h(u)
    raw=np.concatenate([dx,dx*dx,np.cos(u),np.exp(-u*u/2)],axis=-1)
    c=m.get('reference_TBT_diagonal',m['preconditioner_sd'].ravel()**2)
    beta=c[m['probe_axes']]/m['preconditioner_sd'].ravel()[m['probe_axes']]**2
    # There are no global mode probes in the current photographer target.
    if len(m['mode_axes']):
        assert 'reference_B_iterations' not in m
        beta=np.r_[beta,np.ones(len(m['mode_axes']))]
    cv=np.concatenate([dx-tg,dx*dx-dx*tg+c,
                       (1-beta)*np.cos(u)+beta*np.exp(-.5)+(b-beta*u)*hc,
                       (1-beta)*np.exp(-u*u/2)+beta/np.sqrt(2)+(b-beta*u)*hb],axis=-1)
    return raw,cv

def reference_hessian(m,v):
    """Fixed MAP Hessian in z coordinates; reference estimation only."""
    return m['nu']*v+m['K']*dct2(m['reference_W']*idct2(m['K']*v))

def reference_B(m,g):
    """A fixed symmetric polynomial in the MAP Hessian, never fitted to draws."""
    out=np.zeros_like(g);alpha=m['reference_B_alpha']
    for _ in range(m['reference_B_iterations']):
        out+=alpha*(g-reference_hessian(m,out))
    return out

def prepare_reference_B(m,iterations=20):
    """Freeze the operator and compute every Stein divergence constant exactly.

    B=alpha sum_(k=0)^(iterations-1) (I-alpha H_MAP)^k is fixed/symmetric.
    Every B is an unbiased Stein operator; approximate inversion affects only
    estimator variance. diag(T B T^T) is computed explicitly in small batches.
    """
    m['reference_W']=np.sum((1+(m['e']/m['delta'])**2)**-1.5,axis=0)
    upper=float(np.max(m['nu']+np.max(m['reference_W'])*m['K']**2))
    m['reference_B_alpha']=1/upper;m['reference_B_iterations']=iterations
    d=m['t'].size;shape=m['t'].shape;diagonal=np.empty(d)
    for start in range(0,d,64):
        ix=np.arange(start,min(start+64,d));basis=np.zeros((len(ix),d));basis[np.arange(len(ix)),ix]=1
        a=m['t']*dct2(basis.reshape((len(ix),)+shape));ba=reference_B(m,a)
        diagonal[ix]=np.sum(a*ba,axis=(-3,-2,-1))
    assert diagonal.min()>0
    m['reference_TBT_diagonal']=diagonal
    return dict(type='Fixed 20-term symmetric MAP-Hessian polynomial Stein operator',iterations=iterations,
        alpha=m['reference_B_alpha'],Hessian_eigenvalue_upper_bound=upper,
        divergence='diag(T B T^T), computed explicitly for every physical pixel',
        independence='Uses only frozen target/MAP quantities, no sampler results or fitted coefficients',
        identity='E[B grad U]=0; E[(a^T z)(a^T B grad U)]=a^T B a; generalized scalar Stein identity includes beta=a^T B a')

def batch_step(m,z,chi,idx,h,method):
    """Independent chains; covariance acts on all coordinates jointly."""
    shape=m['t'].shape;d=m['t'].size;n=m['e'].size;R=len(z);P=idx.shape[1];pix=idx%d
    lm=method in ['SGLM','CC-SGLM'];cc=method.startswith('CC-')
    v=idct2(m['K']*z).reshape(R,d)
    vc=idct2(m['K']*chi).reshape(R,d) if lm or cc else None
    vy=np.take_along_axis(v,pix,axis=1);cv=np.take_along_axis(vc,pix,axis=1) if lm or cc else None
    sample=z+np.sqrt(h/2)*chi if lm else z
    r=m['e'].ravel()[idx]-vy;rs=r-np.sqrt(h/2)*cv if lm else r
    def scatter(weights):
        offsets=pix+np.arange(R)[:,None]*d
        return np.bincount(offsets.ravel(),weights=weights.ravel(),minlength=R*d).reshape((R,)+shape)
    psi=rs/np.sqrt(1+(rs/m['delta'])**2)
    grad=m['nu']*sample+m['q']-n/P*m['K']*dct2(scatter(psi))
    noise=chi
    if cc:
        py=r/np.sqrt(1+(r/m['delta'])**2) if lm else psi
        proj=-n*py*cv;proj-=proj.mean(1,keepdims=True)
        noise=chi-h/(4*P*(P-1))*m['K']*dct2(scatter(-n*py*proj))
    return z-h*grad+np.sqrt(2*h)*noise,sample
