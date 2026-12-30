"""Online view selection over the frozen regional model. No pixels or identifiers."""
import numpy as np
import model28 as v

LIMIT=64

def informative(h,frame,prior):
    """The current frame must add evidence in at least one area after warm-up."""
    if len(prior)<4:return True
    prior=np.asarray(prior)
    for r in np.flatnonzero(frame[:,0]):
        rows=prior[prior[:,r,0]>0,r]
        if not len(rows) or frame[r,0]>=rows[:,0].max()+.08:return True
        g=v.m.G+1
        dist=np.sqrt(np.mean(((rows[:,1:g]-frame[r,1:g])/h['std'][r])**2,axis=1))
        x,y=rows[:,g:],frame[r,g:]
        cos=(x @ y)/np.maximum(1e-12,np.linalg.norm(x,axis=1)*np.linalg.norm(y))
        if not np.any((dist<=.60)&(cos>=.94)):return True
    return False

class Sampler:
    def __init__(self,h,coef,diverse=True):
        self.h,self.coef,self.diverse=h,coef,diverse
        self.views=[]
        self.clips=[]
        self.count=0
        self.current=None
        self.pause=False
        self.recent=[]
        self.checks=self.idle=0

    def score(self,indices):
        return v.decide(self.h,self.coef,[self.views[i] for i in indices],
                        [self.clips[i] for i in indices])

    def gap(self,indices):
        if len(indices)<4:return None
        mid=len(indices)//2
        a,b=self.score(indices[:mid]),self.score(indices[mid:])
        if all(x['used']>=2 and 'pct' in x for x in (a,b)):
            return round(abs(a['pct']-b['pct']),2)
        return None

    def push(self,frame,clip=0,video=True,ignored=None):
        """Pause is advisory. A subsequent push explicitly resumes the same post."""
        if self.count>=LIMIT or type(clip) is not int or not 0<=clip<LIMIT:
            raise ValueError('Session limit or invalid source')
        if self.current!=clip or self.pause:
            self.pause=False
            self.current=clip
            self.recent.clear()
            self.checks=self.idle=0
        self.count+=1
        self.checks+=1
        indices=[i for i,c in enumerate(self.clips) if c==clip]
        added=False
        if frame is not None:
            q=v.m.quality(self.h,[frame])[0]
            frame=np.where(q[:,None]>0,frame,0.)
            if not q.any():ignored='no_regions'
            elif self.diverse and not informative(self.h,frame,[self.views[i] for i in indices]):
                ignored='similar'
            else:
                _,used=v.pool(self.h,[*self.views,frame],[*self.clips,clip])
                if len(self.views) in used:
                    indices.append(len(self.views))
                    self.views.append(frame)
                    self.clips.append(clip)
                    added=True
                else:ignored='similar'
        else:ignored=ignored or 'no_regions'
        self.idle=0 if added else self.idle+1
        all_ix=range(len(self.views))
        out=self.score(all_ix)
        out.update(sampling='continue',clipChecks=self.checks)
        if out.get('model'):out['model']='v29'
        if not added:out['ignored']=ignored
        if video and 'pct' in out:
            gap=self.gap(all_ix)
            if gap is not None:
                out.update(halfGap=gap,halfCheck='unstable' if gap>4 else 'checked')
            elif len(self.views)>=4:out['halfCheck']='unsupported'
            if added:
                self.recent.append((out['pct'],tuple(out['areas'])))
                self.recent=self.recent[-4:]
                if len(self.recent)==4:
                    span=round(float(np.ptp([p for p,_ in self.recent])),2)
                    out['recentSpan']=span
                    if (self.checks>=8 and span<=.6 and gap is not None and gap<=1.5
                            and len({areas for _,areas in self.recent})==1 and len(indices)>=6):
                        single=len(indices)==len(self.views)
                        local_gap=gap if single else self.gap(indices)
                        if local_gap is not None and local_gap<=1.5 and (out if single else self.score(indices))['used']>=6:
                            out['sampling']='stable'
        else:self.recent.clear()
        if video and self.idle>=12:out['sampling']='idle'
        if self.count==LIMIT:out['sampling']='limit'
        self.pause=out['sampling']!='continue'
        return out
