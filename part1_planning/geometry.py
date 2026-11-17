"""Closed-set geometry in the world's horizontal (X, Z) plane."""
import math
import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-10


def points_in_polygon(points, polygon):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    vertices = np.asarray(polygon, dtype=float)
    inside = np.zeros(len(points), dtype=bool)
    boundary = np.zeros(len(points), dtype=bool)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        delta = b-a
        rel = points-a
        if float(delta @ delta)<=EPS**2:
            boundary |= np.linalg.norm(rel,axis=1)<=EPS
            continue
        cross = delta[0]*rel[:,1]-delta[1]*rel[:,0]
        dot = rel @ delta
        boundary |= ((np.abs(cross) <= EPS*max(1.,np.linalg.norm(delta)))
                     & (dot >= -EPS) & (dot <= delta @ delta+EPS))
        crosses = (a[1] > points[:,1]) != (b[1] > points[:,1])
        if abs(delta[1]) > EPS:
            x = a[0]+(points[:,1]-a[1])*delta[0]/delta[1]
            inside ^= crosses & (points[:,0] < x)
    return inside | boundary


def point_in_polygon(point, polygon):
    return bool(points_in_polygon([point],polygon)[0])


def _cross(a,b):
    return float(a[0]*b[1]-a[1]*b[0])


def _segments_intersect(a,b,c,d):
    ab,cd=b-a,d-c
    denominator=_cross(ab,cd)
    offset=c-a
    if abs(denominator)>EPS:
        t,u=_cross(offset,cd)/denominator,_cross(offset,ab)/denominator
        return -EPS<=t<=1+EPS and -EPS<=u<=1+EPS
    if abs(_cross(offset,ab))>EPS:
        return False
    length2=float(ab @ ab)
    if length2<=EPS**2:
        v=a-c
        return abs(_cross(v,cd))<=EPS and v @ (a-d)<=EPS
    lo,hi=sorted((float((c-a) @ ab/length2),float((d-a) @ ab/length2)))
    return max(lo,0.)<=min(hi,1.)+EPS


def segment_polygon_intersection(start,end,polygon):
    a,b=np.asarray(start,dtype=float),np.asarray(end,dtype=float)
    if point_in_polygon(a,polygon) or point_in_polygon(b,polygon):
        return True
    v=np.asarray(polygon,dtype=float)
    return any(_segments_intersect(a,b,c,d) for c,d in zip(v,np.roll(v,-1,axis=0)))


def personal_space_values(points,person):
    phi=math.radians(person.phi)
    offset=np.asarray(points,dtype=float)-np.asarray(person.position)
    alpha=offset @ np.array([math.cos(phi),math.sin(phi)])
    beta=offset @ np.array([-math.sin(phi),math.cos(phi)])
    reach=np.where(alpha>=0.,person.f,person.b)
    return (alpha/reach)**2+(beta/person.s)**2


def segment_personal_space_intersection(start,end,person):
    """Minimize each half-ellipse quadratic on its part of the segment."""
    phi=math.radians(person.phi)
    basis=np.array([[math.cos(phi),-math.sin(phi)],[math.sin(phi),math.cos(phi)]])
    a=(np.asarray(start,dtype=float)-person.position) @ basis
    delta=(np.asarray(end,dtype=float)-start) @ basis
    cuts=[0.,1.]
    if abs(delta[0])>EPS:
        crossing=-a[0]/delta[0]
        if 0.<crossing<1.:
            cuts.insert(1,float(crossing))
    for low,high in zip(cuts,cuts[1:]):
        forward=a[0]+(low+high)*.5*delta[0]
        scale=np.array([person.f if forward>=0. else person.b,person.s])
        p,v=a/scale,delta/scale
        vv=float(v @ v)
        t=low if vv<=EPS**2 else float(np.clip(-p @ v/vv,low,high))
        value=p+t*v
        if value @ value<=1.+EPS:
            return True
    return False


class ObstacleMap:
    """Exact segment distance to the union of closed occupied pixel squares."""
    def __init__(self,x_img,z_img,projection):
        self.projection=projection
        pixels=np.unique(np.column_stack((x_img,z_img)),axis=0)
        self.lower=np.asarray(projection.origin)+pixels*projection.resolution
        self.centres=self.lower+projection.resolution*.5
        if not len(self.centres):
            raise ValueError('The planning map contains no obstacles.')
        self.tree=cKDTree(self.centres)

    def clearance(self,start,end):
        a,b=np.asarray(start,dtype=float),np.asarray(end,dtype=float)
        delta=b-a
        length2=float(delta @ delta)
        midpoint=(a+b)*.5
        upper=float(self.tree.query(midpoint)[0])
        radius=math.sqrt(length2)*.5+upper+self.projection.resolution
        ids=self.tree.query_ball_point(midpoint,radius+EPS)
        lower=self.lower[ids]
        higher=lower+self.projection.resolution
        entry,leave=np.zeros(len(lower)),np.ones(len(lower))
        possible=np.ones(len(lower),dtype=bool)
        for axis in range(2):
            if abs(delta[axis])<=EPS:
                possible &= (a[axis]>=lower[:,axis]-EPS)&(a[axis]<=higher[:,axis]+EPS)
            else:
                t1=(lower[:,axis]-a[axis])/delta[axis]
                t2=(higher[:,axis]-a[axis])/delta[axis]
                entry=np.maximum(entry,np.minimum(t1,t2))
                leave=np.minimum(leave,np.maximum(t1,t2))
        if np.any(possible & (entry<=leave+EPS)):
            return 0.
        best=float('inf')
        for point in (a,b):
            offset=np.maximum(np.maximum(lower-point,point-higher),0.)
            best=min(best,float(np.min(np.sum(offset**2,axis=1))))
        if length2>EPS**2:
            corners=np.stack((lower,higher,np.column_stack((lower[:,0],higher[:,1])),
                              np.column_stack((higher[:,0],lower[:,1]))),axis=1)
            rel=corners-a
            t=np.clip(np.sum(rel*delta,axis=2)/length2,0.,1.)
            residual=rel-t[...,None]*delta
            best=min(best,float(np.min(np.sum(residual**2,axis=2))))
        return math.sqrt(max(0.,best))
