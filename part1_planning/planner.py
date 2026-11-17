"""Scan-derived goal selection and an RRT whose decisions are made by SHACL."""
import json
import math
import time
from pathlib import Path
import numpy as np
import pyshacl
from rdflib import Graph, Literal, Namespace, RDF, XSD
from scipy import ndimage
from scipy.spatial import cKDTree
import paths
from scene import PROJECTION, load_map, load_scan, semantic_color, pixel_to_world, world_to_pixel
from part1_planning.geometry import (ObstacleMap, point_in_polygon, points_in_polygon,
    personal_space_values, segment_polygon_intersection, segment_personal_space_intersection)

HW2=Namespace('http://taica.course/hw2/ontology#')
SH=Namespace('http://www.w3.org/ns/shacl#')


class GoalSelectionError(ValueError):
    pass


def double(value):
    return Literal(float(value),datatype=XSD.double)


class PlanningMap:
    def __init__(self,filename,clearance):
        self.clearance_threshold=float(clearance)
        self.x,self.z,self.colors=load_map(filename)
        self.obstacles=ObstacleMap(self.x,self.z,PROJECTION)
        self.occupied=np.zeros((PROJECTION.size,PROJECTION.size),bool)
        self.occupied[self.z,self.x]=True
        distance=ndimage.distance_transform_edt(~self.occupied)*PROJECTION.resolution
        self.free=distance>=clearance+PROJECTION.resolution/math.sqrt(2.)
        zz,xx=np.indices(self.free.shape)
        wx,wz=pixel_to_world(xx.ravel()+.5,zz.ravel()+.5)
        self.grid_world=np.column_stack((wx,wz))
        coords,colors=load_scan()
        support=coords[np.all(colors==semantic_color('floor'),axis=1)][:,[0,2]]
        # Unknown exterior is not assumed to be empty through gaps in the scan.
        supported=cKDTree(support).query(self.grid_world)[0].reshape(self.free.shape)
        self.free &= supported<=.50

    def choose_goal(self,case):
        wanted=np.all(self.colors==semantic_color(case.goal_object),axis=1)
        mask=np.zeros_like(self.occupied)
        mask[self.z[wanted],self.x[wanted]]=True
        if not mask.any():
            raise GoalSelectionError('The filtered map has no '+case.goal_object)
        components,_=ndimage.label(ndimage.binary_dilation(mask,iterations=1),np.ones((3,3)))
        sizes=np.bincount(components[mask]);sizes[0]=0
        ids=np.flatnonzero(sizes>=max(4,int(sizes.max()*.1)))
        ids=sorted(ids,key=lambda k:sizes[k],reverse=True)[:5]
        semantic=mask & np.isin(components,ids)
        z,x=np.where(semantic);wx,wz=pixel_to_world(x+.5,z+.5)
        objects=np.column_stack((wx,wz))
        target_distance=cKDTree(objects).query(self.grid_world)[0]
        personal_free=np.ones(len(self.grid_world),dtype=bool)
        for person in case.people:
            personal_free &= personal_space_values(self.grid_world,person)>1.+1e-8
        candidates=np.flatnonzero(self.free.ravel() & personal_free
                                 & (target_distance>=.25) & (target_distance<=.70))
        if not len(candidates):
            raise GoalSelectionError('No free approach point near '+case.goal_object)
        score=np.linalg.norm(self.grid_world[candidates]-case.start_world,axis=1)
        score+=.7*np.abs(target_distance[candidates]-.5)
        candidates=candidates[np.argsort(score,kind='stable')]
        zone_masks=[points_in_polygon(self.grid_world,z.polygon).reshape(self.free.shape)
                    for z in case.restricted_zones]
        root_x,root_z=world_to_pixel(*case.start_world)
        reachability={}
        for index in candidates:
            goal=self.grid_world[index]
            allowed=tuple(point_in_polygon(goal,z.polygon)for z in case.restricted_zones)
            if allowed not in reachability:
                free=self.free & personal_free.reshape(self.free.shape)
                for keep,zone_mask in zip(allowed,zone_masks):
                    if not keep:
                        free &= ~zone_mask
                labels,_=ndimage.label(free,np.ones((3,3)))
                component=labels[root_z,root_x]
                reachability[allowed]=(labels==component) if component else np.zeros_like(free)
            reachable=reachability[allowed]
            gz,gx=divmod(int(index),PROJECTION.size)
            if reachable[gz,gx]:
                return goal.copy(),allowed,self.grid_world[reachable.ravel()],{
                    'semantic_component_count':len(ids),
                    'goal_scan_distance_m':float(target_distance[index]),
                    'sampling_cells':int(reachable.sum()),'goal_grid_reachable':True}
        # Preserve a real, free semantic approach even if the conservative grid
        # proves it disconnected. Record the failed preflight rather than inventing
        # a route or stopping the remaining independent cases.
        index=int(candidates[0]);goal=self.grid_world[index]
        allowed=tuple(point_in_polygon(goal,z.polygon)for z in case.restricted_zones)
        reachable=reachability[allowed]
        return goal.copy(),allowed,self.grid_world[reachable.ravel()],{
            'semantic_component_count':len(ids),'goal_scan_distance_m':float(target_distance[index]),
            'sampling_cells':int(reachable.sum()),'goal_grid_reachable':False}


class Recorder:
    def __init__(self,case,goal,allowed,rules):
        self.graph=Graph()
        self.check_graph=Graph()
        self.graph.bind('hw2',HW2)
        self.check_graph.bind('hw2',HW2)
        self.rules=rules
        self.run=HW2['run_'+case.id]
        self.root=HW2['node_'+case.id+'_0']
        self.goal=HW2['node_'+case.id+'_1']
        self.case=case;self.next_node=2;self.edge_count=0;self.validation_s=0.
        self.graph.add((self.run,RDF.type,HW2.PlanningRun))
        self.graph.add((self.run,HW2.goalObject,Literal(case.goal_object,datatype=XSD.string)))
        self.graph.add((self.run,HW2.hasRootNode,self.root))
        self.graph.add((self.run,HW2.hasGoalNode,self.goal))
        self.node(self.root,case.start_world);self.node(self.goal,goal)
        for zone,contains in zip(case.restricted_zones,allowed):
            for g in (self.graph,self.check_graph):
                g.add((HW2[zone.id],RDF.type,HW2.RestrictedZone))
                g.add((HW2[zone.id],HW2.containsGoal,Literal(bool(contains),datatype=XSD.boolean)))
        for person in case.people:
            for g in (self.graph,self.check_graph):
                g.add((HW2[person.id],RDF.type,HW2.PersonalSpace))

    def node(self,iri,position):
        self.graph.add((iri,RDF.type,HW2.Node))
        self.graph.add((iri,HW2.worldX,double(position[0])))
        self.graph.add((iri,HW2.worldZ,double(position[1])))

    def candidate(self,start_id,end,goal,clearance,zones,people):
        end_id=self.goal if np.linalg.norm(end-goal)<1e-9 else HW2['node_'+self.case.id+'_'+str(self.next_node)]
        if end_id!=self.goal:
            self.next_node+=1;self.node(end_id,end)
        self.edge_count+=1
        edge=HW2['edge_'+self.case.id+'_'+str(self.edge_count)]
        triples=[(edge,RDF.type,HW2.Edge),(edge,HW2.hasStartNode,start_id),
                 (edge,HW2.hasEndNode,end_id),(edge,HW2.obstacleClearance,double(clearance))]
        triples += [(edge,HW2.entersRestrictedZone,HW2[z])for z in zones]
        triples += [(edge,HW2.entersPersonalSpace,HW2[p])for p in people]
        for triple in triples:self.graph.add(triple);self.check_graph.add(triple)
        began=time.perf_counter()
        conforms,_,_=pyshacl.validate(self.check_graph,shacl_graph=self.rules,
                                    inference='none',abort_on_first=False)
        self.validation_s+=time.perf_counter()-began
        self.check_graph.remove((edge,None,None))
        if conforms:self.graph.add((edge,RDF.type,HW2.RRTTreeEdge))
        return bool(conforms),end_id,edge


def plan(case,planning_map,rng,output,rules,step_size=.35,goal_bias=.20,max_iterations=10000,seed=0):
    began=time.perf_counter()
    goal,allowed,sampling,goal_info=planning_map.choose_goal(case)
    recorder=Recorder(case,goal,allowed,rules)
    coordinates=np.empty((max_iterations+1,2),dtype=float);coordinates[0]=case.start_world
    node_ids,parents,edges=[recorder.root],[-1],[None]
    found=None
    iteration=-1
    budget=max_iterations if goal_info['goal_grid_reachable'] else 0
    for iteration in range(budget):
        sample=goal if rng.random()<goal_bias else sampling[rng.randrange(len(sampling))]
        count=len(node_ids)
        nearest=int(np.argmin(np.sum((coordinates[:count]-sample)**2,axis=1)))
        start=coordinates[nearest];delta=sample-start;length=float(np.linalg.norm(delta))
        if length<1e-7:continue
        end=start+delta*min(1.,step_size/length)
        is_goal=np.linalg.norm(end-goal)<1e-9
        if not is_goal and np.min(np.linalg.norm(coordinates[:count]-end,axis=1))<.015:continue
        clearance=planning_map.obstacles.clearance(start,end)
        zones=[z.id for z in case.restricted_zones if segment_polygon_intersection(start,end,z.polygon)]
        people=[p.id for p in case.people if segment_personal_space_intersection(start,end,p)]
        accepted,end_id,edge=recorder.candidate(node_ids[nearest],end,goal,clearance,zones,people)
        if not accepted:continue
        coordinates[count]=end;node_ids.append(end_id);parents.append(nearest);edges.append(edge)
        if end_id==recorder.goal:found=count;break
    path=[];cursor=found
    while cursor is not None and cursor>0:
        recorder.graph.add((edges[cursor],RDF.type,HW2.PathEdge));path.append(cursor);cursor=parents[cursor]
    path=[0]+list(reversed(path)) if found is not None else []
    temporary=Path(str(output)+'.tmp')
    # N-Triples is a Turtle subset and preserves binary64 literal precision.
    recorder.graph.serialize(destination=str(temporary),format='nt',encoding='utf-8')
    temporary.replace(output)
    route=coordinates[path] if path else np.empty((0,2))
    stats={'case':case.id,'goal_object':case.goal_object,'success':found is not None,
           'start_world':list(case.start_world),'goal_world':goal.tolist(),'iterations':iteration+1,
           'candidate_edges':recorder.edge_count,'tree_edges':len(node_ids)-1,
           'rejected_edges':recorder.edge_count-len(node_ids)+1,'path_edges':max(0,len(path)-1),
           'path_length_m':float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum()),
           'step_size_m':step_size,'goal_bias':goal_bias,'seed':seed,
           'clearance_threshold_m':planning_map.clearance_threshold,
           'planning_time_s':time.perf_counter()-began,
           'shacl_validation_s':recorder.validation_s,**goal_info}
    if found is None:
        stats['failure_reason']=('No connected free approach in the planning grid'
                                 if not goal_info['goal_grid_reachable'] else 'RRT iteration limit reached')
    Path(output).with_name('planning_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    return stats


def record_goal_failure(case,output,reason):
    """Keep the actual root and case inventory without inventing a goal/path."""
    graph=Graph();graph.bind('hw2',HW2)
    run=HW2['run_'+case.id];root=HW2['node_'+case.id+'_0']
    for triple in [(run,RDF.type,HW2.PlanningRun),
                   (run,HW2.goalObject,Literal(case.goal_object,datatype=XSD.string)),
                   (run,HW2.hasRootNode,root),(root,RDF.type,HW2.Node),
                   (root,HW2.worldX,double(case.start_world[0])),
                   (root,HW2.worldZ,double(case.start_world[1]))]:
        graph.add(triple)
    for zone in case.restricted_zones:
        graph.add((HW2[zone.id],RDF.type,HW2.RestrictedZone))
        graph.add((HW2[zone.id],HW2.containsGoal,Literal(False,datatype=XSD.boolean)))
    for person in case.people:
        graph.add((HW2[person.id],RDF.type,HW2.PersonalSpace))
    temporary=Path(str(output)+'.tmp')
    graph.serialize(destination=str(temporary),format='nt',encoding='utf-8');temporary.replace(output)
    stats={'case':case.id,'goal_object':case.goal_object,'success':False,
           'candidate_edges':0,'tree_edges':0,'path_edges':0,'path_length_m':0.,
           'planning_time_s':0.,'failure_reason':str(reason),'goal_selected':False}
    Path(output).with_name('planning_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    return stats


def load_rules(filename=paths.ONTOLOGY_RULES):
    rules=Graph().parse(filename,format='turtle')
    properties=list(rules.objects(HW2.FeasibleEdgeShape,SH.property))
    bound=next(rules.value(p,SH.minInclusive)for p in properties
               if rules.value(p,SH.path)==HW2.obstacleClearance)
    return rules,float(bound)
