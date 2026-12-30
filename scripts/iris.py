import bpy as b, sys, math as m, random
from pathlib import Path
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:]
out=Path(args[0]).resolve()
out.mkdir(parents=True,exist_ok=False)
b.ops.wm.read_factory_settings(use_empty=True)
s=b.context.scene
s.render.engine='CYCLES'
s.cycles.samples=1
s.cycles.use_denoising=False
s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage=640,360,100
s.render.fps=24
s.frame_end=96
s.world=b.data.worlds.new('Abyss')
s.world.color=(.002,.012,.035)
s.view_settings.view_transform='Standard'
def mat(name,c):
 a=b.data.materials.new(name);a.use_nodes=True
 n=a.node_tree.nodes;link=a.node_tree.links.new
 f=n.new('ShaderNodeLayerWeight');r=n.new('ShaderNodeValToRGB')
 r.color_ramp.elements[0].color=(*[v*.12 for v in c],1)
 r.color_ramp.elements[1].color=(*c,1)
 e=n.new('ShaderNodeEmission')
 link(f.outputs['Facing'],r.inputs[0]);link(r.outputs[0],e.inputs[0]);link(e.outputs[0],n.get('Material Output').inputs[0])
 return a
blue=mat('Shell',(.05,.64,.86));gold=mat('Brass',(1,.53,.12));pink=mat('Jelly',(1,.21,.5));light=mat('Pearls',(.28,1,1))
def finish(a,parent=None):
 o=b.context.object;o.data.materials.append(a);o.parent=parent;return o
def ball(p,size,a,parent=None):
 b.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,location=p)
 o=finish(a,parent);o.scale=size;b.ops.object.shade_smooth();return o
def line(points,w,a,parent=None):
 c=b.data.curves.new('Filament','CURVE');c.dimensions='3D';c.bevel_depth=w;c.bevel_resolution=2
 u=c.splines.new('POLY');u.points.add(len(points)-1)
 for p,x in zip(u.points,points):p.co=(*x,1)
 o=b.data.objects.new('Filament',c);s.collection.objects.link(o);o.parent=parent;c.materials.append(a)
for z in (0,-.3,-1.6,-3):
 b.ops.mesh.primitive_torus_add(major_radius=3.15,minor_radius=.10,location=(0,0,z))
 finish(gold if z==0 else blue)
for i in range(12):
 t=m.tau*i/12
 b.ops.object.empty_add(location=(3*m.cos(t),3*m.sin(t),0),rotation=(0,0,t))
 base=b.context.object
 b.ops.object.empty_add();o=b.context.object;o.parent=base
 vs=[(-3,0,1.45),(0,-.805,0),(0,.805,0)]
 mesh=b.data.meshes.new('Valve');mesh.from_pydata(vs,[],[(0,1,2)])
 obj=b.data.objects.new('Valve',mesh);s.collection.objects.link(obj);obj.parent=o;mesh.materials.append(blue)
 obj.modifiers.new('Depth','SOLIDIFY').thickness=.07
 line(vs+[vs[0]],.026,gold,o)
 for j in range(1,6):
  x=j/6;ball((-3*x,0,1.45*x-.04),(.07,)*3,light,o)
 for f,y in [(12+i%3*2,0),(46+i%3*2,1.25)]:
  o.rotation_euler.y=y;o.keyframe_insert('rotation_euler',frame=f)
 line([(0,0,-3),(0,0,0)],.052,light,base)
def jelly(p,k):
 b.ops.object.empty_add(location=p);o=b.context.object;o.scale=(k,)*3
 ball((0,0,0),(1,1,.58),pink,o)
 for i in range(18):
  a=m.tau*i/18
  ball((.86*m.cos(a),.86*m.sin(a),-.24),(.15,.15,.14),gold,o)
  line([((.63+.11*m.sin(j*.42+i))*m.cos(a+j*.035),(.63+.11*m.sin(j*.42+i))*m.sin(a+j*.035),-.3-j*(.065+.016*m.cos(i))) for j in range(34)],.017,pink if i%2 else light,o)
 o.keyframe_insert('location',frame=1);o.location.z+=.8;o.keyframe_insert('location',frame=96)
jelly((0,0,7),1.25)
for i in range(8):jelly((4*m.cos(i*.785),4*m.sin(i*.785),8+i%3),.55)
random.seed(4)
for i in range(155):
 t=random.random()*m.tau;r=random.uniform(2,10)
 ball((r*m.cos(t),r*m.sin(t),random.uniform(1,13)),(.023,)*3,light)
b.ops.object.camera_add();cam=b.context.object;s.camera=cam;cam.data.lens=21
for f in range(1,97):
 u=(f-1)/95
 cam.location=(0,-.1-3.3*u**4,-5.4+9.9*u)
 cam.rotation_euler=(Vector((0,0,7.2))-cam.location).to_track_quat('-Z','Y').to_euler()
 cam.keyframe_insert('location',frame=f);cam.keyframe_insert('rotation_euler',frame=f)
s.frame_set(1);s.render.filepath=str(out/'f')
b.ops.wm.save_as_mainfile(filepath=str(out/'iris.blend'))
if '--render' in args:b.ops.render.render(animation=True)
