//! Nodal magnetic scalar potential on an interface-fitted tetrahedral mesh.
//! Edges cut by the reconstructed material surface share their intersection
//! node between all incident tetrahedra. Normal B is continuous in the weak
//! form. The exterior is an expanding rectilinear air mesh.
use super::*;
use crate::{grid::Grid, linsolve::pcg, sparse::Csr};

struct Element { nodes:[usize;4], gradients:[V;4], volume:f64, cell:usize, solid:bool }

struct Mesh {
    positions:Vec<V>, boundary:Vec<bool>, rows:Vec<Vec<(u32,f64)>>,
    intersections:HashMap<(usize,usize),usize>, parent_volume:f64,
    elements:Vec<Element>, volume:Vec<f64>,
}
impl Mesh {
    fn cut(&mut self,i:usize,j:usize,a:f64,b:f64)->usize {
        let t=a/(a-b);
        if t<0.025 {return i;}
        if t>1.-0.025 {return j;}
        *self.intersections.entry((i.min(j),i.max(j))).or_insert_with(||{
            let k=self.positions.len();
            self.positions.push(add(self.positions[i],mul(sub(self.positions[j],self.positions[i]),t)));
            self.boundary.push(self.boundary[i] && self.boundary[j]);
            self.rows.push(vec![]);
            k
        })
    }
    fn stiffness(&mut self,i:usize,j:usize,x:f64) {
        if self.boundary[i] || self.boundary[j] {return;}
        let row=&mut self.rows[i];
        let j=j as u32;
        if let Some(v)=row.iter_mut().find(|v|v.0==j) {v.1+=x;} else {row.push((j,x));}
    }
    fn tetra(&mut self,ids:[usize;4],cell:Option<usize>,solid:bool,mu:f64) {
        let p=ids.map(|i|self.positions[i]);
        let [a,b,c]=[1,2,3].map(|i|sub(p[i],p[0]));
        let det=dot(a,cross(b,c));
        // Snapped intersections can collapse a simplex into a parent face.
        // Use the parent Jacobian as scale even for a highly stretched grid.
        if det.abs()<=1e-12*self.parent_volume {return;}
        let vol=det.abs()/6.;
        let [u,v,w]=[cross(b,c),cross(c,a),cross(a,b)].map(|g|mul(g,1./det));
        let gradients=[mul(add(u,add(v,w)),-1.),u,v,w];
        for i in 0..4 {for j in 0..4 {self.stiffness(ids[i],ids[j],mu*vol*dot(gradients[i],gradients[j]));}}
        if let Some(e)=cell {
            if solid {self.volume[e]+=vol;}
            self.elements.push(Element {nodes:ids, gradients, volume:vol, cell:e, solid});
        }
    }
    // Clip each face of the parent simplex. A pulling triangulation (fan
    // from the least-numbered vertex on each polygon) gives both neighbours
    // the same diagonal on every shared quadrilateral.
    fn split(&mut self,ids:[usize;4],values:[f64;4],cell:Option<usize>,fill:f64,mu:f64) {
        if values.iter().all(|&v|v>=0.) || values.iter().all(|&v|v<0.) {
            let solid=fill>0. && (fill==1. || values[0]>=0.);
            self.tetra(ids,cell,solid,if solid {mu} else {1.}); return;
        }
        let mut edges=[[0;4];4];
        let mut contour=vec![];
        for i in 0..4 {for j in 0..i {
            if (values[i]>=0.)!=(values[j]>=0.) {
                let k=self.cut(ids[i],ids[j],values[i],values[j]);
                edges[i][j]=k;edges[j][i]=k;
                if !contour.contains(&k) {contour.push(k);}
            }
        }}
        if contour.len()==4 {
            // Opposite crossing edges of the original tetrahedron are
            // opposite vertices of its interface quadrilateral.
            let center=mul(contour.iter().fold([0.;3],|s,&i|add(s,self.positions[i])),0.25);
            let dir=sub(self.positions[contour[0]],center);
            let normal=cross(sub(self.positions[contour[1]],self.positions[contour[0]]),
                             sub(self.positions[contour[2]],self.positions[contour[0]]));
            let ortho=mul(cross(normal,dir),1./norm(normal));
            contour.sort_by(|&i,&j|{
                let phase=|k:usize|{let p=sub(self.positions[k],center);dot(p,ortho).atan2(dot(p,dir))};
                phase(i).total_cmp(&phase(j))
            });
        }
        for positive in [false,true] {
            let mut faces=vec![contour.clone()];
            for corners in [[1,2,3],[0,3,2],[0,1,3],[0,2,1]] {
                let mut polygon=vec![];
                for k in 0..3 {
                    let (i,j)=(corners[k],corners[(k+1)%3]);
                    if (values[i]>=0.)==positive {polygon.push(ids[i]);}
                    if (values[i]>=0.)!=(values[j]>=0.) {polygon.push(edges[i][j]);}
                }
                polygon.dedup();
                if polygon.first()==polygon.last(){polygon.pop();}
                if polygon.len()>=3 {faces.push(polygon);}
            }
            let Some(&apex)=faces.iter().flatten().min() else {continue;};
            let solid=fill>0. && (fill==1. || positive);
            for mut face in faces {
                if face.len()<3 || face.contains(&apex) {continue;}
                let start=face.iter().enumerate().min_by_key(|&(_,i)|i).unwrap().0;
                face.rotate_left(start);
                for j in 2..face.len() {
                    self.tetra([apex,face[0],face[j-1],face[j]],cell,solid,if solid {mu} else {1.});
                }
            }
        }
    }
}

// Positive-inside level of a primitive. A flat cap coincident with the
// meshed material bounds is imposed by the containing grid face. Extending
// its cross-section to that face retains an annulus even one layer thick.
fn level(shape:&crate::geometry::Shape,p:V,bounds:[V;2],eps:f64)->Option<f64> {
    use crate::geometry::Shape;
    let interval=|a:usize,lo:f64,hi:f64|{
        let lower=if lo<=bounds[0][a]+eps {f64::INFINITY} else {p[a]-lo};
        let upper=if hi>=bounds[1][a]-eps {f64::INFINITY} else {hi-p[a]};
        lower.min(upper)
    };
    match shape {
        Shape::Sphere {center,radius}=>Some(radius-norm(sub(p,*center))),
        Shape::Box {min,max}=>Some((0..3).map(|a|interval(a,min[a],max[a])).fold(f64::INFINITY,f64::min)),
        Shape::Cylinder {center,radius,inner_radius,span,axis}=>{
            let a=match axis.as_str() {"x"=>0,"y"=>1,_=>2};
            let r=(p[(a+1)%3]-center[0]).hypot(p[(a+2)%3]-center[1]);
            Some((radius-r).min(if *inner_radius>0. {r-inner_radius} else {f64::INFINITY}).min(interval(a,span[0],span[1])))
        }
        _=>None
    }
}

pub(super) struct Potential {
    vacuum:Csr<f64>, boundary:Vec<bool>,
    elements:Vec<Element>, volume:Vec<f64>, positions:Vec<V>,
}
impl Potential {
    pub(super) fn new(model:&Model,extent:f64,bodies:&[crate::model::Body])->Result<Self> {
        let g=&model.grid;
        let span=(0..3).map(|a|g.max()[a]-g.min()[a]).fold(0.,f64::max);
        let mut offset=[0;3];
        let mut axes:[Vec<f64>;3]=Default::default();
        for a in 0..3 {
            let line=g.axis(a);
            let (first,last)=(line[0],line[line.len()-1]);
            let extension=|mut width:f64| {
                let mut distances=vec![];
                let mut distance=0.;
                while distance<extent*span {distance+=width;distances.push(distance);width*=1.4;}
                distances
            };
            let left=extension(line[1]-first);
            offset[a]=left.len();
            axes[a].extend(left.iter().rev().map(|d|first-d));
            axes[a].extend_from_slice(line);
            axes[a].extend(extension(last-line[line.len()-2]).into_iter().map(|d|last+d));
        }
        let [x,y,z]=axes;
        let grid=Grid::new(x,y,z)?;
        let n=grid.n_nodes();
        let dims=grid.ne();
        let mut low=g.ne();let mut high=[0;3];
        let fill:Vec<_>=(0..g.n_elems()).map(|e| {
            if !model.material(e).is_some_and(|m|m.magnetic.is_some()) {return 0.;}
            let ijk=g.elem_ijk(e);
            for a in 0..3 {low[a]=low[a].min(ijk[a]);high[a]=high[a].max(ijk[a]);}
            model.fill[e] as f64
        }).collect();
        let bounds=[from_fn(|a|g.axis(a)[low[a]]),from_fn(|a|g.axis(a)[high[a]+1])];
        let eps=1e-10*g.min_cell();
        let analytic=!bodies.is_empty() && bodies.iter().all(|b|level(&b.shape,bounds[0],bounds,eps).is_some());
        let mut levels=vec![if analytic {-g.min_cell()} else {-0.5};n];
        for (i,v) in levels.iter_mut().enumerate() {
            let ijk=grid.node_ijk(i);
            if (0..3).any(|a|ijk[a]<offset[a]+low[a] || ijk[a]>offset[a]+high[a]+1) {continue;}
            if analytic {
                let p=grid.node_pos(i);
                let mut d=f64::NEG_INFINITY;
                for b in bodies {
                    let s=level(&b.shape,p,bounds,eps).unwrap();
                    if model.material_id(&b.material).is_some_and(|id|model.materials[id as usize-1].magnetic.is_some()) {
                        d=d.max(s);
                    } else {d=d.min(-s);}
                }
                *v=d.clamp(-span,span);
                continue;
            }
            // Extend the cross section to the plane of a flat end cap.
            let idx:[usize;3]=from_fn(|a|ijk[a]-offset[a]);
            let mut sum=0.;
            for j in 0..8 {
                let [x,y,z]=from_fn(|a|idx[a].saturating_sub((j>>a)&1).clamp(low[a],high[a]));
                sum+=fill[g.elem(x,y,z)];
            }
            *v=sum/8.-0.5;
        }
        let boundary=(0..n).map(|i|{let p=grid.node_ijk(i);(0..3).any(|a|p[a]==0 || p[a]==dims[a])}).collect();
        let mut mesh=Mesh {positions:(0..n).map(|i|grid.node_pos(i)).collect(),boundary,
            rows:vec![vec![];n],intersections:HashMap::new(),parent_volume:1.,elements:vec![],volume:vec![0.;g.n_elems()]};
        for e in 0..grid.n_elems() {
            mesh.parent_volume=grid.elem_volume(e);
            let ijk=grid.elem_ijk(e);
            let original=(0..3).all(|a|ijk[a]>=offset[a] && ijk[a]<offset[a]+g.ne()[a])
                .then(||g.elem(ijk[0]-offset[0],ijk[1]-offset[1],ijk[2]-offset[2]));
            let nodes=grid.elem_nodes(e);
            let f=original.map_or(0.,|k|fill[k]);
            let mu=1.;
            for (u,v) in [(1,2),(1,4),(2,1),(2,4),(4,1),(4,2)] {
                let ids=[nodes[0],nodes[u],nodes[u|v],nodes[7]];
                mesh.split(ids,ids.map(|i|levels[i]),original,f,mu);
            }
        }
        let count=mesh.rows.len();
        let rows=mesh.rows.into_iter().enumerate().map(|(i,mut r)|{
            if mesh.boundary[i] || r.is_empty() {mesh.boundary[i]=true;r.push((i as u32,1.));}
            r.sort_unstable_by_key(|x|x.0);r.into_iter().unzip()
        }).collect();
        let matrix=Csr::from_rows(count,count,rows);
        
        Ok(Self {vacuum:matrix,boundary:mesh.boundary,elements:mesh.elements,volume:mesh.volume,positions:mesh.positions})
    }
    fn system(&self,slope:&[T])->Csr<f64> {
        let mut a=self.vacuum.clone();
        for (tet,chi) in self.elements.iter().zip(slope).filter(|(t,_)|t.solid) {
            for j in 0..4 {
                let row=tet.nodes[j];
                if self.boundary[row] {continue;}
                let v=mul(apply(*chi,tet.gradients[j]),tet.volume);
                let start=a.indptr[row];
                for k in 0..4 {
                    let col=tet.nodes[k];
                    if self.boundary[col] {continue;}
                    let ix=a.indices[start..a.indptr[row+1]].binary_search(&(col as u32)).unwrap();
                    a.values[start+ix]+=dot(v,tet.gradients[k]);
                }
            }
        }
        a
    }
    fn drive(&self,m:impl Fn(usize,&Element)->V)->Vec<f64> {
        let mut rhs=vec![0.;self.vacuum.nrows];
        for (k,t) in self.elements.iter().enumerate().filter(|(_,t)|t.solid) {
            let b=mul(m(k,t),t.volume);
            for j in 0..4 {rhs[t.nodes[j]]+=dot(t.gradients[j],b);}
        }
        for (i,b) in rhs.iter_mut().enumerate(){if self.boundary[i] {*b=0.;}}
        rhs
    }
    fn fields(&self,source:&[V],x:&[f64])->Vec<V> {
        self.elements.iter().zip(source).map(|(tet,&hs)|{
            let mut grad=[0.;3];
            for j in 1..4 {grad=add(grad,mul(tet.gradients[j],x[tet.nodes[j]]-x[tet.nodes[0]]));}
            sub(hs,grad)
        }).collect()
    }
    fn equilibrium(&self,model:&Model,source:&[V])->Result<Vec<V>> {
        if model.materials.iter().filter_map(|m|m.magnetic.as_ref()).all(|law|law.curve.is_none()) {
            let rhs=self.drive(|k,t|model.material(t.cell).unwrap().magnetic.as_ref().unwrap().response(source[k]).m);
            if rhs.iter().all(|&v|v==0.) {return Ok(source.to_vec());}
            let system=LinearSystem::new(self.system(&self.slopes(model,source,false)))?;
            return Ok(self.fields(source,&system.solve(&rhs)?));
        }
        let residual=|x:&[f64],h:&[V]|{
            let mut r=self.drive(|k,t|model.material(t.cell).unwrap().magnetic.as_ref().unwrap().response(h[k]).m);
            let air=self.vacuum.matvec(x);
            for (v,a) in r.iter_mut().zip(air){*v-=a;}
            r
        };
        let mut x=vec![0.;self.vacuum.nrows];
        let mut h=source.to_vec();
        let mut r=residual(&x,&h);
        let length=|r:&[f64]|r.iter().map(|x|x*x).sum::<f64>().sqrt();
        let tol=length(&r)*2e-10;
        for _ in 0..60 {
            let old=length(&r);
            if old<=tol {return Ok(h);}
            let slopes=self.slopes(model,&h,false);
            let system=LinearSystem::new(self.system(&slopes))?;
            let dx=system.solve(&r)?;
            let mut scale=1.;
            loop {
                let next:Vec<_>=x.iter().zip(&dx).map(|(a,b)|a+scale*b).collect();
                let trial=self.fields(source,&next);
                let error=residual(&next,&trial);
                if length(&error)<old {x=next;h=trial;r=error;break;}
                scale*=0.5;
                ensure!(scale>1e-10,"magnetic constitutive iteration stalled");
            }
        }
        bail!("magnetic constitutive iteration did not converge")
    }
    fn slopes(&self,model:&Model,h:&[V],secant:bool)->Vec<T> {
        self.elements.iter().zip(h).map(|(t,&v)|{
            if !t.solid {return [[0.;3];3];}
            let r=model.material(t.cell).unwrap().magnetic.as_ref().unwrap().response(v);
            if secant {r.secant} else {r.tangent}
        }).collect()
    }
    fn cell_means(&self,model:&Model,values:&[V])->Vec<V> {
        let mut result=vec![[0.;3];model.grid.n_elems()];
        for (t,&value) in self.elements.iter().zip(values) {
            let v=self.volume[t.cell];
            if t.solid==(v>0.) {
                result[t.cell]=add(result[t.cell],mul(value,t.volume/if t.solid {v} else {model.grid.elem_volume(t.cell)}));
            }
        }
        result
    }

    fn winding_source(&self,model:&Model,w:&Winding,segments:&[winding::Segment])->Vec<V> {
        let grid=&model.grid;
        let centers:Vec<_>=(0..grid.n_elems()).map(|e|winding::field(w,segments,grid.elem_center(e))).collect();
        let Some(cuts)=winding::Cut::surface(w) else {return self.elements.iter().map(|t|centers[t.cell]).collect();};
        // Evaluate on the same side of a cut for both its solid angle and
        // crossing test, including nodes lying exactly in a turn plane.
        let shift=mul([0.437,0.713,0.549],1e-9*grid.min_cell());
        let mut angles=vec![f64::NAN;self.positions.len()];
        let mut jumps=HashMap::new();
        self.elements.iter().map(|tet|{
            if !tet.solid {return centers[tet.cell];}
            for &i in &tet.nodes {
                if angles[i].is_nan() {
                    let p=add(self.positions[i],shift);
                    angles[i]=cuts.iter().map(|cut|cut.angle(p)).sum::<f64>()/(4.*PI);
                }
            }
            let i=tet.nodes[0];
            let mut h=[0.;3];
            for k in 1..4 {
                let j=tet.nodes[k];
                let edge=(i.min(j),i.max(j));
                let jump=*jumps.entry(edge).or_insert_with(||{
                    let [p,q]=[edge.0,edge.1].map(|v|add(self.positions[v],shift));
                    cuts.iter().map(|cut|cut.crossing(p,q)).sum::<f64>()
                });
                let delta=angles[j]-angles[i]+if j>i {jump} else {-jump};
                h=add(h,mul(tet.gradients[k],delta*w.turns as f64));
            }
            h
        }).collect()
    }
}

/// Symmetric Gauss-Seidel smoothing with an additive Galerkin coarse
/// correction. Algebraic aggregates group strongly connected neighbours,
/// including the nodes of thin interface tetrahedra.
struct LinearSystem { mat:Csr<f64>, inverse:Vec<f64>, aggregates:Vec<usize>, coarse:crate::linsolve::Direct<f64> }
impl LinearSystem {
    fn new(mat:Csr<f64>)->Result<Self> {
        let n=mat.nrows;
        let diagonal=mat.diagonal();
        ensure!(diagonal.iter().all(|d|d.is_finite() && *d>0.),"invalid diagonal in the magnetic potential operator");
        let mut aggregates=vec![usize::MAX;n];
        let mut count=0;
        for i in 0..n {
            if aggregates[i]!=usize::MAX {continue;}
            aggregates[i]=count;
            let mut group=vec![i];
            let mut k=0;
            while k<group.len() && group.len()<48 {
                let row=group[k]; k+=1;
                let entries=mat.indptr[row]..mat.indptr[row+1];
                let strong=entries.clone().filter(|&p|mat.indices[p] as usize!=row)
                    .map(|p|mat.values[p].abs()).fold(0.,f64::max)*0.15;
                for p in entries {
                    let j=mat.indices[p] as usize;
                    if mat.values[p].abs()>strong && aggregates[j]==usize::MAX {
                        aggregates[j]=count;group.push(j);
                    }
                }
            }
            count+=1;
        }
        let mut rows=vec![HashMap::<u32,f64>::new();count];
        for i in 0..n {
            let row=&mut rows[aggregates[i]];
            for k in mat.indptr[i]..mat.indptr[i+1] {
                *row.entry(aggregates[mat.indices[k] as usize] as u32).or_default()+=mat.values[k];
            }
        }
        let rows=rows.into_iter().map(|r|{
            let mut v:Vec<_>=r.into_iter().collect();v.sort_by_key(|x|x.0);v.into_iter().unzip()
        }).collect();
        let coarse=crate::linsolve::Direct::cholesky(&Csr::from_rows(count,count,rows))?;
        Ok(Self {mat,inverse:diagonal.into_iter().map(|d|1./d).collect(),aggregates,coarse})
    }
    fn solve(&self,rhs:&[f64])->Result<Vec<f64>> {
        let n=rhs.len();
        let mut x=vec![0.;n];
        if rhs.iter().all(|&v|v==0.) {return Ok(x);}
        let mat=&self.mat;
        let apply=|v:&[f64],y:&mut [f64]| mat.matvec_into(v,y);
        let mut small=vec![0.;self.coarse.n()];
        let precond=|r:&[f64],z:&mut [f64]| {
            for i in 0..n {
                let mut t=r[i];
                for k in mat.indptr[i]..mat.indptr[i+1] {
                    let j=mat.indices[k] as usize;if j>=i {break;} t-=mat.values[k]*z[j];
                }
                z[i]=t*self.inverse[i];
            }
            for i in (0..n).rev() {
                let mut t=0.;
                for k in (mat.indptr[i]..mat.indptr[i+1]).rev(){
                    let j=mat.indices[k] as usize;if j<=i {break;} t+=mat.values[k]*z[j];
                }
                z[i]-=t*self.inverse[i];
            }
            small.fill(0.);
            for (i,&g) in self.aggregates.iter().enumerate(){small[g]+=r[i];}
            self.coarse.solve_in_place(&mut small);
            for (i,&g) in self.aggregates.iter().enumerate(){z[i]+=small[g];}
        };
        let info=pcg(&mut {apply},&mut {precond},rhs,&mut x,2e-13,8000);
        ensure!(info.converged,"magnetic potential residual {:e} after {} iterations",info.residual,info.iterations);
        Ok(x)
    }
}

pub(super) fn solve(model:&Model,applied:V,windings:&[Winding],axis:V,segments:&[Vec<winding::Segment>],
                    mut cells:Vec<Cell>,excitation:&impl Fn(V)->V,bodies:&[crate::model::Body],extent:f64)->Result<Fields> {
    let op=Potential::new(model,extent,bodies)?;
    for c in &mut cells {c.volume=op.volume[c.e];}
    cells.retain(|c|c.volume>0.);
    let sources:Vec<_>=windings.iter().zip(segments).map(|(w,s)|op.winding_source(model,w,s)).collect();
    let bias=vec![applied;op.elements.len()];
    let mut source=bias.clone();
    for (w,s) in windings.iter().zip(&sources) {
        for (h,v) in source.iter_mut().zip(s) {*h=add(*h,mul(*v,w.current));}
    }
    let field=op.equilibrium(model,&source)?;
    let air=air_matrix(windings,segments)?;
    let matrix=|secant:bool|->Result<_> {
        let mut matrix=air.clone();
        let mut area:Vec<_>=windings.iter().map(Winding::area).collect();
        if sources.is_empty() {return Ok((matrix,area));}
        let slopes=op.slopes(model,&field,secant);
        let system=LinearSystem::new(op.system(&slopes))?;
        for (j,unit) in sources.iter().enumerate() {
            let rhs=op.drive(|k,_|apply(slopes[k],unit[k]));
            let dh=op.fields(unit,&system.solve(&rhs)?);
            for (k,t) in op.elements.iter().enumerate().filter(|(_,t)|t.solid) {
                let dm=mul(apply(slopes[k],dh[k]),t.volume);
                area[j]=add(area[j],dm);
                for (l,s) in sources.iter().enumerate(){matrix[l][j]+=MU0*dot(dm,s[k]);}
            }
        }
        Ok((matrix,area))
    };
    let (incremental,area)=matrix(false)?;
    let apparent=if cells.iter().any(|c|c.law.curve.is_some()) {matrix(true)?.0} else {incremental.clone()};
    let air_flux:Vec<f64>=air.iter().map(|r|r.iter().zip(windings).map(|(l,w)|l*w.current).sum()).collect();
    let external:Vec<_>=windings.iter().map(|w|MU0*dot(applied,w.area())).collect();
    let mut linkage:Vec<_>=air_flux.iter().zip(&external).map(|(a,b)|a+b).collect();
    let energized=windings.iter().any(|w|w.current!=0.);
    let base=if energized {op.equilibrium(model,&bias)?} else {vec![]};
    let mut coenergy=windings.iter().enumerate().map(|(j,w)|w.current*(external[j]+0.5*air_flux[j])).sum::<f64>();
    let mut moments=vec![[0.;3];field.len()];
    for (k,t) in op.elements.iter().enumerate().filter(|(_,t)|t.solid) {
        let law=model.material(t.cell).unwrap().magnetic.as_ref().unwrap();
        let r=law.response(field[k]);
        moments[k]=r.m;
        for (j,l) in linkage.iter_mut().enumerate(){*l+=MU0*t.volume*dot(r.m,sources[j][k]);}
        if energized {
            let zero=law.response(base[k]);
            coenergy+=MU0*t.volume*(r.integral-zero.integral+0.5*(dot(r.m,sub(source[k],field[k]))-dot(zero.m,sub(applied,base[k]))));
        }
    }
    let energy=linkage.iter().zip(windings).map(|(l,w)|l*w.current).sum::<f64>()-coenergy;
    let h=op.cell_means(model,&field);
    let source=op.cell_means(model,&source);
    let m=op.cell_means(model,&moments);
    let b=h.iter().zip(&m).map(|(&h,&m)|mul(add(h,m),MU0)).collect();
    let source:Vec<_>=cells.iter().map(|c|source[c.e]).collect();
    let inner:Vec<_>=cells.iter().map(|c|h[c.e]).collect();
    let bodies=body_results(model,&cells,&source,&inner,&m,axis,windings,excitation);
    Ok(Fields {h,b,m,meta:json!({"magnetic_bodies":bodies,"flux_linkage":linkage,"inductance":apparent,
            "incremental_inductance":incremental,"incremental_area":area,"energy":energy,"coenergy":coenergy})})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_tetrahedra_partition_the_parent_and_reproduce_affine_fields() {
        let positions=vec![[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]];
        let field=[3.,-0.2,1.1];
        for values in [[-0.5,0.5,0.5,0.5],[-0.5,0.5,-0.5,0.5],[0.,0.,0.5,-0.5]] {
            let mut mesh=Mesh {positions:positions.clone(),boundary:vec![false;4],rows:vec![vec![];4],
                intersections:HashMap::new(),parent_volume:1.,elements:vec![],volume:vec![0.]};
            mesh.split([0,1,2,3],values,Some(0),0.5,10.);
            let total:f64=mesh.elements.iter().map(|t|t.volume).sum();
            assert!((total-1./6.).abs()<1e-14);
            let positive=if values[0]==-0.5 && values[2]==0.5 {7./8.} else {0.5};
            assert!((mesh.volume[0]/total-positive).abs()<1e-13);
            for t in mesh.elements {
                let grad=(0..4).fold([0.;3],|g,i|add(g,mul(t.gradients[i],dot(field,mesh.positions[t.nodes[i]]))));
                assert!(norm(sub(grad,field))<1e-13);
            }
        }
    }
}
