"""Polygonal differential comb accelerometer with a continuous-carrier charge amplifier."""
import numpy as np

import atomsim as am
from accelerometer import layout, rect, T, MASS, BEAM_L, BEAM_W, E, RHO
from gyroscope import lines
from _common import device, table

U, G0, KB, EPS = 1e-6, 9.80665, 1.380649e-23, 8.8541878128e-12
GAP, STOP, OVERLAP, WIDTH = 3*U, 1.2*U, 60*U, 8*U
CF, RF, FC, VC = 0.2e-12, 1e10, 100e3, 0.25
F_LP = 1250.
N = 4


def structure(device="cpu"):
    moving, anchors = layout()
    layers = {"rotor": moving, "plus": [], "minus": [], "stop": []}
    h = MASS/2
    films = []
    for x in np.linspace(-75*U,75*U,N):
        moving.append(rect(x, h, x+WIDTH, h+OVERLAP+5*U))
        for sign, name in ((1,"plus"),(-1,"minus")):
            edge = x + (WIDTH if sign==1 else 0)
            start = edge + sign*GAP
            end = start + sign*WIDTH
            layers[name].append(rect(min(start,end), h+5*U, max(start,end), h+OVERLAP+10*U))
            region = am.where(x=edge,y=(h+5*U,h+OVERLAP+5*U),material="rotor")
            films.append(am.SqueezeFilm(region,"x+" if sign==1 else "x-",GAP))
    for sign in (-1,1):
        pair = sorted((sign*(h+STOP),sign*(h+STOP+WIDTH)))
        layers["stop"].append(rect(pair[0],-20*U,pair[1],20*U))
    si = am.Material("rotor",young=E,poisson=0.,density=RHO,conductor=True,
                     expansion=2.6e-6,tc_stiffness=[-60e-6,0],loss_factor=0.001)
    model = am.Model.from_layout(layers,[(n,si.copy(name=n),0,T) for n in layers],cell=12*U)
    points = [p for polys in layers.values() for poly in polys for p in poly]
    model.set_grid(lines([p[0] for p in points],15*U),lines([p[1] for p in points],8*U),[0,T/2,T])
    fixed = [am.Fixed(am.where(material=n)) for n in ("plus","minus","stop")]
    for a in anchors:
        fixed.append(am.Fixed(am.where(x=(a[0][0],a[2][0]),y=(a[0][1],a[2][1]))))
    terminals = [am.Terminal(n,am.where(material=n)) for n in layers]
    under = am.where(x=(-h,h),y=(-h,h),z=0,material="rotor")
    return am.rom(model,fixed,terminals,n_modes=3,device=device,temperature=298.15,
                  pressure=1000.,pressures=[1000.],film=films,slide=[am.SlideFilm(under,"z-",5*U)])


def beam_reference():
    # The guided-end static shape is 3s²-2s³. Its squared integral is 13/35.
    rigid = RHO*T*(MASS**2 + N*WIDTH*(OVERLAP+5*U))
    beams = 4*RHO*T*BEAM_L*BEAM_W
    k = 4*E*T*BEAM_W**3/BEAM_L**3
    return k, rigid+beams*13/35, rigid+beams/2


def network(rom,axis=0,g=0.,temp=298.15):
    sub = am.circuits.rom_netlist(rom,rate=False,acceleration=True)
    pins = ["0"]*3
    pins[axis] = "acc"
    return sub+f"""
Vacc acc 0 dc {g*G0} ac 1
Vdrive plus 0 ac {VC} sin(0 {VC} {FC})
Eopp minus 0 plus 0 -1
X1 sum plus minus 0 {' '.join(pins)} mems tdev={temp}
Eamp out 0 0 sum 1e7
Rf out sum {RF}
Cf out sum {CF}
Bmix mix 0 V = 2*v(out)*v(plus)/{VC}
Rlp mix dem 1k
Clp dem 0 {1/(2*np.pi*1000*F_LP)}
"""


def carrier(rom,g,axis=0,temp=298.15):
    import electronsim as es
    # Carrier response about the actual DC acceleration operating point.
    ckt = es.Circuit(network(rom,axis,g,temp).replace(" ac 1\n","\n"))
    return ckt.ac("lin",1,FC,FC)["v(out)"][0].real


def figures(rom):
    import electronsim as es
    lam = np.asarray(rom.meta["lambda"])
    part = np.asarray(rom.participation)
    i = np.argmax(abs(part[:,0]))
    mode = rom.loss_budget["modes"][i]
    k,m,ma = beam_reference()
    p = part[i,0]
    kref = np.sqrt(k/m)/(2*np.pi)
    c1 = np.asarray(rom.dcapacitance)
    gain = c1[:,0,1]-c1[:,0,2]
    dcda = np.asarray(rom.acceleration_capacitance)
    scale_ref = -VC/CF*G0*(dcda[0,1,0]-dcda[0,2,0])
    sf = (carrier(rom,1)-carrier(rom,-1))/2
    bare = network(rom).replace(f"ac {VC} sin", "ac 0 sin")
    ckt = es.Circuit(bare)
    var = f"v(x1.d{i})"
    noise = ckt.noise(var,"vacc","lin",1,1,1)
    transfer = ckt.ac("lin",1,1,1)[var][0]
    thermal = np.sqrt(noise[f"onoise(x1.r{i}:thermal)"][0])/abs(transfer)/G0
    damping = mode["damping"][0]
    thermal_ref = np.sqrt(4*KB*298.15*damping)/abs(p)/G0
    nr = es.Circuit(network(rom)).noise("v(out)","vdrive","lin",1,FC,FC)
    electronics = np.sqrt(2*nr["onoise(rf:thermal)"][0])/abs(sf)
    freq = np.geomspace(1,rom.frequencies[i]*2,4096)
    w = 2*np.pi*freq
    response = np.sum((gain*part[:,0])[:,None]/(lam[:,None]-w**2+
                    1j*w*np.asarray([v["damping"][0] for v in rom.loss_budget["modes"]])[:,None]),axis=0)
    norm = abs(response/response[0])/np.sqrt(1+(freq/F_LP)**2)
    bw = np.interp(1/np.sqrt(2),norm[:np.argmax(norm<1/np.sqrt(2))+1][::-1],
                   freq[:np.argmax(norm<1/np.sqrt(2))+1][::-1])
    # Outside the quadratic ROM range continue the gap-closing banks with
    # exact reciprocal gaps and a rigid unilateral travel stop.
    dx = ma*G0/k
    full = 8.
    nonlin = 1/(1-(full*dx/GAP)**2)-1
    area = N*OVERLAP*T
    vpi = np.sqrt(8*k*GAP**3/(27*EPS*area))
    rows = [("demodulated sensitivity",abs(sf),abs(scale_ref),"V/g"),("sense resonance",rom.frequencies[i],kref,"Hz"),
            ("thermal acceleration noise",1e6*thermal,1e6*thermal_ref,"ug/sqrt(Hz)"),
            ("feedback resistor noise, both sidebands",1e6*electronics,None,"ug/sqrt(Hz)"),
            ("filtered bandwidth",bw,None,"Hz"),("parallel-gap nonlinearity at +/-8 g",100*nonlin,None,"% FS"),
            ("in-plane transverse response",abs((carrier(rom,1,1)-carrier(rom,-1,1))/(2*sf)),None,"g/g"),
            ("out-of-plane transverse response",abs((carrier(rom,1,2)-carrier(rom,-1,2))/(2*sf)),None,"g/g"),
            ("one-bank pull-in without stops",vpi,None,"V"),("one-bank self test at 2 V",0.5*EPS*area*(2/GAP)**2,None,"N"),
            ("first contact",STOP/dx,None,"g"),("travel at 4000 g",min(4000*dx,STOP)/U,None,"um"),
            ("reaction at 4000 g",max(0.,4000*ma*G0-k*STOP),None,"N")]
    for temp in (273.15,298.15,323.15):
        offset = carrier(rom,0,temp=temp)
        rows.extend([(f"offset at {temp:g} K",offset,None,"V"),
                     (f"sensitivity at {temp:g} K",carrier(rom,1,temp=temp)-offset,None,"V/g")])
    return rows


def demodulate(rom,g):
    import electronsim as es
    tran = es.Circuit(network(rom,g=g)).tran(1/(40*FC),1e-3)
    t = tran.time
    end = t>t[-1]-10/FC
    return np.trapezoid(tran["v(dem)"][end],t[end])/(t[end][-1]-t[end][0])


def published():
    # Li et al., Micromachines 15 (2024), 1173, Table 2. Two guided springs.
    thick, width, length = 45*U,4*U,410*U
    mass = RHO*thick*(750*560+42*120*4)*U**2
    k = 2*E*thick*width**3/length**3
    dx = mass*G0/k
    dc = 2*42*EPS*120*U*thick*(1/(3*U)**2-1/(7.5*U)**2)*dx
    return [("silicon-on-glass frequency",np.sqrt(k/mass)/(2*np.pi),2050.,"Hz"),
            ("silicon-on-glass capacitance sensitivity",dc*1e15,5.4,"fF/g")]


if __name__=="__main__":
    rom = structure(device())
    table("Differential accelerometer",figures(rom))
    table("Carrier transient", [("demodulated change at 1 g",demodulate(rom,1)-demodulate(rom,0),None,"V")])
    table("Silicon-on-glass comparison",published())
