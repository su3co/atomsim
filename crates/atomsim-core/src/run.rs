//! Studies: a model and an analysis as one serialisable specification, and
//! its execution. The command line and the Python package both go through
//! [`run`]; `docs/reference/json-spec.md` describes the format.

use crate::acoustic::{Acoustic, AcousticBc};
use crate::damping::{Pml, SlideFilm, SqueezeFilm, anchor_loss, slide_film, squeeze_film, thermoelastic_q};
use crate::device::{Device, Source, signal};
use crate::element::von_mises;
use crate::emech::Emech;
use crate::estat::{Estat, Terminal};
use crate::mech::{Damping, Fixed, Load, Mech, ModalResult, Preconditioner, Solver, absorbing_rates, modal_response};
use crate::model::{Model, ModelSpec, Region};
use crate::piezo::{Piezo, coupling_k2};
use crate::thermal::{Conduction, Thermal, ThermalBc};
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spec {
    /// The bodies on their grid. A study of a frame or a plate brings its
    /// own structure and needs none.
    #[serde(default)]
    pub model: ModelSpec,
    pub study: Study,
}

fn z_axis() -> [f64;3] { [0.,0.,1.] }
fn yes() -> bool {
    true
}
fn six() -> usize {
    6
}
fn one_volt() -> f64 {
    1.0
}
fn default_tol() -> f64 {
    1e-8
}
fn default_iters() -> usize {
    100_000
}
fn default_explicit() -> String {
    "explicit".into()
}

fn default_cfl() -> f64 {
    0.9
}
fn default_t0() -> f64 {
    293.15
}

/// How the linear algebra is done.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// Sparse direct on the CPU, matrix-free iterations on a GPU.
    #[default]
    Auto,
    Direct,
    Iterative,
}

/// A named set of nodes whose mean value is recorded.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Probe {
    pub name: String,
    pub region: Region,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Signal {
    Step,
    Sine { freq: f64, #[serde(default)] ramp: f64 },
    ToneBurst { freq: f64, cycles: f64 },
    Gaussian { t0: f64, sigma: f64 },
    Ricker { freq: f64 },
    /// Samples at the time steps of the run.
    Samples { values: Vec<f64> },
}

impl Signal {
    fn sample(&self, dt: f64, steps: usize) -> Vec<f64> {
        match self {
            Signal::Step => signal::step(steps),
            Signal::Sine { freq, ramp } => signal::sine(*freq, *ramp, dt, steps),
            Signal::ToneBurst { freq, cycles } => signal::tone_burst(*freq, *cycles, dt, steps),
            Signal::Gaussian { t0, sigma } => signal::gaussian(*t0, *sigma, dt, steps),
            Signal::Ricker { freq } => signal::ricker(*freq, dt, steps),
            Signal::Samples { values } => values.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Absorbing {
    /// Layer thickness (m) at the low and high face of each axis.
    pub thickness: [[f64; 2]; 3],
    /// Peak damping rate (1/s).
    pub peak: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Study {
    SearchCoil { coil:crate::magnetics::pickup::SearchCoil, frequencies:Vec<f64> },
    MagneticHead { strip:crate::magnetics::amr::Strip, bridge:crate::magnetics::amr::Bridge, head:crate::magnetics::head::Head, fields:Vec<[f64;3]> },
    Amr { strip:crate::magnetics::amr::Strip, bridge:crate::magnetics::amr::Bridge, fields:Vec<[f64;3]>,
          #[serde(default)] straps:Vec<crate::magnetics::Winding>, #[serde(default)] currents:Vec<Vec<f64>> },
    Fluxgate { ring:crate::magnetics::ring::Ring, windings:Vec<crate::magnetics::Winding>,
               law:crate::magnetics::history::JilesAtherton, excitation:crate::magnetics::fluxgate::Excitation },
    MagneticHistory {
        law: crate::magnetics::history::JilesAtherton, values: Vec<f64>,
        #[serde(default)] flux_driven: bool,
        #[serde(default)] resolve_jumps: bool,
    },
    TapeLoss { thickness:f64, resistivity:f64, mu_r:f64, frequency:f64, peak_b:f64 },
    WoundCore {
        direction:[f64;3], windings:Vec<crate::magnetics::Winding>,
        #[serde(default)] drive:Option<crate::magnetics::ring::RingDrive>,
    },
    WoundRing {
        ring: crate::magnetics::ring::Ring, windings:Vec<crate::magnetics::Winding>,
        #[serde(default)] drive:Option<crate::magnetics::ring::RingDrive>,
    },
    Magnetostatic {
        #[serde(default="crate::magnetics::exterior_scale")]
        exterior_scale: f64,
        #[serde(default)]
        applied: [f64;3],
        #[serde(default)]
        windings: Vec<crate::magnetics::Winding>,
        #[serde(default="z_axis")]
        axis: [f64;3],
    },
    /// Static equilibrium under loads.
    Static {
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default)]
        loads: Vec<Load>,
        /// Regions that move as rigid bodies, and joints between them.
        #[serde(default)]
        connectors: Vec<crate::connect::Connector>,
        #[serde(default)]
        joints: Vec<crate::connect::Joint>,
        #[serde(default)]
        method: Method,
        /// The preconditioner of the iterative method.
        #[serde(default)]
        preconditioner: Preconditioner,
        #[serde(default = "default_tol")]
        tol: f64,
        #[serde(default = "default_iters")]
        max_iter: usize,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// Eigenfrequencies and mode shapes, optionally prestressed by static
    /// loads, with the quality factors of the damping models.
    Modal {
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default)]
        connectors: Vec<crate::connect::Connector>,
        #[serde(default)]
        joints: Vec<crate::connect::Joint>,
        #[serde(default = "six")]
        n_modes: usize,
        #[serde(default)]
        shift_hz: Option<f64>,
        /// Static loads whose stress stiffens (or softens) the modes.
        #[serde(default)]
        prestress: Vec<Load>,
        #[serde(default)]
        method: Method,
        /// The preconditioner of the iterative method.
        #[serde(default)]
        preconditioner: Preconditioner,
        #[serde(default = "default_tol")]
        tol: f64,
        #[serde(default = "default_iters")]
        max_iter: usize,
        /// Thermoelastic damping at this ambient temperature (K).
        #[serde(default)]
        thermoelastic: bool,
        #[serde(default = "default_t0")]
        temperature: f64,
        /// Squeeze-film damping.
        #[serde(default)]
        film: Option<SqueezeFilm>,
        /// Slide-film damping: the gas sheared by faces that move along themselves.
        #[serde(default)]
        slide: Vec<SlideFilm>,
        /// Anchor loss into absorbing layers.
        #[serde(default)]
        pml: Option<Pml>,
        #[serde(default = "yes")]
        incompatible: bool,
        /// Rotation rate of the frame (rad/s, a vector): the frequencies with
        /// the Coriolis and centrifugal terms are returned beside the modes.
        #[serde(default)]
        rotation: Option<[f64; 3]>,
    },
    /// Frequency response to harmonic loads.
    Harmonic {
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default)]
        connectors: Vec<crate::connect::Connector>,
        #[serde(default)]
        joints: Vec<crate::connect::Joint>,
        freqs: Vec<f64>,
        #[serde(default)]
        damping: Damping,
        /// Modal superposition with this many modes (direct solution when absent).
        #[serde(default)]
        n_modes: Option<usize>,
        /// Quality factor of the modes in a modal superposition.
        #[serde(default)]
        q: Option<f64>,
        #[serde(default)]
        probes: Vec<Probe>,
        /// Indices of the frequencies whose whole displacement field is returned.
        #[serde(default)]
        fields: Vec<usize>,
        #[serde(default = "yes")]
        incompatible: bool,
        /// Absorbing layers at the outer faces of the grid: waves that
        /// reach them leave (the direct solution only).
        #[serde(default)]
        pml: Option<Pml>,
    },
    /// Explicit time-domain response (elastic waves, impact, ring-down).
    Transient {
        #[serde(default)]
        fixed: Vec<Fixed>,
        loads: Vec<Load>,
        signal: Signal,
        /// Number of time steps (or `duration`).
        #[serde(default)]
        steps: usize,
        #[serde(default)]
        duration: Option<f64>,
        #[serde(default = "default_cfl")]
        cfl: f64,
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default)]
        absorbing: Option<Absorbing>,
        #[serde(default)]
        probes: Vec<Probe>,
        /// Steps after which the displacement field is returned.
        #[serde(default)]
        snapshots: Vec<usize>,
        #[serde(default = "yes")]
        incompatible: bool,
        /// `explicit` (central differences on the device, a time step below
        /// the stability limit) or `implicit` (Newmark with a direct solver
        /// on the CPU, any time step `dt`).
        #[serde(default = "default_explicit")]
        method: String,
        /// Rayleigh damping of an implicit run.
        #[serde(default)]
        damping: Damping,
    },
    /// Potential, capacitance matrix and forces.
    Electrostatics {
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
    },
    /// Pull-in voltage of an electrostatic actuator.
    PullIn {
        fixed: Vec<Fixed>,
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
        /// Largest displacement of the control point to explore (m).
        travel: f64,
        #[serde(default = "default_pull_steps")]
        steps: usize,
        #[serde(default)]
        control: Option<Region>,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// A reduced-order model for a circuit simulator: the modes, their
    /// Coriolis couplings and participation factors, and the capacitance
    /// matrix of the terminals with its first and second derivatives along
    /// every mode (the terminal voltages are not used: the model holds for
    /// any).
    Rom {
        #[serde(default)]
        lorentz: Option<crate::magnetics::pickup::Lorentz>,
        #[serde(default)]
        environment: Option<crate::rom_loss::Environment>,
        #[serde(default)]
        planar: Option<Region>,
        fixed: Vec<Fixed>,
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
        n_modes: usize,
        /// Largest displacement of a mode in the differences of the
        /// capacitance, as a fraction of the smallest cell.
        #[serde(default = "default_rom_step")]
        step: f64,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// Equilibrium at bias voltages: displacement, capacitance and the
    /// softened modes at each factor on the terminal voltages.
    Bias {
        fixed: Vec<Fixed>,
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
        scales: Vec<f64>,
        /// Rigid walls and faces that may meet: with them each factor starts
        /// from the state of the one before, so that a list of factors that
        /// rises and falls follows a switch through pull-in, onto its stop
        /// and back to its release.
        #[serde(default)]
        stops: Vec<crate::nonlinear::Stop>,
        #[serde(default)]
        contacts: Vec<crate::nonlinear::Contact>,
        #[serde(default)]
        n_modes: usize,
        /// Equivalent circuit of this mode seen from this terminal.
        #[serde(default)]
        motional: Option<(usize, usize)>,
        #[serde(default)]
        q: Option<f64>,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// Piezoelectric analyses: `static`, `modal` (resonances and
    /// anti-resonances), `admittance` (the response to one volt on the port
    /// at each frequency: the admittance and the motion) or `transient`
    /// (the response in time to a voltage on the port).
    Piezo {
        #[serde(default)]
        fixed: Vec<Fixed>,
        terminals: Vec<Terminal>,
        analysis: String,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default = "six")]
        n_modes: usize,
        #[serde(default)]
        shift_hz: Option<f64>,
        /// Terminal whose admittance is computed (and that is opened for the
        /// anti-resonances); the driven terminal of a transient run.
        #[serde(default)]
        port: usize,
        #[serde(default)]
        freqs: Vec<f64>,
        #[serde(default)]
        damping: Damping,
        #[serde(default = "yes")]
        incompatible: bool,
        /// Regions whose mean displacement is returned (per frequency, or per time step).
        #[serde(default)]
        probes: Vec<Probe>,
        /// Indices of the frequencies whose whole displacement field is returned.
        #[serde(default)]
        fields: Vec<usize>,
        /// Transient: the shape in time of the voltage on the port, times `volts`.
        #[serde(default)]
        signal: Option<Signal>,
        #[serde(default = "one_volt")]
        volts: f64,
        /// Transient: the time step.
        #[serde(default)]
        dt: Option<f64>,
        /// Transient: the number of time steps (or `duration`).
        #[serde(default)]
        steps: usize,
        #[serde(default)]
        duration: Option<f64>,
        /// Transient: steps after which the displacement field is returned.
        #[serde(default)]
        snapshots: Vec<usize>,
    },
    /// Steady or transient heat conduction, with convection, radiation,
    /// conductivities that follow the temperature and melting.
    Thermal {
        bcs: Vec<ThermalBc>,
        /// Transient: time step (s) and number of steps from a uniform start.
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default)]
        steps: usize,
        #[serde(default)]
        probes: Vec<Probe>,
        /// Transient: the uniform temperature at the start.
        #[serde(default)]
        initial: f64,
        /// The absolute temperature (K) that the zero of the study's
        /// temperatures stands for. Without it 293.15: the temperatures are
        /// rises above the reference of the materials. 0: they are kelvin.
        #[serde(default)]
        reference: Option<f64>,
        /// Steady state: the material moves through the grid at this
        /// velocity (m/s) and carries its heat along.
        #[serde(default)]
        velocity: Option<[f64; 3]>,
    },
    /// Slow viscous flow through the fluid of the model (Stokes flow), the
    /// forces it puts on the structure and the heat it carries.
    Flow {
        bcs: Vec<crate::flow::FlowBc>,
        /// With constraints the structure is solved under the forces of
        /// the flow (and under `loads`).
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default)]
        loads: Vec<Load>,
        /// The deformed structure changes the channel, and the flow is
        /// solved again until the two agree.
        #[serde(default)]
        two_way: bool,
        /// Conditions for the temperature: with them the heat carried by
        /// the flow is solved, in the fluid and in the solids around it.
        #[serde(default)]
        heat: Vec<ThermalBc>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// Sound in a gas with its viscosity and heat conduction in full (the
    /// linearised Navier-Stokes equations), at each frequency.
    Thermoviscous {
        /// As for the flow: `pressure` is the sound pressure at an opening,
        /// `velocity` the motion of a wall, `slip` a plane of symmetry.
        bcs: Vec<crate::flow::FlowBc>,
        freqs: Vec<f64>,
        #[serde(default)]
        probes: Vec<Probe>,
        /// Indices of the frequencies whose fields are returned.
        #[serde(default)]
        fields: Vec<usize>,
    },
    /// Charge and heat conservation with Seebeck, Peltier and Thomson effects.
    Thermoelectric {
        terminals: Vec<Terminal>,
        bcs: Vec<ThermalBc>,
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default = "one_step")]
        steps: usize,
        #[serde(default = "initial_kelvin")]
        initial: f64,
    },
    /// Electro-thermo-mechanical chain: current flow, Joule heat,
    /// temperature, thermal expansion. With a temperature coefficient of
    /// the resistivity, current and temperature are solved together.
    Joule {
        terminals: Vec<Terminal>,
        bcs: Vec<ThermalBc>,
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default = "yes")]
        incompatible: bool,
        /// As in the thermal study.
        #[serde(default)]
        reference: Option<f64>,
    },
    /// Acoustics: `modal` or `harmonic`, alone or coupled to the structure.
    Acoustic {
        analysis: String,
        #[serde(default)]
        bcs: Vec<AcousticBc>,
        #[serde(default = "six")]
        n_modes: usize,
        #[serde(default)]
        freqs: Vec<f64>,
        /// Couple to the solid of the model (with these constraints and loads).
        #[serde(default)]
        structure: bool,
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default)]
        damping: Damping,
        #[serde(default)]
        probes: Vec<Probe>,
        #[serde(default)]
        fields: Vec<usize>,
        #[serde(default = "yes")]
        incompatible: bool,
        /// Frequency domain: absorbing layers at the outer faces of the grid.
        #[serde(default)]
        pml: Option<crate::damping::Pml>,
        /// Frequency domain: uniform mean flow of the fluid (m/s).
        #[serde(default)]
        flow: Option<[f64; 3]>,
        /// Frequency domain: the pressure at points outside the grid.
        #[serde(default)]
        far_field: Option<FarField>,
        /// Time domain: the waveform of the accelerating walls, the time
        /// step, the number of steps (or the duration), and the steps after
        /// which the pressure field is returned.
        #[serde(default)]
        signal: Option<Signal>,
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default)]
        steps: usize,
        #[serde(default)]
        duration: Option<f64>,
        #[serde(default)]
        snapshots: Vec<usize>,
    },
    /// Nonlinear statics: large deflection, materials that yield, creep,
    /// relax or stretch like rubber, and contact.
    Nonlinear {
        fixed: Vec<Fixed>,
        #[serde(default)]
        loads: Vec<Load>,
        /// Finite displacements and rotations.
        #[serde(default)]
        large: bool,
        /// The history: factors on the loads and on the prescribed
        /// displacements, an equilibrium at each. Without it the load
        /// arrives in `steps` equal parts.
        #[serde(default)]
        factors: Vec<f64>,
        #[serde(default = "one_step")]
        steps: usize,
        /// The time that each equilibrium takes (s): for materials that
        /// relax or creep.
        #[serde(default)]
        dt: Option<f64>,
        /// Rigid walls beyond faces of the structure.
        #[serde(default)]
        stops: Vec<crate::nonlinear::Stop>,
        /// Faces of the structure that may meet across a gap.
        #[serde(default)]
        contacts: Vec<crate::nonlinear::Contact>,
        #[serde(default)]
        probes: Vec<Probe>,
        /// Modes about the last state, from its tangent stiffness.
        #[serde(default)]
        n_modes: usize,
        #[serde(default = "yes")]
        incompatible: bool,
        /// Forces out of balance over the scale of the forces at which an
        /// equilibrium is accepted (1e-8).
        #[serde(default)]
        tol: Option<f64>,
    },
    /// A frame of beams between nodes, with rigid links, joints, springs
    /// and lumped masses. It has no grid: the study holds the structure.
    Frame {
        #[serde(flatten)]
        frame: crate::frame::FrameSpec,
        /// `static`, `modal`, `buckling` or `harmonic`.
        analysis: String,
        #[serde(default)]
        loads: Vec<crate::frame::FrameLoad>,
        #[serde(default = "six")]
        n_modes: usize,
        /// Modal: loads whose axial forces stiffen or soften the modes.
        #[serde(default)]
        prestress: Vec<crate::frame::FrameLoad>,
        #[serde(default)]
        freqs: Vec<f64>,
        #[serde(default)]
        damping: Damping,
    },
    /// A thin layered plate, membrane or flat shell on a rectangular grid
    /// of the plane. The study holds the structure.
    Plate {
        #[serde(flatten)]
        plate: crate::plate::PlateSpec,
        /// `static`, `modal` or `buckling`.
        analysis: String,
        #[serde(default)]
        loads: Vec<crate::plate::PlateLoad>,
        #[serde(default = "six")]
        n_modes: usize,
        /// Modal: loads whose membrane forces stiffen or soften the modes
        /// (a residual stress, a temperature rise, a pull on an edge).
        #[serde(default)]
        prestress: Vec<crate::plate::PlateLoad>,
    },
    /// Rigid bodies in time: joints, springs, gravity, forces, at any
    /// rotation. The study holds the system; it has no grid.
    Multibody {
        #[serde(flatten)]
        system: crate::multibody::MultibodySpec,
        /// Time step (s) and number of steps.
        dt: f64,
        steps: usize,
        /// The state is recorded every so many steps.
        #[serde(default = "one_step")]
        every: usize,
    },
    /// How long the structure lasts under a load that repeats (materials
    /// with a stress-life curve), and the probability that a brittle one
    /// breaks under the peak (materials with Weibull's statistics).
    Fatigue {
        fixed: Vec<Fixed>,
        /// The load that cycles, at its peak.
        loads: Vec<Load>,
        /// Loads that stay: a residual stress, a temperature, a dead weight.
        #[serde(default)]
        steady: Vec<Load>,
        /// Trough of the cycling load over its peak (-1: fully reversed;
        /// 0: from nothing to the peak).
        #[serde(default = "minus_one")]
        ratio: f64,
        /// A history of blocks, each so many cycles at a factor of the load.
        #[serde(default)]
        blocks: Vec<crate::fatigue::Block>,
        /// The life asked of the structure (cycles), for the safety factor.
        #[serde(default = "million")]
        target: f64,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// The response of a biased electrostatic device to a small voltage on
    /// one terminal: its admittance and motion against frequency.
    BiasResponse {
        fixed: Vec<Fixed>,
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
        /// Factor on the terminal voltages: the bias.
        #[serde(default = "one_volt")]
        scale: f64,
        /// Index of the terminal that carries the small voltage.
        terminal: usize,
        freqs: Vec<f64>,
        /// Modes of the structure taken as the basis.
        #[serde(default = "six")]
        n_modes: usize,
        /// Quality factor of each mode.
        #[serde(default)]
        q: Option<f64>,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default)]
        probes: Vec<Probe>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// The strain a dielectric takes in its own field (electrostriction):
    /// the field of the terminals, then the static deformation.
    Electrostriction {
        fixed: Vec<Fixed>,
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
        #[serde(default)]
        loads: Vec<Load>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// A ferroelectric through a voltage history: at each step the
    /// terminals are at their voltages times `scales[step]`.
    Ferroelectric {
        terminals: Vec<Terminal>,
        #[serde(default)]
        domain: Region,
        scales: Vec<f64>,
        /// With constraints, the motion made by the strain of the
        /// polarization is solved at each step.
        #[serde(default)]
        fixed: Vec<Fixed>,
        #[serde(default)]
        probes: Vec<Probe>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// Piezoresistors: the structure under its loads, then the current
    /// between the terminals with the resistivity that the stress leaves.
    Piezoresistive {
        fixed: Vec<Fixed>,
        loads: Vec<Load>,
        terminals: Vec<Terminal>,
        #[serde(default)]
        probes: Vec<Probe>,
        #[serde(default = "yes")]
        incompatible: bool,
    },
    /// Ray acoustics: sound as rays through the fluids of the model.
    Rays {
        sources: Vec<crate::rays::RaySource>,
        #[serde(default)]
        receivers: Vec<crate::rays::Receiver>,
        /// Rays are followed for this long (s).
        max_time: f64,
        /// Fraction of the power a wall takes at each reflection.
        #[serde(default)]
        absorption: f64,
        /// The speed of sound rises by this fraction per metre along x, y
        /// and z, from the low corner of the grid.
        #[serde(default)]
        speed_gradient: Option<[f64; 3]>,
        #[serde(default = "default_min_power")]
        min_power: f64,
        /// Return the paths of the rays.
        #[serde(default)]
        paths: bool,
    },
}

fn minus_one() -> f64 {
    -1.0
}

fn million() -> f64 {
    1e6
}

fn initial_kelvin() -> f64 { crate::material::T_REF }
fn one_step() -> usize {
    1
}

fn default_min_power() -> f64 {
    1e-6
}

/// Where the far field of an acoustic solution is wanted.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FarField {
    /// A box inside the fluid around every source and body: the integral
    /// runs over its faces.
    pub surface: Region,
    /// The points (m).
    pub points: Vec<[f64; 3]>,
    /// A rigid plane that the box rests on (an infinite baffle): its axis
    /// (`"x"`, `"y"`, `"z"`) and coordinate.
    #[serde(default)]
    pub baffle: Option<(String, f64)>,
}

fn default_pull_steps() -> usize {
    30
}

fn default_rom_step() -> f64 {
    0.02
}

/// An array of the results: row-major `data` of the given `shape`. Complex
/// arrays carry a last axis of length 2 (real, imaginary).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Output {
    /// Scalars and small tables.
    pub meta: Value,
    pub arrays: BTreeMap<String, Array>,
}

fn complex_array(shape: &[usize], v: &[Complex64]) -> Array {
    let mut s = shape.to_vec();
    s.push(2);
    Array { shape: s, data: v.iter().flat_map(|c| [c.re, c.im]).collect() }
}

struct Out<'m> {
    model: &'m Model,
    meta: serde_json::Map<String, Value>,
    arrays: BTreeMap<String, Array>,
}

impl<'m> Out<'m> {
    fn new(model: &'m Model) -> Out<'m> {
        let g = &model.grid;
        let mut meta = serde_json::Map::new();
        meta.insert("grid".into(), json!({"nodes": g.nn(), "elements": g.ne(), "x": g.x, "y": g.y, "z": g.z}));
        meta.insert("materials".into(), json!(model.materials.iter().map(|m| m.name.clone()).collect::<Vec<_>>()));
        meta.insert("mass".into(), json!(model.mass()));
        Out { model, meta, arrays: BTreeMap::new() }
    }
    fn set(&mut self, key: &str, v: Value) {
        self.meta.insert(key.into(), v);
    }
    fn nodal(&mut self, key: &str, v: &[f64], comps: usize) {
        let [nx, ny, nz] = self.model.grid.nn();
        let shape = if comps == 1 { vec![nx, ny, nz] } else { vec![nx, ny, nz, comps] };
        self.arrays.insert(key.into(), Array { shape, data: v.to_vec() });
    }
    fn nodal_complex(&mut self, key: &str, v: &[Complex64], comps: usize) {
        let [nx, ny, nz] = self.model.grid.nn();
        let shape = if comps == 1 { vec![nx, ny, nz] } else { vec![nx, ny, nz, comps] };
        self.arrays.insert(key.into(), complex_array(&shape, v));
    }
    fn elemental<const C: usize>(&mut self, key: &str, v: &[[f64; C]]) {
        let [nx, ny, nz] = self.model.grid.ne();
        self.arrays.insert(key.into(), Array { shape: vec![nx, ny, nz, C], data: v.iter().flatten().copied().collect() });
    }
    fn elem_scalar(&mut self, key: &str, v: &[f64]) {
        let [nx, ny, nz] = self.model.grid.ne();
        self.arrays.insert(key.into(), Array { shape: vec![nx, ny, nz], data: v.to_vec() });
    }
    fn materials_map(&mut self) {
        let [nx, ny, nz] = self.model.grid.ne();
        self.arrays.insert("material".into(), Array { shape: vec![nx, ny, nz], data: self.model.mat.iter().map(|m| *m as f64).collect() });
        self.arrays.insert("fill".into(), Array { shape: vec![nx, ny, nz], data: self.model.fill.iter().map(|m| *m as f64).collect() });
    }
    fn finish(self) -> Output {
        Output { meta: Value::Object(self.meta), arrays: self.arrays }
    }
}

/// Names and reference points of the connectors of a study.
fn connector_outputs(out: &mut Out, connectors: &[crate::connect::Connector], points: &[[f64; 3]]) {
    out.set("connectors", json!(connectors.iter().map(|c| c.name.clone()).collect::<Vec<_>>()));
    out.set("connector_points", json!(points));
}

/// Node lists of the probes.
fn probe_nodes(model: &Model, probes: &[Probe], allowed: Option<&[bool]>) -> Result<Vec<Vec<usize>>> {
    probes
        .iter()
        .map(|p| {
            let n = p.region.nodes(model, allowed)?;
            if n.is_empty() {
                bail!("probe {:?} selects no node", p.name);
            }
            Ok(n)
        })
        .collect()
}

fn stress_outputs(out: &mut Out, mech: &Mech, u: &[f64], delta_t: Option<&[f64]>, residual: bool) {
    let s = mech.stress(u, delta_t, residual);
    let vm: Vec<f64> = s.iter().map(von_mises).collect();
    out.set("max_von_mises", json!(vm.iter().fold(0.0f64, |m, v| m.max(*v))));
    out.elemental("stress", &s);
    out.elem_scalar("von_mises", &vm);
}

/// Zero-bias static capacitance response to frame acceleration in each direction.
fn acceleration_capacitance(dc: &[Vec<Vec<f64>>], participation: &[[f64;3]], lambda: &[f64], nt: usize) -> Option<Vec<Vec<[f64;3]>>> {
    if lambda.iter().any(|&x| x <= 0.0) { return None; }
    Some((0..nt).map(|i| (0..nt).map(|j| std::array::from_fn(|a|
        (0..lambda.len()).map(|m| -dc[m][i][j]*participation[m][a]/lambda[m]).sum()
    )).collect()).collect())
}

fn modal_meta(out: &mut Out, modes: &ModalResult) {
    out.set("frequencies", json!(modes.freqs));
    out.set("effective_mass", json!(modes.effective_mass));
    let n = modes.shapes.first().map_or(0, |s| s.len());
    let [nx, ny, nz] = out.model.grid.nn();
    out.arrays.insert("modes".into(), Array { shape: vec![modes.shapes.len(), nx, ny, nz, 3], data: modes.shapes.iter().flatten().copied().collect() });
    debug_assert_eq!(n, nx * ny * nz * 3);
}

/// Run a study. Iterative and time-domain work runs on `dev`; sparse direct
/// factorisations run on the CPU.
pub fn run<D: Device>(spec: &Spec, dev: &D, is_gpu: bool) -> Result<Output> {
    if matches!(spec.study, Study::SearchCoil { .. } | Study::MagneticHead { .. } | Study::Amr { .. } | Study::Fluxgate { .. } | Study::MagneticHistory { .. } | Study::TapeLoss { .. } | Study::WoundRing { .. } | Study::Frame { .. } | Study::Plate { .. } | Study::Multibody { .. }) {
        return run_structure(&spec.study);
    }
    let mut thermal_reference = None;
    let model = if let Study::Rom { environment: Some(env), .. } = &spec.study {
        let mut raw = spec.model.clone();
        raw.temperature = None;
        let base = Model::build(&raw)?;
        let alpha = crate::rom_loss::dilation(&base, env.expansion)?;
        let (operating, scale) = crate::rom_loss::at_temperature(&base, env.temperature, alpha)?;
        thermal_reference = Some((base, alpha, scale));
        operating
    } else {
        Model::voxelize(&spec.model, matches!(spec.study, Study::Magnetostatic { .. }))?
    };
    let mut out = Out::new(&model);
    out.set("device", json!(dev.name()));
    out.materials_map();
    let iterative = |m: Method| m == Method::Iterative || (m == Method::Auto && is_gpu);
    match &spec.study {
        Study::WoundCore {direction,windings,drive} => {
            let rom=crate::magnetics::ring::reduce_grid(&model,windings,*direction)?;
            core_outputs(rom,drive,&mut out.meta,&mut out.arrays)?;
        }
        Study::Magnetostatic { applied, windings, axis, exterior_scale } => {
            let fields=crate::magnetics::solve_geometry(&model,*applied,windings,*axis,&spec.model.bodies,*exterior_scale)?;
            out.elemental("H",&fields.h);
            out.elemental("B",&fields.b);
            out.elemental("M",&fields.m);
            out.meta.extend(fields.meta.as_object().unwrap().clone());
        }
        Study::Static { fixed, loads, connectors, joints, method, preconditioner, tol, max_iter, incompatible } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let f = mech.load_vector(loads, None)?;
            // (a GPU in single precision takes the solution with the multigrid cycle, which it computes while the host
            // keeps the residual in double precision; with the diagonal only when the study asks for the iterative method)
            // A large model is solved without a factorisation on a CPU too, when the method is the solver's choice:
            // the iteration with the multigrid cycle takes seconds where the factorisation takes minutes and gigabytes.
            let large = model.grid.n_nodes() >= LARGE && *preconditioner == Preconditioner::Multigrid && mech.is_constrained();
            let on_device = connectors.is_empty() && (iterative(*method) || (*method == Method::Auto && large)) && (dev.double() || *method == Method::Iterative || *preconditioner == Preconditioner::Multigrid);
            let r = if !connectors.is_empty() {
                // rigid bodies: the reduced structure, factorised on the CPU
                let red = crate::connect::Reduction::new(&mech, connectors, joints)?;
                let (r, motion) = red.solve_static(&mech, &f)?;
                connector_outputs(&mut out, connectors, &red.points);
                out.arrays.insert("connector_motion".into(), Array { shape: vec![motion.len(), 6], data: motion.iter().flatten().copied().collect() });
                r
            } else if on_device {
                let (r, what) = mech.solve_static_pre(dev, &f, *tol, *max_iter, *preconditioner)?;
                out.set("preconditioner", json!(what));
                r
            } else {
                mech.solve_static(&f, Solver::Direct)?
            };
            out.set("solver", json!(if on_device { "conjugate gradients" } else { "sparse direct" }));
            if let Some(i) = &r.info {
                out.set("iterations", json!(i.iterations));
                out.set("residual", json!(i.residual));
            }
            out.set("strain_energy", json!(r.strain_energy));
            out.set("max_displacement", json!(r.u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            let mut total = [0.0; 3];
            for (d, v) in r.reactions.iter().enumerate() {
                total[d % 3] += v;
            }
            out.set("reaction", json!(total));
            let has_thermal: f64 = loads.iter().map(|l| if let Load::Thermal { delta_t } = l { *delta_t } else { 0.0 }).sum();
            let residual = loads.iter().any(|l| matches!(l, Load::ResidualStress));
            let dt = vec![has_thermal; model.grid.n_elems()];
            stress_outputs(&mut out, &mech, &r.u, if has_thermal != 0.0 { Some(&dt) } else { None }, residual);
            out.nodal("displacement", &r.u, 3);
            out.nodal("reactions", &r.reactions, 3);
        }
        Study::Modal { fixed, connectors, joints, n_modes, shift_hz, prestress, method, preconditioner, tol, max_iter, thermoelastic, temperature, film, slide, pml, incompatible, rotation } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let stress = if prestress.is_empty() {
                None
            } else {
                let f = mech.load_vector(prestress, None)?;
                let r = mech.solve_static(&f, Solver::Direct)?;
                let dt: f64 = prestress.iter().map(|l| if let Load::Thermal { delta_t } = l { *delta_t } else { 0.0 }).sum();
                let dts = vec![dt; model.grid.n_elems()];
                Some(mech.stress(&r.u, if dt != 0.0 { Some(&dts) } else { None }, prestress.iter().any(|l| matches!(l, Load::ResidualStress))))
            };
            // (a GPU in single precision leaves the modes to the direct method unless the study asks for the iterative one)
            let on_device = connectors.is_empty() && iterative(*method) && (dev.double() || *method == Method::Iterative);
            let modes = if !connectors.is_empty() {
                if pml.is_some() {
                    bail!("absorbing layers and connectors do not go together in the modal study");
                }
                let red = crate::connect::Reduction::new(&mech, connectors, joints)?;
                let extra = stress.as_ref().map(|s| mech.assemble(&mech.geometric_stiffness(s)));
                let (modes, motion) = red.modal(&mech, *n_modes, *shift_hz, extra.as_ref())?;
                connector_outputs(&mut out, connectors, &red.points);
                out.arrays.insert("connector_motion".into(), Array { shape: vec![motion.len(), connectors.len(), 6], data: motion.iter().flatten().flatten().copied().collect() });
                modes
            } else if on_device && stress.is_none() && shift_hz.is_none() {
                let (modes, what) = mech.modal_pre(dev, *n_modes, tol.max(1e-9), *max_iter, *preconditioner)?;
                out.set("preconditioner", json!(what));
                modes
            } else {
                mech.modal(*n_modes, *shift_hz, stress.as_deref())?
            };
            modal_meta(&mut out, &modes);
            out.set("lambda", json!(modes.lambda));
            if let Some(w) = rotation {
                out.set("rotating_frequencies", json!(mech.rotating(&modes, *w)?));
            }
            if let Some(info) = &modes.info {
                // the block eigen-solver: how far it went
                out.set("iterations", json!(info.iterations));
                out.set("residual", json!(info.residual));
                out.set("converged", json!(info.converged));
            }
            let mut qinv = vec![0.0; modes.freqs.len()];
            if *thermoelastic {
                let th = Thermal::new(&model)?;
                let q: Vec<Option<f64>> = (0..modes.freqs.len()).map(|i| thermoelastic_q(&mech, &th, &modes.shapes[i], modes.lambda[i], *temperature).ok()).collect();
                for (i, v) in q.iter().enumerate() {
                    if let Some(v) = v {
                        qinv[i] += 1.0 / v;
                    }
                }
                out.set("q_thermoelastic", json!(q));
            }
            if let Some(fl) = film {
                let mut qs = vec![];
                let mut ks = vec![];
                for i in 0..modes.freqs.len() {
                    if modes.lambda[i] > 0.0 {
                        let r = squeeze_film(&mech, fl, &modes.shapes[i], modes.lambda[i].sqrt())?;
                        qinv[i] += 1.0 / r.q;
                        qs.push(Some(r.q));
                        ks.push(Some(r.k));
                    } else {
                        qs.push(None);
                        ks.push(None);
                    }
                }
                out.set("q_film", json!(qs));
                out.set("film_stiffness", json!(ks));
            }
            if !slide.is_empty() {
                let mut qs = vec![];
                for i in 0..modes.freqs.len() {
                    if modes.lambda[i] > 0.0 {
                        let mut c = 0.0;
                        for sl in slide {
                            c += slide_film(&mech, sl, &modes.shapes[i], modes.lambda[i].sqrt())?.c;
                        }
                        qinv[i] += c / modes.lambda[i].sqrt();
                        qs.push(if c > 0.0 { Some(modes.lambda[i].sqrt() / c) } else { None });
                    } else {
                        qs.push(None);
                    }
                }
                out.set("q_slide", json!(qs));
            }
            if let Some(p) = pml {
                let mut qs = vec![];
                let mut fs = vec![];
                for i in 0..modes.freqs.len() {
                    match if modes.lambda[i] > 0.0 { anchor_loss(&mech, p, &modes.shapes[i], modes.lambda[i]).ok() } else { None } {
                        Some(m) => {
                            qinv[i] += 1.0 / m.q;
                            qs.push(Some(m.q));
                            fs.push(Some(m.freq));
                        }
                        None => {
                            qs.push(None);
                            fs.push(None);
                        }
                    }
                }
                out.set("q_anchor", json!(qs));
                out.set("frequencies_anchor", json!(fs));
            }
            if *thermoelastic || film.is_some() || pml.is_some() || !slide.is_empty() {
                out.set("q", json!(qinv.iter().map(|v| if *v > 0.0 { Some(1.0 / v) } else { None }).collect::<Vec<_>>()));
            }
        }
        Study::Harmonic { fixed, loads, connectors, joints, freqs, damping, n_modes, q, probes, fields, incompatible, pml } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let f = mech.load_vector(loads, None)?;
            let pn = probe_nodes(&model, probes, Some(&mech.active))?;
            let mut series: Vec<Vec<Complex64>> = vec![vec![]; probes.len()];
            let mut kept: Vec<(usize, Vec<Complex64>)> = vec![];
            let mut visit = |i: usize, u: &[Complex64]| {
                for (p, nodes) in pn.iter().enumerate() {
                    for c in 0..3 {
                        series[p].push(nodes.iter().map(|n| u[3 * n + c]).sum::<Complex64>() / nodes.len() as f64);
                    }
                }
                if fields.contains(&i) {
                    kept.push((i, u.to_vec()));
                }
            };
            if pml.is_some() && n_modes.is_some() {
                bail!("absorbing layers go with the direct frequency response: leave n_modes out");
            }
            if !connectors.is_empty() && (pml.is_some() || n_modes.is_some()) {
                bail!("connectors go with the direct frequency response without absorbing layers");
            }
            let mut motions: Vec<Complex64> = vec![];
            match n_modes {
                None if !connectors.is_empty() => {
                    let red = crate::connect::Reduction::new(&mech, connectors, joints)?;
                    red.harmonic(&mech, &f, freqs, *damping, &mut |i, u, motion| {
                        visit(i, u);
                        motions.extend(motion.iter().flatten());
                    })?;
                    connector_outputs(&mut out, connectors, &red.points);
                }
                Some(nm) => {
                    let modes = mech.modal(*nm, None, None)?;
                    let qs = vec![q.unwrap_or(f64::INFINITY); modes.freqs.len()];
                    modal_response(&modes, &f, freqs, &qs, &mut visit);
                    out.set("frequencies", json!(modes.freqs));
                }
                None => match pml {
                    Some(p) => crate::damping::harmonic_with_layers(&mech, p, &f, freqs, *damping, &mut visit)?,
                    None => mech.harmonic(&f, freqs, *damping, &mut visit)?,
                },
            }
            out.set("freqs", json!(freqs));
            if !connectors.is_empty() {
                out.arrays.insert("connector_motion".into(), complex_array(&[freqs.len(), connectors.len(), 6], &motions));
            }
            for (p, s) in probes.iter().zip(&series) {
                out.arrays.insert(format!("probe_{}", p.name), complex_array(&[freqs.len(), 3], s));
            }
            for (i, u) in kept {
                out.nodal_complex(&format!("displacement_{i}"), &u, 3);
            }
        }
        Study::Transient { fixed, loads, signal: sig, steps, duration, dt, probes, snapshots, incompatible, method, damping, absorbing, .. } if method == "implicit" => {
            if absorbing.is_some() {
                bail!("absorbing layers belong to the explicit method (use Rayleigh damping with the implicit one)");
            }
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let f = mech.load_vector(loads, None)?;
            let dt = dt.ok_or_else(|| anyhow!("an implicit transient needs its time step `dt`"))?;
            let n_steps = match duration {
                Some(t) => (t / dt).ceil() as usize,
                None => *steps,
            };
            if n_steps == 0 {
                bail!("a transient study needs `steps` or `duration`");
            }
            let pn = probe_nodes(&model, probes, Some(&mech.active))?;
            let mut series: Vec<Vec<f64>> = vec![Vec::with_capacity(3 * n_steps); probes.len()];
            let mut kept: Vec<(usize, Vec<f64>)> = vec![];
            let mut last = vec![];
            let t0 = std::time::Instant::now();
            mech.implicit(&f, &sig.sample(dt, n_steps), dt, *damping, &mut |step, u| {
                for (p, nodes) in pn.iter().enumerate() {
                    for c in 0..3 {
                        series[p].push(nodes.iter().map(|n| u[3 * n + c]).sum::<f64>() / nodes.len() as f64);
                    }
                }
                // snapshots count steps from 1, as in the explicit method
                if snapshots.contains(&(step + 1)) {
                    kept.push((step + 1, u.to_vec()));
                }
                if step + 1 == n_steps {
                    last = u.to_vec();
                }
            })?;
            out.set("dt", json!(dt));
            out.set("steps", json!(n_steps));
            out.set("seconds", json!(t0.elapsed().as_secs_f64()));
            out.set("stable_dt", json!(mech.stable_dt()));
            out.set("method", json!("implicit"));
            for (p, data) in probes.iter().zip(series) {
                out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![n_steps, 3], data });
            }
            out.arrays.insert("time".into(), Array { shape: vec![n_steps], data: (1..=n_steps).map(|s| s as f64 * dt).collect() });
            for (s, snap) in &kept {
                out.nodal(&format!("displacement_{s}"), snap, 3);
            }
            out.nodal("displacement", &last, 3);
        }
        Study::Transient { fixed, loads, signal: sig, steps, duration, cfl, dt, absorbing, probes, snapshots, incompatible, method, .. } => {
            if method != "explicit" {
                bail!("transient method {method:?}: use explicit or implicit");
            }
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let f = mech.load_vector(loads, None)?;
            let damp = absorbing.as_ref().map(|a| absorbing_rates(&model.grid, a.thickness, a.peak));
            let mut run = mech.explicit(*cfl, *dt, 0, damp.as_deref());
            run.steps = match duration {
                Some(t) => (t / run.dt).ceil() as usize,
                None => *steps,
            };
            if run.steps == 0 {
                bail!("a transient study needs `steps` or `duration`");
            }
            run.sources = vec![Source { pattern: f, signal: sig.sample(run.dt, run.steps) }];
            // probes: the mean over the region of each displacement component
            let pn = probe_nodes(&model, probes, Some(&mech.active))?;
            for nodes in &pn {
                for c in 0..3 {
                    run.probes.extend(nodes.iter().map(|n| 3 * n + c));
                }
            }
            run.snapshots = snapshots.clone();
            let r = crate::device::explicit(dev, &run)?;
            out.set("dt", json!(run.dt));
            out.set("steps", json!(run.steps));
            out.set("seconds", json!(r.seconds));
            out.set("entries_per_second", json!(r.rate));
            out.set("stable_dt", json!(mech.stable_dt()));
            let mut at = 0;
            for (p, nodes) in probes.iter().zip(&pn) {
                let mut data = vec![0.0; run.steps * 3];
                for c in 0..3 {
                    for s in 0..run.steps {
                        data[s * 3 + c] = (0..nodes.len()).map(|q| r.probes[at + q][s]).sum::<f64>() / nodes.len() as f64;
                    }
                    at += nodes.len();
                }
                out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![run.steps, 3], data });
            }
            out.arrays.insert("time".into(), Array { shape: vec![run.steps], data: (1..=run.steps).map(|s| s as f64 * run.dt).collect() });
            for (s, snap) in snapshots.iter().zip(&r.snapshots) {
                out.nodal(&format!("displacement_{s}"), snap, 3);
            }
            out.nodal("displacement", &r.last, 3);
        }
        Study::Electrostatics { terminals, domain } => {
            let es = Estat::new(&model, terminals, domain)?;
            let s = es.solve(1.0, None)?;
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.set("capacitance", json!(es.capacitance(None)?));
            out.set("charges", json!(s.charges));
            out.set("volts", json!(s.volts));
            out.set("energy", json!(s.energy));
            let f = es.forces(&s.phi, None);
            out.nodal("potential", &s.phi, 1);
            out.elemental("field", &es.field(&s.phi));
            out.nodal("force", &f, 3);
        }
        Study::PullIn { fixed, terminals, domain, travel, steps, control, loads, incompatible } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let es = Estat::new(&model, terminals, domain)?;
            let em = Emech::new(&mech, &es)?;
            let fm = if loads.is_empty() { None } else { Some(mech.load_vector(loads, None)?) };
            let p = em.pull_in(*travel, *steps, control.as_ref(), fm.as_deref())?;
            out.set("found", json!(p.found));
            out.set("voltage_factor", json!(p.scale));
            out.set("voltages", json!(terminals.iter().map(|t| t.voltage * p.scale).collect::<Vec<_>>()));
            out.set("displacement", json!(p.displacement));
            out.set("curve", json!(p.curve));
            out.set("control_position", json!(model.grid.node_pos(p.control / 3)));
        }
        Study::Rom { fixed, terminals, domain, n_modes, step, incompatible, environment, planar, lorentz } => {
            let scale = thermal_reference.as_ref().map_or(1.0, |(_, _, s)| *s);
            let mech = Mech::new(&model, &crate::rom_loss::supports(fixed, scale), *incompatible)?;
            let electrodes: Vec<_> = terminals.iter().map(|t| Terminal { region: crate::rom_loss::scaled_region(&t.region, scale), ..t.clone() }).collect();
            let es = Estat::new(&model, &electrodes, &crate::rom_loss::scaled_region(domain, scale))?;
            let modes = mech.modal(*n_modes, None, None)?;
            if let Some(region) = planar {
                out.set("planar", crate::planar::project(&mech, &modes, &crate::rom_loss::scaled_region(region, scale))?);
            }
            if let (Some(env), Some((base, alpha, _))) = (environment, &thermal_reference) {
                out.set("loss_budget", crate::rom_loss::budget(base, fixed, &mech, &modes, env, *alpha, scale)?);
            }
            let h = model.grid.min_cell();
            let cap = |u: &[f64]| -> Result<Vec<Vec<f64>>> {
                let d = es.mesh_displacement(&mech.active, u)?;
                es.capacitance(Some(&d))
            };
            // the undeformed state through the same moving-mesh evaluation as the displaced ones,
            // so that the second difference holds the curvature and nothing else
            let c0 = cap(&vec![0.0; mech.n_lattice()])?;
            let nt = c0.len();
            let (mut dc, mut d2c) = (vec![], vec![]);
            for shape in &modes.shapes {
                // central differences at a displacement of `step` cells
                let top = shape.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let a = *step * h / top;
                let up: Vec<f64> = shape.iter().map(|v| a * v).collect();
                let dn: Vec<f64> = shape.iter().map(|v| -a * v).collect();
                let (cp, cm) = (cap(&up)?, cap(&dn)?);
                dc.push((0..nt).map(|i| (0..nt).map(|j| (cp[i][j] - cm[i][j]) / (2.0 * a)).collect::<Vec<f64>>()).collect::<Vec<_>>());
                d2c.push((0..nt).map(|i| (0..nt).map(|j| (cp[i][j] - 2.0 * c0[i][j] + cm[i][j]) / (a * a)).collect::<Vec<f64>>()).collect::<Vec<_>>());
            }
            let nm = modes.shapes.len();
            let coriolis: Vec<Vec<[f64; 3]>> = (0..nm).map(|i| (0..nm).map(|j| mech.coriolis(&modes.shapes[i], &modes.shapes[j])).collect()).collect();
            let participation: Vec<[f64; 3]> = modes.shapes.iter().map(|s| mech.participation(s)).collect();
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.set("lambda", json!(modes.lambda));
            out.set("capacitance", json!(c0));
            if let Some(pickup) = lorentz {
                out.set("lorentz",pickup.response(&model.grid,&modes.shapes,&modes.lambda,&dc,scale)?);
            }
            out.set("acceleration_capacitance", json!(acceleration_capacitance(&dc,&participation,&modes.lambda,nt)));
            out.set("dcapacitance", json!(dc));
            out.set("d2capacitance", json!(d2c));
            out.set("coriolis", json!(coriolis));
            out.set("participation", json!(participation));
            modal_meta(&mut out, &modes);
        }
        Study::Bias { fixed, terminals, domain, scales, stops, contacts, n_modes, motional, q, loads, incompatible } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let es = Estat::new(&model, terminals, domain)?;
            let em = Emech::new(&mech, &es)?;
            let fm = if loads.is_empty() { None } else { Some(mech.load_vector(loads, None)?) };
            let modes = if *n_modes > 0 { Some(mech.modal(*n_modes, None, None)?) } else { None };
            let mut rows = vec![];
            let mut last = None;
            let mut touching = if stops.is_empty() && contacts.is_empty() { None } else { Some((crate::nonlinear::Nonlinear::new(&mech, false, stops, contacts)?, vec![0.0; mech.n_lattice()])) };
            for s in scales {
                let mut contact = None;
                let b = match &mut touching {
                    // with stops: from the state of the factor before
                    Some((nl, state)) => {
                        let (b, info) = em.solve_bias_from(state, *s, fm.as_deref(), nl, 1e-9, 500)?;
                        state.clone_from(&b.u);
                        contact = Some(info);
                        b
                    }
                    None => match em.solve_bias(*s, fm.as_deref(), 1e-9, 300) {
                        Ok(b) => b,
                        Err(e) => {
                            rows.push(json!({"scale": s, "pulled_in": true, "message": format!("{e}")}));
                            continue;
                        }
                    },
                };
                let d = es.mesh_displacement(&mech.active, &b.u)?;
                let cap = es.capacitance(Some(&d))?;
                let umax = b.u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max);
                let mut row = json!({"scale": s, "pulled_in": false, "max_displacement": umax, "capacitance": cap, "charges": b.field.charges, "iterations": b.iterations});
                if let Some(info) = contact {
                    row["touching"] = json!(info.touching);
                    row["contact_force"] = json!(info.contact_force);
                    row["pulled_in"] = json!(info.touching > 0);
                }
                if let Some(m) = &modes {
                    let dl = em.softening(&b.u, *s, m)?;
                    row["frequencies"] = json!(m.lambda.iter().zip(&dl).map(|(l, d)| (l + d).max(0.0).sqrt() / (2.0 * std::f64::consts::PI)).collect::<Vec<_>>());
                    if let Some((mode, term)) = motional {
                        if let Ok(mo) = em.motional(&b.u, *s, m, *mode, *term, q.unwrap_or(1000.0)) {
                            row["motional"] = json!({"c0": mo.c0, "eta": mo.eta, "rm": mo.rm, "lm": mo.lm, "cm": mo.cm, "freq": mo.freq});
                        }
                    }
                }
                rows.push(row);
                last = Some(b);
            }
            out.set("bias", json!(rows));
            if let Some(m) = &modes {
                out.set("frequencies", json!(m.freqs));
            }
            if let Some(b) = last {
                out.nodal("displacement", &b.u, 3);
                out.nodal("potential", &b.field.phi, 1);
            }
        }
        Study::Piezo { fixed, terminals, analysis, loads, n_modes, shift_hz, port, freqs, damping, incompatible, probes, fields, signal: sig, volts, dt, steps, duration, snapshots } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let pz = Piezo::new(&mech, terminals)?;
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            match analysis.as_str() {
                "static" => {
                    let f = mech.load_vector(loads, None)?;
                    let s = pz.solve_static(&f)?;
                    out.set("charges", json!(s.charges));
                    out.set("volts", json!(s.volts));
                    out.set("max_displacement", json!(s.u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
                    stress_outputs(&mut out, &mech, &s.u, None, false);
                    out.nodal("displacement", &s.u, 3);
                    out.nodal("potential", &s.phi, 1);
                }
                "modal" => {
                    if *port >= terminals.len() {
                        bail!("piezo port {port} does not exist");
                    }
                    let short = pz.modal(*n_modes, &vec![false; terminals.len()], *shift_hz)?;
                    let mut open_flags: Vec<bool> = terminals.iter().map(|t| t.floating).collect();
                    open_flags[*port] = true;
                    let open = pz.modal(*n_modes, &open_flags, *shift_hz)?;
                    out.set("resonances", json!(short.freqs));
                    out.set("antiresonances", json!(open.freqs));
                    // pair each resonance with the closest anti-resonance above it
                    let k2: Vec<Option<f64>> = short.freqs.iter().map(|fr| open.freqs.iter().filter(|fa| **fa >= *fr * (1.0 - 1e-9)).cloned().fold(None, |m: Option<f64>, v| Some(m.map_or(v, |x| x.min(v)))).map(|fa| coupling_k2(*fr, fa))).collect();
                    out.set("k2_eff", json!(k2));
                    let [nx, ny, nz] = model.grid.nn();
                    out.arrays.insert("modes".into(), Array { shape: vec![short.shapes.len(), nx, ny, nz, 3], data: short.shapes.iter().flatten().copied().collect() });
                    out.arrays.insert("mode_potentials".into(), Array { shape: vec![short.potentials.len(), nx, ny, nz], data: short.potentials.iter().flatten().copied().collect() });
                }
                "admittance" => {
                    if *port >= terminals.len() {
                        bail!("piezo port {port} does not exist");
                    }
                    // the motion under one volt on the port, as the harmonic study returns it
                    let pn = probe_nodes(&model, probes, Some(&mech.active))?;
                    let mut series: Vec<Vec<Complex64>> = vec![vec![]; probes.len()];
                    let mut kept: Vec<(usize, Vec<Complex64>)> = vec![];
                    let y = pz.admittance(*port, freqs, *damping, &mut |i, u| {
                        for (p, nodes) in pn.iter().enumerate() {
                            for c in 0..3 {
                                series[p].push(nodes.iter().map(|n| u[3 * n + c]).sum::<Complex64>() / nodes.len() as f64);
                            }
                        }
                        if fields.contains(&i) {
                            kept.push((i, u.to_vec()));
                        }
                    })?;
                    out.set("freqs", json!(freqs));
                    out.arrays.insert("admittance".into(), complex_array(&[freqs.len()], &y));
                    for (p, s) in probes.iter().zip(&series) {
                        out.arrays.insert(format!("probe_{}", p.name), complex_array(&[freqs.len(), 3], s));
                    }
                    for (i, u) in kept {
                        out.nodal_complex(&format!("displacement_{i}"), &u, 3);
                    }
                }
                "transient" => {
                    if *port >= terminals.len() {
                        bail!("piezo port {port} does not exist");
                    }
                    let sig = sig.as_ref().ok_or_else(|| anyhow!("a piezoelectric transient needs its `signal`: the shape in time of the voltage on the port"))?;
                    let dt = dt.ok_or_else(|| anyhow!("a piezoelectric transient needs its time step `dt`"))?;
                    let n_steps = match duration {
                        Some(t) => (t / dt).ceil() as usize,
                        None => *steps,
                    };
                    if n_steps == 0 {
                        bail!("a transient study needs `steps` or `duration`");
                    }
                    let pn = probe_nodes(&model, probes, Some(&mech.active))?;
                    let mut series: Vec<Vec<f64>> = vec![Vec::with_capacity(3 * n_steps); probes.len()];
                    let mut kept: Vec<(usize, Vec<f64>)> = vec![];
                    let mut charge = Vec::with_capacity(n_steps);
                    let mut last = vec![];
                    let volts: Vec<f64> = sig.sample(dt, n_steps).iter().map(|s| s * volts).collect();
                    let t0 = std::time::Instant::now();
                    pz.transient(*port, &volts, dt, *damping, &mut |step, u, q| {
                        for (p, nodes) in pn.iter().enumerate() {
                            for c in 0..3 {
                                series[p].push(nodes.iter().map(|n| u[3 * n + c]).sum::<f64>() / nodes.len() as f64);
                            }
                        }
                        charge.push(q);
                        // snapshots count steps from 1, as in the mechanical transient
                        if snapshots.contains(&(step + 1)) {
                            kept.push((step + 1, u.to_vec()));
                        }
                        if step + 1 == n_steps {
                            last = u.to_vec();
                        }
                    })?;
                    out.set("dt", json!(dt));
                    out.set("steps", json!(n_steps));
                    out.set("seconds", json!(t0.elapsed().as_secs_f64()));
                    for (p, data) in probes.iter().zip(series) {
                        out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![n_steps, 3], data });
                    }
                    out.arrays.insert("time".into(), Array { shape: vec![n_steps], data: (1..=n_steps).map(|s| s as f64 * dt).collect() });
                    out.arrays.insert("voltage".into(), Array { shape: vec![n_steps], data: volts });
                    out.arrays.insert("charge".into(), Array { shape: vec![n_steps], data: charge });
                    for (s, snap) in &kept {
                        out.nodal(&format!("displacement_{s}"), snap, 3);
                    }
                    out.nodal("displacement", &last, 3);
                }
                other => bail!("piezo analysis {other:?}: use static, modal, admittance or transient"),
            }
        }
        Study::Thermoviscous { bcs, freqs, probes, fields } => {
            let flow = crate::flow::Flow::new(&model)?;
            let pn = probe_nodes(&model, probes, Some(&flow.active))?;
            let sols = flow.thermoviscous(bcs, freqs)?;
            let openings = sols.first().map_or(0, |s| s.rates.len());
            out.set("freqs", json!(freqs));
            out.arrays.insert("rates".into(), complex_array(&[freqs.len(), openings], &sols.iter().flat_map(|s| s.rates.iter().copied()).collect::<Vec<_>>()));
            for (p, nodes) in probes.iter().zip(&pn) {
                let series: Vec<Complex64> = sols.iter().map(|s| nodes.iter().map(|n| s.p[*n]).sum::<Complex64>() / nodes.len() as f64).collect();
                out.arrays.insert(format!("probe_{}", p.name), complex_array(&[freqs.len()], &series));
            }
            for (i, s) in sols.iter().enumerate() {
                if fields.contains(&i) {
                    out.nodal_complex(&format!("pressure_{i}"), &s.p, 1);
                    out.nodal_complex(&format!("temperature_{i}"), &s.t, 1);
                    out.nodal_complex(&format!("velocity_{i}"), &s.v, 3);
                }
            }
        }
        Study::Flow { bcs, fixed, loads, two_way, heat, incompatible } => {
            let flow = crate::flow::Flow::new(&model)?;
            let (sol, moved) = if fixed.is_empty() {
                (flow.solve(bcs, None)?, None)
            } else {
                let mech = Mech::new(&model, fixed, *incompatible)?;
                let extra = if loads.is_empty() { None } else { Some(mech.load_vector(loads, None)?) };
                let (sol, u, rounds) = flow.with_structure(&mech, bcs, extra.as_deref(), *two_way)?;
                out.set("rounds", json!(rounds));
                out.set("max_displacement", json!(u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
                stress_outputs(&mut out, &mech, &u, None, false);
                (sol, Some(u))
            };
            out.set("flow_rates", json!(sol.rates));
            out.set("max_velocity", json!(sol.v.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            // the force of the fluid on the walls of the structure (not on the edge of the grid)
            let mut share = vec![0u8; model.grid.n_nodes()];
            for e in 0..model.grid.n_elems() {
                if model.material(e).is_some_and(|m| m.is_solid()) {
                    for nd in model.grid.elem_nodes(e) {
                        share[nd] += 1;
                    }
                }
            }
            let mut on_structure = [0.0; 3];
            for nd in 0..model.grid.n_nodes() {
                if share[nd] > 0 {
                    for c in 0..3 {
                        on_structure[c] += sol.force[3 * nd + c];
                    }
                }
            }
            out.set("wall_force", json!(on_structure));
            if !heat.is_empty() {
                let th = Thermal::new(&model)?;
                let t = th.solve_steady_in_flow(heat, None, &sol.v)?;
                out.set("max_temperature", json!(t.iter().zip(&th.active).filter(|(_, a)| **a).fold(f64::NEG_INFINITY, |m, (v, _)| m.max(*v))));
                out.nodal("temperature", &t, 1);
            }
            out.nodal("velocity", &sol.v, 3);
            out.nodal("pressure", &sol.p, 1);
            out.nodal("force", &sol.force, 3);
            if let Some(u) = moved {
                out.nodal("displacement", &u, 3);
            }
        }
        Study::Thermal { bcs, dt, steps, probes, initial, reference, velocity } => {
            let mut th = Thermal::new(&model)?;
            if let Some(r) = reference {
                th.reference = *r;
            }
            if velocity.is_some() && dt.is_some() {
                bail!("a material that moves through the grid goes with the steady thermal study");
            }
            match dt {
                None if velocity.is_some() => {
                    let v = velocity.unwrap();
                    let field: Vec<f64> = (0..model.grid.n_nodes()).flat_map(|_| v).collect();
                    let t = th.solve_steady_in_flow(bcs, None, &field)?;
                    out.set("max_temperature", json!(t.iter().zip(&th.active).filter(|(_, a)| **a).fold(f64::NEG_INFINITY, |m, (v, _)| m.max(*v))));
                    out.nodal("temperature", &t, 1);
                }
                None => {
                    let t = th.solve_steady(bcs, None)?;
                    out.set("max_temperature", json!(t.iter().zip(&th.active).filter(|(_, a)| **a).fold(f64::NEG_INFINITY, |m, (v, _)| m.max(*v))));
                    out.nodal("temperature", &t, 1);
                }
                Some(dt) => {
                    let pn = probe_nodes(&model, probes, Some(&th.active))?;
                    let mut series = vec![vec![]; probes.len()];
                    let mut last = vec![];
                    th.solve_transient(bcs, None, &vec![*initial; model.grid.n_nodes()], *dt, *steps, 1.0, &mut |s, _, f| {
                        for (p, nodes) in pn.iter().enumerate() {
                            series[p].push(nodes.iter().map(|n| f[*n]).sum::<f64>() / nodes.len() as f64);
                        }
                        if s == *steps {
                            last = f.to_vec();
                        }
                    })?;
                    for (p, s) in probes.iter().zip(series) {
                        out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![*steps], data: s });
                    }
                    out.arrays.insert("time".into(), Array { shape: vec![*steps], data: (1..=*steps).map(|s| s as f64 * dt).collect() });
                    out.set("max_temperature", json!(last.iter().zip(&th.active).filter(|(_, a)| **a).fold(f64::NEG_INFINITY, |m, (v, _)| m.max(*v))));
                    if th.melts() {
                        out.nodal("liquid_fraction", &th.liquid_fraction(&last), 1);
                    }
                    out.nodal("temperature", &last, 1);
                }
            }
        }
        Study::Thermoelectric { terminals, bcs, dt, steps, initial } => {
            anyhow::ensure!(initial.is_finite() && *initial>0., "initial temperature is in positive kelvin");
            anyhow::ensure!(dt.is_none_or(|v| v.is_finite() && v>0.) && *steps>0, "provide positive time step and step count");
            let solver = crate::thermal::thermoelectric::Coupled::new(&model,terminals)?;
            let mut t = vec![*initial; model.grid.n_nodes()];
            let count = if dt.is_some() {*steps} else {1};
            let mut voltages = Vec::new();
            let mut currents = Vec::new();
            for idx in 0..count {
                let state = solver.advance(bcs,&t,*dt)?;
                voltages.extend_from_slice(&state.volts);
                currents.extend_from_slice(&state.currents);
                if idx+1==count {
                    out.set("terminal_voltage",json!(state.volts));
                    out.set("currents",json!(state.currents));
                    out.set("power",json!(state.power));
                    out.nodal("potential",&state.potential,1);
                    out.nodal("temperature",&state.temperature,1);
                    out.nodal("heat_reaction",&state.heat_reaction,1);
                    out.elem_scalar("joule_heat",&state.joule);
                    out.elem_scalar("thomson_heat",&state.thomson);
                    out.elemental("peltier_flux",&state.peltier_flux);
                }
                t = state.temperature;
            }
            out.set("terminals",json!(terminals.iter().map(|t| &t.name).collect::<Vec<_>>()));
            if let Some(dt) = dt {
                out.arrays.insert("time".into(),Array { shape:vec![count],data:(1..=count).map(|s| s as f64*dt).collect() });
                out.arrays.insert("voltage_history".into(),Array { shape:vec![count,terminals.len()],data:voltages });
                out.arrays.insert("current_history".into(),Array { shape:vec![count,terminals.len()],data:currents });
            }
        }
        Study::Joule { terminals, bcs, fixed, incompatible, reference } => {
            let cond = Conduction::new(&model, terminals)?;
            let mut th = Thermal::new(&model)?;
            if let Some(r) = reference {
                th.reference = *r;
            }
            let (cs, t) = crate::thermal::joule_steady(&cond, &th, bcs)?;
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.set("currents", json!(cs.currents));
            out.set("power", json!(cs.power));
            let dv = terminals.iter().map(|t| t.voltage).fold(f64::NEG_INFINITY, f64::max) - terminals.iter().map(|t| t.voltage).fold(f64::INFINITY, f64::min);
            let imax = cs.currents.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if imax > 0.0 {
                out.set("resistance", json!(dv / imax));
            }
            out.set("max_temperature", json!(t.iter().zip(&th.active).filter(|(_, a)| **a).fold(f64::NEG_INFINITY, |m, (v, _)| m.max(*v))));
            out.nodal("potential", &cs.v, 1);
            out.elem_scalar("heat", &cs.heat);
            out.nodal("temperature", &t, 1);
            if !fixed.is_empty() {
                let mech = Mech::new(&model, fixed, *incompatible)?;
                let dt = mech.element_delta_t(&t);
                let f = mech.load_vector(&[], Some(&dt))?;
                let r = mech.solve_static(&f, Solver::Direct)?;
                out.set("max_displacement", json!(r.u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
                stress_outputs(&mut out, &mech, &r.u, Some(&dt), false);
                out.nodal("displacement", &r.u, 3);
            }
        }
        Study::Acoustic { analysis, bcs, n_modes, freqs, structure, fixed, loads, damping, probes, fields, incompatible, pml, flow, far_field, signal, dt, steps, duration, snapshots } => {
            let ac = Acoustic::new(&model)?;
            let medium = crate::acoustic::Medium { pml: pml.clone(), flow: *flow };
            match analysis.as_str() {
                "modal" => {
                    let (f, shapes) = ac.modal(*n_modes, bcs)?;
                    out.set("frequencies", json!(f));
                    let [nx, ny, nz] = model.grid.nn();
                    out.arrays.insert("modes".into(), Array { shape: vec![shapes.len(), nx, ny, nz], data: shapes.iter().flatten().copied().collect() });
                }
                "harmonic" => {
                    let pn = probe_nodes(&model, probes, Some(&ac.active))?;
                    let mut series: Vec<Vec<Complex64>> = vec![vec![]; probes.len()];
                    let mut kept_p: Vec<(usize, Vec<Complex64>)> = vec![];
                    let mut kept_u: Vec<(usize, Vec<Complex64>)> = vec![];
                    let baffle = match far_field.as_ref().and_then(|f| f.baffle.as_ref()) {
                        Some((axis, at)) => Some((["x", "y", "z"].iter().position(|a| a == axis).ok_or_else(|| anyhow::anyhow!("the baffle of a far field lies across x, y or z, not {axis:?}"))?, *at)),
                        None => None,
                    };
                    let mut far: Vec<Complex64> = vec![];
                    let mut failed: Option<anyhow::Error> = None;
                    let mut record = |i: usize, p: &[Complex64]| {
                        for (q, nodes) in pn.iter().enumerate() {
                            series[q].push(nodes.iter().map(|n| p[*n]).sum::<Complex64>() / nodes.len() as f64);
                        }
                        if fields.contains(&i) {
                            kept_p.push((i, p.to_vec()));
                        }
                        if let Some(ff) = far_field {
                            match ac.far_field(p, 2.0 * std::f64::consts::PI * freqs[i], &ff.surface, baffle, &ff.points) {
                                Ok(v) => far.extend(v),
                                Err(e) => failed = Some(e),
                            }
                        }
                    };
                    // (a porous absorber with a frame makes the study a coupled one: the frame is structure)
                    let framed = model.framed();
                    if *structure || framed.is_some() {
                        let mech = Mech::new(framed.as_ref().unwrap_or(&model), fixed, *incompatible)?;
                        let f = mech.load_vector(loads, None)?;
                        ac.harmonic_coupled_in(&mech, &f, bcs, freqs, *damping, &medium, &mut |i, u, p| {
                            record(i, p);
                            if fields.contains(&i) {
                                kept_u.push((i, u.to_vec()));
                            }
                        })?;
                    } else {
                        ac.harmonic_in(bcs, freqs, &medium, &mut record)?;
                    }
                    if let Some(e) = failed {
                        return Err(e);
                    }
                    if let Some(ff) = far_field {
                        out.arrays.insert("far_pressure".into(), complex_array(&[freqs.len(), ff.points.len()], &far));
                    }
                    out.set("freqs", json!(freqs));
                    for (p, s) in probes.iter().zip(&series) {
                        out.arrays.insert(format!("probe_{}", p.name), complex_array(&[freqs.len()], s));
                    }
                    for (i, p) in kept_p {
                        out.nodal_complex(&format!("pressure_{i}"), &p, 1);
                    }
                    for (i, u) in kept_u {
                        out.nodal_complex(&format!("displacement_{i}"), &u, 3);
                    }
                }
                "transient" => {
                    let Some(signal) = signal else { bail!("a transient acoustic study needs a signal") };
                    let Some(dt) = dt else { bail!("a transient acoustic study needs a time step dt") };
                    let steps = match duration {
                        Some(d) => (d / dt).ceil() as usize,
                        None => *steps,
                    };
                    if steps == 0 {
                        bail!("a transient acoustic study needs steps or a duration");
                    }
                    let pn = probe_nodes(&model, probes, Some(&ac.active))?;
                    let mut series = vec![vec![]; probes.len()];
                    let mut kept: Vec<(usize, Vec<f64>)> = vec![];
                    let mut last = vec![];
                    ac.transient(bcs, &signal.sample(*dt, steps), *dt, None, &mut |s, p| {
                        for (q, nodes) in pn.iter().enumerate() {
                            series[q].push(nodes.iter().map(|n| p[*n]).sum::<f64>() / nodes.len() as f64);
                        }
                        if snapshots.contains(&(s + 1)) {
                            kept.push((s + 1, p.to_vec()));
                        }
                        if s + 1 == steps {
                            last = p.to_vec();
                        }
                    })?;
                    out.set("dt", json!(dt));
                    out.arrays.insert("time".into(), Array { shape: vec![steps], data: (1..=steps).map(|s| s as f64 * dt).collect() });
                    for (p, s) in probes.iter().zip(series) {
                        out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![steps], data: s });
                    }
                    for (i, p) in kept {
                        out.nodal(&format!("pressure_{i}"), &p, 1);
                    }
                    out.nodal("pressure", &last, 1);
                }
                other => bail!("acoustic analysis {other:?}: use modal, harmonic or transient"),
            }
        }
        Study::SearchCoil { .. } | Study::MagneticHead { .. } | Study::Amr { .. } | Study::Fluxgate { .. } | Study::MagneticHistory { .. } | Study::TapeLoss { .. } | Study::WoundRing { .. } | Study::Frame { .. } | Study::Plate { .. } | Study::Multibody { .. } => unreachable!("frames, plates and rigid bodies are run before the grid is built"),
        Study::Fatigue { fixed, loads, steady, ratio, blocks, target, incompatible } => {
            use crate::fatigue::{failure_probability, has_curves, lives, point_stresses, point_stresses_with};
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let (curves, brittle) = has_curves(&model.materials);
            if !curves && !brittle {
                bail!("the fatigue study needs a material with a stress-life curve (`fatigue`) or with Weibull's statistics (`weibull`)");
            }
            let f = mech.load_vector(loads, None)?;
            let u = mech.solve_static(&f, Solver::Direct)?.u;
            let cycling = point_stresses(&mech, &u);
            let held = if steady.is_empty() {
                None
            } else {
                let rise: f64 = steady.iter().map(|l| if let Load::Thermal { delta_t } = l { *delta_t } else { 0.0 }).sum();
                let residual = steady.iter().any(|l| matches!(l, Load::ResidualStress));
                let us = mech.solve_static(&mech.load_vector(steady, None)?, Solver::Direct)?.u;
                Some(point_stresses_with(&mech, &us, rise, residual))
            };
            if curves {
                let r = lives(&mech, &cycling, held.as_deref(), *ratio, blocks, *target)?;
                let shortest = r.life.iter().fold(f64::INFINITY, |m, v| m.min(*v));
                // (a life without end has no number in the summary; the fields carry infinity)
                out.set("min_life", if shortest.is_finite() { json!(shortest) } else { json!(null) });
                out.set("min_safety", json!(r.safety.iter().fold(f64::INFINITY, |m, v| m.min(*v)).min(f64::MAX)));
                out.elem_scalar("life", &r.life);
                out.elem_scalar("damage", &r.damage);
                out.elem_scalar("amplitude", &r.amplitude);
                out.elem_scalar("safety", &r.safety);
            }
            if brittle {
                // under the peak of the cycling load on top of what stays
                let peak: Vec<[[f64; 6]; 8]> = match &held {
                    Some(h) => cycling.iter().zip(h).map(|(a, b)| std::array::from_fn(|q| std::array::from_fn(|i| a[q][i] + b[q][i]))).collect(),
                    None => cycling.clone(),
                };
                let (p, risk) = failure_probability(&mech, &peak)?;
                out.set("failure_probability", json!(p));
                out.set("risk", json!(risk));
            }
            out.set("max_displacement", json!(u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            stress_outputs(&mut out, &mech, &u, None, false);
            out.nodal("displacement", &u, 3);
        }
        Study::Nonlinear { fixed, loads, large, factors, steps, dt, stops, contacts, probes, n_modes, incompatible, tol } => {
            use crate::nonlinear::Nonlinear;
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let mut nl = Nonlinear::new(&mech, *large, stops, contacts)?;
            if let Some(t) = tol {
                nl.tol = *t;
            }
            nl.residual_stress = loads.iter().any(|l| matches!(l, Load::ResidualStress));
            // the temperature rise goes in as a strain of each element, the rest as forces
            let rise: f64 = loads.iter().map(|l| if let Load::Thermal { delta_t } = l { *delta_t } else { 0.0 }).sum();
            let forces: Vec<Load> = loads.iter().filter(|l| !matches!(l, Load::Thermal { .. } | Load::ResidualStress)).cloned().collect();
            let f = mech.load_vector(&forces, None)?;
            let history: Vec<f64> = if factors.is_empty() { (1..=(*steps).max(1)).map(|i| i as f64 / (*steps).max(1) as f64).collect() } else { factors.clone() };
            let temperature = spec.model.temperature.unwrap_or(crate::material::T_REF);
            let step_time = dt.unwrap_or(0.0);
            if nl.creeps() && !(step_time > 0.0) {
                bail!("a material that creeps needs the time of each step: dt");
            }
            let pn = probe_nodes(&model, probes, Some(&mech.active))?;
            let n = mech.n_lattice();
            let ne = model.grid.n_elems();
            // which support holds each constrained entry: the first that names it
            let mut owner = vec![usize::MAX; n];
            for (i, fx) in fixed.iter().enumerate() {
                for node in fx.region.nodes(&model, Some(&mech.active))? {
                    for (c, name) in ["x", "y", "z"].iter().enumerate() {
                        if fx.dofs.contains(name) && owner[3 * node + c] == usize::MAX {
                            owner[3 * node + c] = i;
                        }
                    }
                }
            }
            let mut u = vec![0.0; n];
            let (mut series, mut reaction, mut iterations, mut touching, mut pressing) = (vec![vec![]; probes.len()], vec![], vec![], vec![], vec![]);
            for (step, factor) in history.iter().enumerate() {
                let fs: Vec<f64> = f.iter().map(|v| v * factor).collect();
                let dts = if rise != 0.0 { Some(vec![rise * factor; ne]) } else { None };
                // creep in parts of the step, each small against the time in which the creep relieves the stress
                let parts = if nl.creeps() && step > 0 { ((step_time * nl.creep_pace(temperature) / 0.01).ceil() as usize).clamp(1, 100_000) } else { 1 };
                let mut info = Default::default();
                for part in 0..parts {
                    if nl.creeps() && (step > 0 || part > 0) {
                        nl.creep(step_time / parts as f64, temperature);
                    }
                    info = nl.equilibrium(&mut u, &fs, *factor, dts.as_deref(), step_time / parts as f64).map_err(|e| anyhow!("step {} (factor {factor}): {e}", step + 1))?;
                }
                for (p, nodes) in pn.iter().enumerate() {
                    for c in 0..3 {
                        series[p].push(nodes.iter().map(|i| u[3 * i + c]).sum::<f64>() / nodes.len() as f64);
                    }
                }
                // the force that each support carries
                let r = nl.reactions(&u, &fs, dts.as_deref(), step_time / parts as f64);
                let mut held = vec![0.0; 3 * fixed.len()];
                for d in 0..n {
                    if owner[d] != usize::MAX {
                        held[3 * owner[d] + d % 3] += r[d];
                    }
                }
                reaction.extend(held);
                iterations.push(info.iterations as f64);
                touching.push(info.touching as f64);
                pressing.push(info.contact_force);
            }
            let ns = history.len();
            out.arrays.insert("factors".into(), Array { shape: vec![ns], data: history.clone() });
            out.arrays.insert("iterations".into(), Array { shape: vec![ns], data: iterations });
            out.arrays.insert("reactions".into(), Array { shape: vec![ns, fixed.len(), 3], data: reaction });
            for (p, sv) in probes.iter().zip(series) {
                out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![ns, 3], data: sv });
            }
            if nl.n_pairs() > 0 {
                out.arrays.insert("touching".into(), Array { shape: vec![ns], data: touching });
                out.arrays.insert("contact_force".into(), Array { shape: vec![ns], data: pressing });
                out.nodal("contact", &nl.contact_field(&u), 3);
            }
            out.set("max_displacement", json!(u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            // stresses: of the material points where they have a state, of the linear element otherwise
            let (mut stress, plastic) = nl.element_fields();
            if stress.iter().all(|s| s.iter().all(|v| *v == 0.0)) {
                let dts = vec![rise * history.last().copied().unwrap_or(1.0); ne];
                stress = mech.stress(&u, if rise != 0.0 { Some(&dts) } else { None }, nl.residual_stress);
            }
            let vm: Vec<f64> = stress.iter().map(von_mises).collect();
            out.set("max_von_mises", json!(vm.iter().fold(0.0f64, |m, v| m.max(*v))));
            out.set("max_plastic_strain", json!(plastic.iter().fold(0.0f64, |m, v| m.max(*v))));
            out.elemental("stress", &stress);
            out.elem_scalar("von_mises", &vm);
            out.elem_scalar("plastic_strain", &plastic);
            if *n_modes > 0 {
                let last = history.last().copied().unwrap_or(1.0);
                let dts = if rise != 0.0 { Some(vec![rise * last; ne]) } else { None };
                let modes = mech.modal_of(nl.tangent(&u, dts.as_deref()), *n_modes, None, false)?;
                modal_meta(&mut out, &modes);
            }
            out.nodal("displacement", &u, 3);
        }
        Study::BiasResponse { fixed, terminals, domain, scale, terminal, freqs, n_modes, q, loads, probes, incompatible } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let es = Estat::new(&model, terminals, domain)?;
            let em = Emech::new(&mech, &es)?;
            let fm = if loads.is_empty() { None } else { Some(mech.load_vector(loads, None)?) };
            let b = em.solve_bias(*scale, fm.as_deref(), 1e-9, 300)?;
            let modes = mech.modal(*n_modes, None, None)?;
            let ss = em.small_signal(&b.u, *scale, &modes, *terminal, freqs, q.unwrap_or(1000.0))?;
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.set("freqs", json!(freqs));
            out.set("capacitance", json!(ss.c0));
            out.set("transduction", json!(ss.eta));
            out.set("frequencies", json!(ss.freqs));
            out.set("frequencies_unbiased", json!(modes.freqs));
            out.set("max_displacement", json!(b.u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            out.arrays.insert("admittance".into(), complex_array(&[freqs.len()], &ss.admittance));
            // motion of each probe per volt
            let pn = probe_nodes(&model, probes, Some(&mech.active))?;
            for (p, nodes) in probes.iter().zip(&pn) {
                let mut series = vec![];
                for amps in &ss.amplitudes {
                    for c in 0..3 {
                        series.push(amps.iter().zip(&modes.shapes).map(|(a, sh)| a * (nodes.iter().map(|n| sh[3 * n + c]).sum::<f64>() / nodes.len() as f64)).sum::<Complex64>());
                    }
                }
                out.arrays.insert(format!("probe_{}", p.name), complex_array(&[freqs.len(), 3], &series));
            }
            out.nodal("displacement", &b.u, 3);
            out.nodal("potential", &b.field.phi, 1);
        }
        Study::Electrostriction { fixed, terminals, domain, loads, incompatible } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let es = Estat::new(&model, terminals, domain)?;
            let sol = es.solve(1.0, None)?;
            let field = es.field(&sol.phi);
            let mut strain = vec![[0.0; 6]; model.grid.n_elems()];
            let mut any = false;
            for e in 0..strain.len() {
                if let Some([m11, m12]) = model.material(e).filter(|_| mech.k.eidx[e] != 0).and_then(|m| m.electrostriction) {
                    let f = field[e];
                    let f2 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
                    let d = m11 - m12;
                    // M12 E^2 in every direction and M11 - M12 more along the field (engineering shears)
                    strain[e] = [m12 * f2 + d * f[0] * f[0], m12 * f2 + d * f[1] * f[1], m12 * f2 + d * f[2] * f[2], 2.0 * d * f[1] * f[2], 2.0 * d * f[0] * f[2], 2.0 * d * f[0] * f[1]];
                    any = true;
                }
            }
            if !any {
                bail!("no solid of the electrostatic domain has electrostriction coefficients");
            }
            let mut f = mech.eigenstrain_load(&strain);
            if !loads.is_empty() {
                for (a, b) in f.iter_mut().zip(mech.load_vector(loads, None)?) {
                    *a += b;
                }
            }
            let u = mech.factorised()?.solve(&f);
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.set("charges", json!(sol.charges));
            out.set("volts", json!(sol.volts));
            out.set("max_displacement", json!(u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            let stress = mech.stress_less(&u, &strain);
            let vm: Vec<f64> = stress.iter().map(von_mises).collect();
            out.set("max_von_mises", json!(vm.iter().fold(0.0f64, |m, v| m.max(*v))));
            out.elemental("stress", &stress);
            out.elemental("strain", &mech.strain(&u));
            out.elemental("field", &field);
            out.nodal("potential", &sol.phi, 1);
            out.nodal("displacement", &u, 3);
        }
        Study::Ferroelectric { terminals, domain, scales, fixed, probes, incompatible } => {
            let es = Estat::new(&model, terminals, domain)?;
            let nt = terminals.len();
            let ne = model.grid.n_elems();
            // the motion, if asked for: the strain of the polarization as a load on the structure
            let moving = if fixed.is_empty() { None } else { Some(Mech::new(&model, fixed, *incompatible)?) };
            let solver = match &moving {
                Some(mech) => Some(mech.factorised()?),
                None => None,
            };
            let pn = match &moving {
                Some(mech) => probe_nodes(&model, probes, Some(&mech.active))?,
                None => vec![],
            };
            let (mut charges, mut mean, mut series) = (vec![], vec![], vec![vec![]; pn.len()]);
            let (mut last_p, mut last_phi, mut last_u) = (vec![], vec![], vec![]);
            let volume: f64 = (0..ne).filter(|e| model.material(*e).is_some_and(|m| m.ferroelectric.is_some())).map(|e| model.grid.elem_volume(e) * model.fill[e] as f64).sum();
            es.ferroelectric(scales, None, &mut |_, phi, q, pol| {
                charges.extend_from_slice(q);
                mean.push((0..ne).map(|e| pol[e] * model.grid.elem_volume(e) * model.fill[e] as f64).sum::<f64>() / volume);
                if let (Some(mech), Some(solver)) = (&moving, &solver) {
                    let mut strain = vec![[0.0; 6]; ne];
                    for e in 0..ne {
                        if let Some((f, [q11, q12])) = model.material(e).filter(|_| mech.k.eidx[e] != 0).and_then(|m| m.ferroelectric.as_ref()).and_then(|f| f.strain.map(|s| (f, s))) {
                            let (a, p2, d) = (f.direction(), pol[e] * pol[e], q11 - q12);
                            strain[e] = [p2 * (q12 + d * a[0] * a[0]), p2 * (q12 + d * a[1] * a[1]), p2 * (q12 + d * a[2] * a[2]), 2.0 * p2 * d * a[1] * a[2], 2.0 * p2 * d * a[0] * a[2], 2.0 * p2 * d * a[0] * a[1]];
                        }
                    }
                    let u = solver.solve(&mech.eigenstrain_load(&strain));
                    for (p, nodes) in pn.iter().enumerate() {
                        for c in 0..3 {
                            series[p].push(nodes.iter().map(|n| u[3 * n + c]).sum::<f64>() / nodes.len() as f64);
                        }
                    }
                    last_u = u;
                }
                last_p = pol.to_vec();
                last_phi = phi.to_vec();
            })?;
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.arrays.insert("scales".into(), Array { shape: vec![scales.len()], data: scales.clone() });
            out.arrays.insert("charges".into(), Array { shape: vec![scales.len(), nt], data: charges });
            out.arrays.insert("mean_polarization".into(), Array { shape: vec![scales.len()], data: mean });
            for (p, sv) in probes.iter().zip(series) {
                out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![scales.len(), 3], data: sv });
            }
            out.elem_scalar("polarization", &last_p);
            out.nodal("potential", &last_phi, 1);
            if !last_u.is_empty() {
                out.nodal("displacement", &last_u, 3);
            }
        }
        Study::Piezoresistive { fixed, loads, terminals, probes, incompatible } => {
            let mech = Mech::new(&model, fixed, *incompatible)?;
            let f = mech.load_vector(loads, None)?;
            let r = mech.solve_static(&f, Solver::Direct)?;
            let has_thermal: f64 = loads.iter().map(|l| if let Load::Thermal { delta_t } = l { *delta_t } else { 0.0 }).sum();
            let residual = loads.iter().any(|l| matches!(l, Load::ResidualStress));
            let dts = vec![has_thermal; model.grid.n_elems()];
            let stress = mech.stress(&r.u, if has_thermal != 0.0 { Some(&dts) } else { None }, residual);
            let cond = Conduction::new(&model, terminals)?;
            if !model.materials.iter().any(|m| m.conductivity > 0.0 && m.piezoresistive.is_some()) {
                bail!("no conductor of the model has piezoresistive coefficients");
            }
            let at_rest = cond.solve()?;
            let sigma: Vec<[f64; 6]> = (0..model.grid.n_elems()).map(|e| model.material(e).filter(|m| m.conductivity > 0.0).map_or([0.0; 6], |m| m.conductivity_under(&stress[e]))).collect();
            let loaded = cond.solve_tensor(&sigma)?;
            let dv = terminals.iter().map(|t| t.voltage).fold(f64::NEG_INFINITY, f64::max) - terminals.iter().map(|t| t.voltage).fold(f64::INFINITY, f64::min);
            let resistance = |cs: &crate::thermal::CurrentSolution| dv / cs.currents.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let (r0, r1) = (resistance(&at_rest), resistance(&loaded));
            out.set("terminals", json!(terminals.iter().map(|t| t.name.clone()).collect::<Vec<_>>()));
            out.set("resistance", json!(r1));
            out.set("resistance_unloaded", json!(r0));
            out.set("resistance_change", json!(r1 / r0 - 1.0));
            out.set("currents", json!(loaded.currents));
            out.set("currents_unloaded", json!(at_rest.currents));
            out.set("max_displacement", json!(r.u.chunks(3).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
            // the potential of each probe, loaded and unloaded: the output of a bridge is a difference of these
            let pn = probe_nodes(&model, probes, Some(&cond.active))?;
            for (p, nodes) in probes.iter().zip(&pn) {
                let mean = |v: &[f64]| nodes.iter().map(|n| v[*n]).sum::<f64>() / nodes.len() as f64;
                out.arrays.insert(format!("probe_{}", p.name), Array { shape: vec![2], data: vec![mean(&loaded.v), mean(&at_rest.v)] });
            }
            let vm: Vec<f64> = stress.iter().map(von_mises).collect();
            out.set("max_von_mises", json!(vm.iter().fold(0.0f64, |m, v| m.max(*v))));
            out.elemental("stress", &stress);
            out.nodal("potential", &loaded.v, 1);
            out.nodal("potential_unloaded", &at_rest.v, 1);
            out.nodal("displacement", &r.u, 3);
        }
        Study::Rays { sources, receivers, max_time, absorption, speed_gradient, min_power, paths } => {
            use crate::rays::{RayOptions, directions, trace};
            let opt = RayOptions { max_time: *max_time, absorption: *absorption, speed_gradient: *speed_gradient, min_power: *min_power };
            if sources.is_empty() {
                bail!("a ray study needs a source");
            }
            let (mut ends, mut end_time, mut power, mut bounces, mut of_source) = (vec![], vec![], vec![], vec![], vec![]);
            let (mut points, mut times, mut starts) = (vec![], vec![], vec![0.0]);
            let (mut a_rec, mut a_ray, mut a_time, mut a_power) = (vec![], vec![], vec![], vec![]);
            let mut intensity = vec![0.0; receivers.len()];
            for (si, src) in sources.iter().enumerate() {
                let dirs = if src.directions.is_empty() {
                    if src.count == 0 {
                        bail!("a ray source needs directions or a count");
                    }
                    directions(src.count, src.axis, src.half_angle.map(f64::to_radians))
                } else {
                    src.directions.clone()
                };
                let first = power.len();
                let (rays, arrivals) = trace(&model, src.origin, &dirs, receivers, &opt)?;
                for ray in &rays {
                    ends.extend(ray.points.last().unwrap());
                    end_time.push(*ray.times.last().unwrap());
                    power.push(ray.power);
                    bounces.push(ray.reflections as f64);
                    of_source.push(si as f64);
                    if *paths {
                        points.extend(ray.points.iter().flatten());
                        times.extend(&ray.times);
                        starts.push(times.len() as f64);
                    }
                }
                for a in &arrivals {
                    a_rec.push(a.receiver as f64);
                    a_ray.push((first + a.ray) as f64);
                    a_time.push(a.time);
                    a_power.push(a.power);
                    // each ray carries an equal share of a source of one watt
                    intensity[a.receiver] += a.power / dirs.len() as f64 / (std::f64::consts::PI * receivers[a.receiver].radius.powi(2));
                }
            }
            let n = power.len();
            out.set("rays", json!(n));
            out.set("intensity", json!(intensity));
            let mut put = |key: &str, shape: Vec<usize>, data: Vec<f64>| {
                out.arrays.insert(key.into(), Array { shape, data });
            };
            put("ray_end", vec![n, 3], ends);
            put("ray_time", vec![n], end_time);
            put("ray_power", vec![n], power);
            put("ray_reflections", vec![n], bounces);
            put("ray_source", vec![n], of_source);
            put("arrival_receiver", vec![a_rec.len()], a_rec);
            put("arrival_ray", vec![a_ray.len()], a_ray);
            put("arrival_power", vec![a_power.len()], a_power);
            put("arrival_time", vec![a_time.len()], a_time);
            if *paths {
                put("path_points", vec![times.len(), 3], points);
                put("path_times", vec![times.len()], times);
                put("path_start", vec![starts.len()], starts);
            }
        }
    }
    Ok(out.finish())
}

fn core_outputs(rom:crate::magnetics::ring::RingRom, drive:&Option<crate::magnetics::ring::RingDrive>,
                meta:&mut serde_json::Map<String,Value>,arrays:&mut BTreeMap<String,Array>)->Result<()> {
            if let Some(drive)=drive {
                let trace=rom.simulate(drive)?;
                for (key,data,cols) in [("currents",trace.currents,rom.turn_areas.len()),("flux_linkage",trace.flux,rom.turn_areas.len()),
                    ("voltages",trace.volts,rom.turn_areas.len()),("magnetization",trace.magnetization,rom.volumes.len())] {
                    arrays.insert(key.into(),Array {shape:vec![drive.time.len(),cols],data});
                }
            }
            meta.insert("core_rom".into(),serde_json::to_value(rom)?);
    Ok(())
}

/// The studies of structures without a grid: frames and plates.
fn run_structure(study: &Study) -> Result<Output> {
    let mut meta = serde_json::Map::new();
    let mut arrays: BTreeMap<String, Array> = BTreeMap::new();
    meta.insert("device".into(), json!("cpu"));
    let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    match study {
        Study::SearchCoil {coil,frequencies} => {
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            meta.extend(coil.response(frequencies)?.as_object().unwrap().clone());
        }
        Study::MagneticHead {strip,bridge,head,fields} => {
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            meta.extend(crate::magnetics::head::compute(strip,bridge,head,fields)?.as_object().unwrap().clone());
        }
        Study::Amr {strip,bridge,fields,straps,currents} => {
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            meta.extend(crate::magnetics::amr::compute(strip,bridge,fields,straps,currents)?.as_object().unwrap().clone());
        }
        Study::Fluxgate {ring,windings,law,excitation} => {
            let r=crate::magnetics::fluxgate::acquire(ring,windings,*law,excitation)?;
            let (n,ns)=(excitation.fields.len(),excitation.samples);
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            meta.insert("saturation_fraction".into(),json!(r.saturation));
            arrays.insert("pickup".into(),Array {shape:vec![n,ns],data:r.pickup});
            arrays.insert("pickup_spectrum".into(),Array {shape:vec![n,ns/2+1,2],data:r.spectra});
        }
        Study::MagneticHistory {law,values,flux_driven,resolve_jumps} => {
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            let mut path=crate::magnetics::history::Path::default();
            let (h,b,m)=crate::magnetics::history::history_path(*law,values,*flux_driven,resolve_jumps.then_some(&mut path))?;
            if *resolve_jumps {
                meta.insert("path_indices".into(),json!(path.indices));
                for (name,data) in [("path_H",path.h),("path_B",path.b)] {
                    arrays.insert(name.into(),Array {shape:vec![data.len()],data});
                }
            }
            for (name,data) in [("H",h),("B",b),("M",m)] {
                arrays.insert(name.into(),Array {shape:vec![data.len()],data});
            }
        }
        Study::TapeLoss {thickness,resistivity,mu_r,frequency,peak_b} => {
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            let (depth,loss)=crate::magnetics::history::tape_loss(*thickness,*resistivity,*mu_r,*frequency,*peak_b)?;
            meta.insert("skin_depth".into(),json!(depth)); meta.insert("loss_density".into(),json!(loss));
        }
        Study::WoundRing {ring,windings,drive} => {
            meta.insert("grid".into(),json!({"x":[],"y":[],"z":[]}));
            let rom=crate::magnetics::ring::reduce(ring,windings)?;
            core_outputs(rom,drive,&mut meta,&mut arrays)?;
        }
        Study::Frame { frame, analysis, loads, n_modes, prestress, freqs, damping } => {
            use crate::frame::Frame;
            let fr = Frame::new(frame)?;
            let nn = frame.nodes.len();
            meta.insert("grid".into(), json!({"nodes": [0, 0, 0], "elements": [0, 0, 0], "x": [], "y": [], "z": []}));
            meta.insert("nodes".into(), json!(frame.nodes));
            meta.insert("mass".into(), json!(fr.mass()));
            meta.insert("unknowns".into(), json!(fr.unknowns()));
            let shapes = |arrays: &mut BTreeMap<String, Array>, modes: &[Vec<f64>]| {
                arrays.insert("modes".into(), Array { shape: vec![modes.len(), nn, 6], data: modes.iter().flatten().copied().collect() });
            };
            match analysis.as_str() {
                "static" => {
                    let r = fr.solve_static(loads)?;
                    meta.insert("max_displacement".into(), json!(r.u.chunks(6).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).fold(0.0f64, f64::max)));
                    meta.insert("max_stress".into(), json!(largest(&r.stress)));
                    arrays.insert("displacement".into(), Array { shape: vec![nn, 6], data: r.u });
                    arrays.insert("reactions".into(), Array { shape: vec![nn, 6], data: r.reactions });
                    arrays.insert("end_forces".into(), Array { shape: vec![r.end_forces.len(), 12], data: r.end_forces.iter().flatten().copied().collect() });
                    arrays.insert("tension".into(), Array { shape: vec![r.tension.len()], data: r.tension });
                    arrays.insert("stress".into(), Array { shape: vec![r.stress.len()], data: r.stress });
                }
                "modal" => {
                    let tension = if prestress.is_empty() { None } else { Some(fr.solve_static(prestress)?.tension) };
                    let (f, modes) = fr.modal(*n_modes, tension.as_deref())?;
                    meta.insert("frequencies".into(), json!(f));
                    shapes(&mut arrays, &modes);
                }
                "buckling" => {
                    let r = fr.solve_static(loads)?;
                    let (factors, modes) = fr.buckling(*n_modes, &r.tension)?;
                    meta.insert("factors".into(), json!(factors));
                    arrays.insert("tension".into(), Array { shape: vec![r.tension.len()], data: r.tension });
                    shapes(&mut arrays, &modes);
                }
                "harmonic" => {
                    let (f, _) = fr.load_vector(loads)?;
                    let u = fr.harmonic(&f, freqs, damping.alpha, damping.beta)?;
                    meta.insert("freqs".into(), json!(freqs));
                    arrays.insert("displacement".into(), complex_array(&[freqs.len(), nn, 6], &u.into_iter().flatten().collect::<Vec<_>>()));
                }
                other => bail!("frame analysis {other:?}: use static, modal, buckling or harmonic"),
            }
        }
        Study::Plate { plate, analysis, loads, n_modes, prestress } => {
            use crate::plate::Plate;
            let pl = Plate::new(plate)?;
            let (nx, ny) = (plate.x.len(), plate.y.len());
            meta.insert("grid".into(), json!({"nodes": [nx, ny, 1], "elements": [nx - 1, ny - 1, 0], "x": plate.x, "y": plate.y, "z": []}));
            meta.insert("mass".into(), json!(pl.mass()));
            meta.insert("unknowns".into(), json!(pl.unknowns()));
            let (stiffness, thickness, per_area) = pl.stack_summary();
            meta.insert("bending_stiffness".into(), json!(stiffness));
            meta.insert("thickness".into(), json!(thickness));
            meta.insert("mass_per_area".into(), json!(per_area));
            let deflections = |arrays: &mut BTreeMap<String, Array>, modes: &[Vec<f64>]| {
                arrays.insert("modes".into(), Array { shape: vec![modes.len(), nx, ny], data: modes.iter().flat_map(|m| m.chunks(6).map(|c| c[2])).collect() });
            };
            let cells = |v: &[[f64; 3]]| Array { shape: vec![nx - 1, ny - 1, 3], data: v.iter().flatten().copied().collect() };
            match analysis.as_str() {
                "static" => {
                    let r = pl.static_about(loads, prestress)?;
                    let w: Vec<f64> = r.u.chunks(6).map(|c| c[2]).collect();
                    meta.insert("max_deflection".into(), json!(largest(&w)));
                    arrays.insert("deflection".into(), Array { shape: vec![nx, ny], data: w });
                    arrays.insert("displacement".into(), Array { shape: vec![nx, ny, 6], data: r.u });
                    arrays.insert("forces".into(), cells(&r.forces));
                    arrays.insert("moments".into(), cells(&r.moments));
                }
                "modal" => {
                    let forces = if prestress.is_empty() { None } else { Some(pl.solve_static(prestress)?.forces) };
                    let (f, modes) = pl.modal(*n_modes, forces.as_deref())?;
                    meta.insert("frequencies".into(), json!(f));
                    deflections(&mut arrays, &modes);
                    if let Some(n) = &forces {
                        arrays.insert("forces".into(), cells(n));
                    }
                }
                "buckling" => {
                    let r = pl.solve_static(loads)?;
                    let (factors, modes) = pl.buckling(*n_modes, &r.forces)?;
                    meta.insert("factors".into(), json!(factors));
                    arrays.insert("forces".into(), cells(&r.forces));
                    deflections(&mut arrays, &modes);
                }
                other => bail!("plate analysis {other:?}: use static, modal or buckling"),
            }
        }
        Study::Multibody { system, dt, steps, every } => {
            use crate::multibody::Multibody;
            if !(*dt > 0.0) || *steps == 0 {
                bail!("rigid bodies in time need a time step dt and a number of steps");
            }
            let mut sys = Multibody::new(system)?;
            let nb = system.bodies.len();
            let every = (*every).max(1);
            meta.insert("grid".into(), json!({"nodes": [0, 0, 0], "elements": [0, 0, 0], "x": [], "y": [], "z": []}));
            meta.insert("bodies".into(), json!(system.bodies.iter().map(|b| b.name.clone()).collect::<Vec<_>>()));
            meta.insert("mass".into(), json!(system.bodies.iter().map(|b| b.mass).sum::<f64>()));
            let (mut time, mut position, mut orientation, mut velocity, mut spin, mut energy, mut momentum) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let mut worst = 0.0f64;
            let mut record = |sys: &Multibody| {
                time.push(sys.time);
                position.extend(sys.state.x.iter().flatten());
                orientation.extend(sys.state.q.iter().flatten());
                velocity.extend(sys.state.v.iter().flatten());
                spin.extend(sys.state.w.iter().flatten());
                let (k, p) = sys.energy();
                energy.extend([k, p]);
                momentum.extend(sys.angular_momentum());
            };
            record(&sys);
            for step in 1..=*steps {
                sys.step(*dt).map_err(|e| anyhow!("step {step}: {e}"))?;
                worst = worst.max(sys.violation());
                if step % every == 0 {
                    record(&sys);
                }
            }
            let n = time.len();
            meta.insert("violation".into(), json!(worst));
            arrays.insert("time".into(), Array { shape: vec![n], data: time });
            arrays.insert("position".into(), Array { shape: vec![n, nb, 3], data: position });
            arrays.insert("orientation".into(), Array { shape: vec![n, nb, 4], data: orientation });
            arrays.insert("velocity".into(), Array { shape: vec![n, nb, 3], data: velocity });
            arrays.insert("angular_velocity".into(), Array { shape: vec![n, nb, 3], data: spin });
            arrays.insert("energy".into(), Array { shape: vec![n, 2], data: energy });
            arrays.insert("angular_momentum".into(), Array { shape: vec![n, 3], data: momentum });
        }
        _ => unreachable!(),
    }
    Ok(Output { meta: Value::Object(meta), arrays })
}

/// Nodes from which a model counts as large: `device = "auto"` then takes a
/// GPU for its static solution, its modes and its explicit runs, and
/// `method = "auto"` the iteration with the multigrid cycle for its static
/// solution on any device.
pub const LARGE: usize = 300_000;

/// Whether `device = "auto"` should stay on the CPU for this study: the
/// sparse direct solvers of a CPU beat matrix-free iterations on a GPU until
/// the model is large, and only the iterative and time-domain solvers run on
/// a GPU at all.
pub fn auto_prefers_cpu(spec: &Spec) -> bool {
    let nodes = match &spec.model.grid {
        crate::model::GridSpec::Lines { x, y, z } => x.len() * y.len() * z.len(),
        crate::model::GridSpec::Auto { .. } => match Model::build(&spec.model) {
            Ok(m) => m.grid.n_nodes(),
            Err(_) => return true,
        },
    };
    match &spec.study {
        Study::Static { method, .. } | Study::Modal { method, .. } => *method == Method::Direct || nodes < LARGE,
        Study::Transient { steps, duration, .. } => {
            // node updates of the whole run; a duration counts as a long run
            let n = if duration.is_some() { 2000 } else { *steps };
            (nodes as f64) * (n as f64) < 5e8
        }
        _ => true,
    }
}

/// Run a study given as JSON text.
pub fn run_json<D: Device>(spec: &str, dev: &D, is_gpu: bool) -> Result<Output> {
    let spec: Spec = serde_json::from_str(spec).map_err(|e| anyhow!("the study specification is not valid: {e}"))?;
    run(&spec, dev, is_gpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Cpu;

    #[test]
    fn capacitance_acceleration_adds_signed_modes() {
        let dc = vec![vec![vec![2.]],vec![vec![-1.]]];
        let p = [[1.,0.,-2.],[2.,1.,0.]];
        assert_eq!(acceleration_capacitance(&dc,&p,&[4.,2.],1).unwrap()[0][0], [0.5,0.5,1.]);
        assert!(acceleration_capacitance(&dc,&p,&[4.,0.],1).is_none());
    }

    #[test]
    fn modal_study_from_json() {
        let spec = r#"{
          "model": {"grid": {"min": [0,0,0], "max": [200e-6, 10e-6, 2e-6], "cell": [2.5e-6, 5e-6, 1e-6]},
                    "materials": {"poly": {"density": 2320, "stiffness": null}},
                    "bodies": [{"type": "box", "min": [0,0,0], "max": [200e-6, 10e-6, 2e-6], "material": "polysilicon"}]},
          "study": {"type": "modal", "n_modes": 3, "fixed": [{"region": {"min": [0,-1,-1], "max": [0,1,1]}}],
                    "thermoelastic": true,
                    "film": {"region": {"min": [-1,-1,0], "max": [1,1,0]}, "face": "z-", "gap": 2e-6}}
        }"#;
        let out = run_json(spec, &Cpu, false).unwrap();
        let f: Vec<f64> = serde_json::from_value(out.meta["frequencies"].clone()).unwrap();
        // Euler-Bernoulli: 0.1615 t / L^2 sqrt(E / rho)
        let exact = 0.16154 * 2e-6 / (200e-6f64).powi(2) * (160e9f64 / 2320.0).sqrt();
        assert!((f[0] - exact).abs() < 0.02 * exact, "{} vs {exact}", f[0]);
        assert_eq!(out.arrays["modes"].shape, vec![3, 81, 3, 3, 3]);
        let q: Vec<Option<f64>> = serde_json::from_value(out.meta["q"].clone()).unwrap();
        assert!(q[0].unwrap() > 1.0 && q[0].unwrap() < 1e6);
        assert!(out.meta["q_film"][0].as_f64().unwrap() < out.meta["q_thermoelastic"][0].as_f64().unwrap());
    }

    #[test]
    fn static_and_transient_studies_from_json() {
        let model = r#"{"grid": {"min": [0,0,0], "max": [40e-6, 4e-6, 4e-6], "cell": 2e-6},
                        "bodies": [{"type": "box", "min": [0,0,0], "max": [40e-6, 4e-6, 4e-6], "material": "si_iso"}]}"#;
        let fixed = r#"[{"region": {"min": [0,-1,-1], "max": [0,1,1]}}]"#;
        let load = r#"[{"type": "force", "region": {"min": [40e-6,-1,-1], "max": [40e-6,1,1]}, "force": [0,0,-1e-6]}]"#;
        let direct = run_json(&format!(r#"{{"model": {model}, "study": {{"type": "static", "fixed": {fixed}, "loads": {load}}}}}"#), &Cpu, false).unwrap();
        let cg = run_json(&format!(r#"{{"model": {model}, "study": {{"type": "static", "fixed": {fixed}, "loads": {load}, "method": "iterative", "tol": 1e-11}}}}"#), &Cpu, false).unwrap();
        let (a, b) = (direct.meta["max_displacement"].as_f64().unwrap(), cg.meta["max_displacement"].as_f64().unwrap());
        assert!((a - b).abs() < 1e-7 * a, "{a} vs {b}");
        assert!((direct.meta["reaction"][2].as_f64().unwrap() - 1e-6).abs() < 1e-12);
        let tr = run_json(
            &format!(r#"{{"model": {model}, "study": {{"type": "transient", "fixed": {fixed}, "loads": {load}, "signal": {{"type": "step"}}, "steps": 200,
                 "probes": [{{"name": "tip", "region": {{"min": [40e-6,-1,-1], "max": [40e-6,1,1]}}}}], "snapshots": [100]}}}}"#),
            &Cpu,
            false,
        )
        .unwrap();
        assert_eq!(tr.arrays["probe_tip"].shape, vec![200, 3]);
        assert!(tr.arrays.contains_key("displacement_100"));
        assert!(tr.arrays["probe_tip"].data.iter().skip(2).step_by(3).any(|v| *v < 0.0));
    }

    #[test]
    fn unknown_fields_are_reported() {
        let e = run_json(r#"{"model": {"grid": {"min": [0,0,0], "max": [1,1,1], "cell": 0.5}, "bodies": []}, "study": {"type": "nonsense"}}"#, &Cpu, false).unwrap_err();
        assert!(format!("{e}").contains("not valid"));
    }
}
